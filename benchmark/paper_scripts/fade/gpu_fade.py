"""GPU (PyTorch/CUDA) port of FADE (Choi 2015), faithful to pyfade's MATLAB-exact pipeline.
Heavy ops (convolutions, 8x8 block reductions, per-patch Mahalanobis) run on GPU; all
constants (MSCN window, CE kernels, constant-window lookup, MVG params) are taken directly
from pyfade so outputs match. Validates against pyfade (Pearson/Spearman/abs-err) + latency."""
import time, glob, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

import pyfade
from pyfade.core import (_mscn_window, _ce_kernels, _constant_window_lookup,
                         _load_models, _trim_to_patch_grid, _ensure_rgb_image)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT = torch.float64
PS = 8

# ---- constants from pyfade (exact) ----
MSCN_W = torch.tensor(_mscn_window(), dtype=DT, device=DEV)          # 7x7
MSCN_K1D = MSCN_W[MSCN_W.shape[0]//2] / MSCN_W[MSCN_W.shape[0]//2].sum()  # separable 1D factor
GX_ROW = torch.tensor(_ce_kernels()[0], dtype=DT, device=DEV)        # 1xK
GX_COL = torch.tensor(_ce_kernels()[1], dtype=DT, device=DEV)        # Kx1
MU_OFF, M2_OFF = (torch.tensor(a, dtype=DT, device=DEV) for a in _constant_window_lookup())
_fogfree, _foggy = _load_models(None)
def _ref(m):
    inv = torch.linalg.inv(torch.tensor(m.half_cov, dtype=DT, device=DEV))
    return (torch.tensor(m.mu, dtype=DT, device=DEV), inv,
            torch.tensor(m.half_cov_solve_ones, dtype=DT, device=DEV), float(m.half_cov_ones_quad))
FOGFREE, FOGGY = _ref(_fogfree), _ref(_foggy)
GW = np.array([0.298936021293775,0.587043074451121,0.114020904255103])

def _mround(x):  # MATLAB round-half-away-from-zero then clip uint8
    return torch.clamp(torch.floor(torch.abs(x)+0.5)*torch.sign(x), 0, 255)

def _rep_pad(x, p):  # replicate pad (NCHW)
    return F.pad(x[None,None], (p,p,p,p), mode="replicate")[0,0]

def _sep_filter_replicate(img, k1d):  # imfilter_replicate, separable symmetric
    p=(k1d.numel()-1)//2
    x=_rep_pad(img,p)[None,None]
    kx=k1d.view(1,1,1,-1); ky=k1d.view(1,1,-1,1)
    x=F.conv2d(x,kx); x=F.conv2d(x,ky)
    return x[0,0]

def _blocks(x):  # (H,W)->(Hp,Wp,8,8)
    H,W=x.shape; x=x[:H//PS*PS,:W//PS*PS]
    return x.reshape(H//PS,PS,W//PS,PS).permute(0,2,1,3)

def _bvar(b):  # sample var ddof=1 over last2
    return b.var(dim=(2,3), unbiased=True)
def _bmean(b): return b.mean(dim=(2,3))

def _nanvar_block(x):  # x:(H,W) with nan; ddof=1 per 8x8 block, count handling
    b=_blocks(x); fin=torch.isfinite(b); cnt=fin.sum((2,3))
    bz=torch.where(fin,b,torch.zeros_like(b))
    s=bz.sum((2,3)); mean=s/cnt.clamp(min=1)
    cen=torch.where(fin,b-mean[...,None,None],torch.zeros_like(b))
    ss=(cen*cen).sum((2,3))
    out=torch.full_like(s,float("nan"))
    out=torch.where(cnt==1,torch.zeros_like(out),out)
    v=cnt>1; out=torch.where(v,ss/(cnt-1).clamp(min=1),out)
    return out

def _border_in(x,ps):
    uc=ps//2; dc=(ps//2-1) if ps%2==0 else ps//2
    x=torch.cat([x[:uc],x,x[x.shape[0]-(dc+1):]],0)
    x=torch.cat([x[:,:uc],x,x[:,x.shape[1]-(dc+1):]],1)
    return x,uc,dc
def _border_out(x,ps,uc,dc): return x[uc:x.shape[0]-(dc+1), uc:x.shape[1]-(dc+1)]

def _conv2_same_zero(img,k):  # zero-pad 'same' separable (k is 1xK or Kx1)
    if k.shape[0]==1:
        K=k.shape[1]; x=F.pad(img[None,None],(K//2,K-1-K//2,0,0)); return F.conv2d(x,k.view(1,1,1,-1))[0,0]
    K=k.shape[0]; x=F.pad(img[None,None],(0,0,K//2,K-1-K//2)); return F.conv2d(x,k.view(1,1,-1,1))[0,0]

def _ce_channel(ch,thr):
    bs=20; p,uc,dc=_border_in(ch,bs)
    cx=_conv2_same_zero(p,GX_ROW); cy=_conv2_same_zero(p,GX_COL)
    con=torch.sqrt(cx*cx+cy*cy); con=_border_out(con,bs,uc,dc)
    cmax=con.max(); resp=(con*cmax)/(con+cmax*0.1)-thr
    return torch.where(resp>1e-7,resp,torch.zeros_like(resp))

def _entropy_blocks(ig_u8):  # (Hp,Wp,8,8) uint8 float -> Shannon entropy log2 over 256 bins
    b=_blocks(ig_u8); Hp,Wp,_,_=b.shape; flat=b.reshape(Hp*Wp,PS*PS).long()
    oneh=torch.zeros(flat.shape[0],256,device=DEV,dtype=DT)
    oneh.scatter_add_(1,flat,torch.ones_like(flat,dtype=DT))
    p=oneh/(PS*PS); nz=p>0
    ent=-(torch.where(nz,p*torch.log2(p.clamp(min=1e-12)),torch.zeros_like(p))).sum(1)
    return ent.reshape(Hp,Wp)

def extract_features(img_u8):
    img=_ensure_rgb_image(img_u8); img=_trim_to_patch_grid(img,PS)
    t=torch.tensor(img,dtype=DT,device=DEV)
    r,g,b=t[:,:,0],t[:,:,1],t[:,:,2]
    ig=_mround((t*torch.tensor(GW,dtype=DT,device=DEV)).sum(2))      # rgb2gray + matlab round
    irn,ign,ibn=r/255,g/255,b/255
    idark=torch.minimum(torch.minimum(irn,ign),ibn)
    # saturation (HSV S)
    mx=torch.maximum(torch.maximum(r,g),b); mn=torch.minimum(torch.minimum(r,g),b)
    isat=torch.where(mx>0,(mx-mn)/mx.clamp(min=1e-12),torch.zeros_like(mx))
    # MSCN
    mu=_sep_filter_replicate(ig,MSCN_K1D); sm=_sep_filter_replicate(ig*ig,MSCN_K1D)
    p=3; xr=_rep_pad(ig,p)[None,None]
    lmin=-F.max_pool2d(-xr,7,1)[0,0]; lmax=F.max_pool2d(xr,7,1)[0,0]
    const=lmin==lmax
    if const.any():
        gu=_mround(ig).long().clamp(0,255)
        mu=torch.where(const, ig+MU_OFF[gu], mu)
        sm=torch.where(const, ig*ig+M2_OFF[gu], sm)
    sigma=torch.sqrt(torch.abs(sm-mu*mu)); mscn=(ig-mu)/(sigma+1.0)
    cv=sigma/mu
    # block features
    mscn_var=_bvar(_blocks(mscn))
    pair=mscn*torch.roll(mscn,1,0)
    pl=torch.where(pair>0,torch.full_like(pair,float("nan")),pair)
    pr=torch.where(pair<0,torch.full_like(pair,float("nan")),pair)
    f=[mscn_var,_nanvar_block(pr),_nanvar_block(pl),_bmean(_blocks(sigma)),_bmean(_blocks(cv))]
    ceg=_ce_channel(0.299*r+0.587*g+0.114*b, 9.225496406318721e-4*255)
    ceby=_ce_channel(0.5*r+0.5*g-b, 8.969246659629488e-4*255)
    cerg=_ce_channel(r-g, 2.069284034165411e-4*255)
    f+=[_bmean(_blocks(ceg)),_bmean(_blocks(ceby)),_bmean(_blocks(cerg))]
    f.append(_entropy_blocks(ig))
    f.append(_bmean(_blocks(idark)))
    f.append(_bmean(_blocks(isat)))
    rg=_blocks(r-g); by=_blocks(0.5*(r+g)-b)
    cf=torch.sqrt(rg.std((2,3),unbiased=True)**2+by.std((2,3),unbiased=True)**2)+0.3*torch.sqrt(rg.mean((2,3))**2+by.mean((2,3))**2)
    f.append(cf)
    feat=torch.stack([m.reshape(-1) for m in f],1)  # (n_patch,12) ; order irrelevant for mean
    return torch.log1p(feat)

def _dist(feat, ref):
    mu,inv,solve_ones,quad=ref
    d=mu[None,:]-feat
    solved=d@inv
    base=(d*solved).sum(1)
    pv=feat.var(dim=1,unbiased=True)  # patch_scalar_var = var across 12 feats per patch
    alpha=pv/2.0
    mo=d@solve_ones
    corr=alpha*(mo*mo)/(1.0+alpha*quad)
    dsq=base-corr; dsq=torch.where((dsq<0)&(dsq.abs()<1e-12),torch.zeros_like(dsq),dsq)
    dp=torch.sqrt(dsq.clamp(min=0))
    return dp[torch.isfinite(dp)].mean()

def fade_gpu(img_u8):
    feat=extract_features(img_u8)
    df=_dist(feat,FOGFREE); dff=_dist(feat,FOGGY)
    return float(df/(dff+1.0))

def main():
    rng=random.Random(0)
    paths=[]
    paths+=sorted(glob.glob(str(Path.home()/"dehaze_bench/rtts_strata/raw/images/*.png")))
    rng.shuffle(paths); paths=paths[:40]
    paths+=rng.sample(sorted(glob.glob(str(Path.home()/"dehaze_bench/foggy_cs_native/leftImg8bit_foggy/val/*/*beta_0.02.png"))),10)
    ref=[]; mine=[]
    for p in paths:
        img=pyfade.load_image(p)
        ref.append(pyfade.fade_image(p))
        mine.append(fade_gpu(img))
    ref=np.array(ref); mine=np.array(mine)
    from scipy.stats import pearsonr, spearmanr
    pr=pearsonr(ref,mine)[0]; sr=spearmanr(ref,mine)[0]
    mae=np.mean(np.abs(ref-mine)); mre=np.mean(np.abs(ref-mine)/np.abs(ref))
    print(f"N={len(ref)}  Pearson={pr:.4f}  Spearman={sr:.4f}  MAE={mae:.4f}  meanRelErr={mre*100:.2f}%",flush=True)
    print(f"  sample ref : {np.round(ref[:6],3)}",flush=True)
    print(f"  sample mine: {np.round(mine[:6],3)}",flush=True)
    # latency
    img=pyfade.load_image(paths[0])
    for _ in range(3): fade_gpu(img)
    if DEV=="cuda": torch.cuda.synchronize()
    t0=time.perf_counter()
    for _ in range(30): fade_gpu(img)
    if DEV=="cuda": torch.cuda.synchronize()
    gpu_ms=(time.perf_counter()-t0)/30*1000
    t0=time.perf_counter(); pyfade.fade_image(paths[0]); cpu_ms=(time.perf_counter()-t0)*1000
    print(f"latency: GPU-FADE={gpu_ms:.1f} ms/frame ({DEV})   pyfade-CPU={cpu_ms:.0f} ms/frame   speedup={cpu_ms/gpu_ms:.0f}x",flush=True)
    print("DONE",flush=True)

if __name__=="__main__": main()
