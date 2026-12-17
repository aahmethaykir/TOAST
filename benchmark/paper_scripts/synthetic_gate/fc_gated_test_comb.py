"""Uses sel_combined (the selective front-end, imported from selective_dehaze.py). FC test-time GATED selective dehazing: transmission-gate (1-t) decides dense->selective, light->raw.
Pool FC val across beta {0.005,0.01,0.02}; compare all_raw / all_selective / gated. Engines clean/no_dcp/mixed.
Shows the real-time gated system on synthetic fog (where dehazing helps the dense frames)."""
import csv, glob, shutil
from pathlib import Path
import cv2, numpy as np, yaml, sys
sys.path.insert(0, '/path/to/repo/real_time_dehazing_OD/src')
import selective_dehaze as SD   # the paper's exact selective ('C') transform

PROJ=Path("/path/to/repo"); B=Path.home()/"dehaze_bench"
NAMES=["person","car","train","rider","bicycle","motorcycle","bus","truck"]
ENGINES={"clean":PROJ/"dehazing_app/runs/detect/yolo26m_clean_only-4/weights/best.engine",
         "no_dcp":PROJ/"dehazing_app/runs/detect/yolo26m_mixed_no_dcp/weights/best.engine",
         "mixed":PROJ/"dehazing_app/runs/detect/yolo26m_mixed_v2/weights/best.engine"}
BETAS={"005":"0.005","010":"0.01","020":"0.02"}; MAXDIM=1024
OUT=B/"_fc_gated_comb"; OUTCSV=PROJ/"benchmark/results/fc_gated_test_combined.csv"

def box(i,r): return cv2.boxFilter(i,-1,(2*r+1,2*r+1),borderType=cv2.BORDER_REFLECT)
def gf(g,p,r,e):
    mI,mp=box(g,r),box(p,r); a=(box(g*p,r)-mI*mp)/(box(g*g,r)-mI*mI+e); b=mp-a*mI; return box(a,r)*g+box(b,r)
def ss(e0,e1,x):
    t=np.clip((x-e0)/(e1-e0+1e-9),0,1); return t*t*(3-2*t)
def dc(im,w=15): return cv2.erode(im.min(2),np.ones((w,w),np.uint8))
def atm(im,d):
    f=d.ravel();k=max(int(f.size*0.001),1);idx=np.argpartition(f,-k)[-k:];pix=im.reshape(-1,3)[idx];return np.clip(pix[pix.sum(1).argmax()],0.1,1)
def trans(im,w=15,omega=0.97,t0=0.08):
    A=atm(im,dc(im,w)); t=1-omega*dc(im/A,w)
    gray=cv2.cvtColor((im*255).astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32)/255
    return np.clip(gf(gray,t.astype(np.float32),40,1e-3),t0,1),A,gray
def lg(img,a,g=2.2): return np.clip(img,1e-6,1)**(1/(1+(g-1)*a)[...,None])
def sel_trans(im):
    t,A,gray=trans(im); J=np.clip((im-A)/t[...,None]+A,0,1)
    m=box(gray,7); std=np.sqrt(np.maximum(box(gray*gray,7)-m*m,0))
    V=cv2.cvtColor((im*255).astype(np.uint8),cv2.COLOR_BGR2HSV)[...,2].astype(np.float32)/255
    sky=ss(0.55,0.78,V)*(1-ss(0.012,0.045,std))
    a=gf(gray,np.clip(ss(0.15,0.75,1-t)*(1-sky),0,1).astype(np.float32),30,1e-3); a=np.clip(a,0,1)**0.6
    return lg(a[...,None]*J+(1-a[...,None])*im,a)
def sel_combined(im):
    J, t = SD.dcp(im); a = SD.combined_alpha(im, t)
    return SD.lg(a[..., None]*J + (1 - a[..., None])*im, a)
def tmean(im): t,_,_=trans(im); return float((1-t).mean())
def load(p):
    b=cv2.imread(p); h,w=b.shape[:2]
    if max(h,w)>MAXDIM: s=MAXDIM/max(h,w); b=cv2.resize(b,(int(w*s),int(h*s)))
    return b.astype(np.float32)/255

def main():
    # gather (stem,beta,imgpath,labelpath)
    items=[]
    for bk,bv in BETAS.items():
        lab_dir=B/f"dcp_gamma/foggy{bk}/labels/val"
        for ip in glob.glob(str(B/f"foggy_cs_native/leftImg8bit_foggy/val/*/*_leftImg8bit_foggy_beta_{bv}.png")):
            stem=Path(ip).stem.replace(f"_leftImg8bit_foggy_beta_{bv}","")
            lp=lab_dir/f"{stem}.txt"
            if lp.exists(): items.append((f"{stem}__b{bk}",ip,lp,bk))
    print(f"FC val pooled over betas: {len(items)} images",flush=True)
    if OUT.exists(): shutil.rmtree(OUT,ignore_errors=True)
    # precompute raw+selective+gatesignal, write to variant dirs
    for v in ["raw","sel","gated"]:
        (OUT/v/"images").mkdir(parents=True,exist_ok=True); (OUT/v/"labels").mkdir(parents=True,exist_ok=True)
    tg={}
    cache={}
    for key,ip,lp,bk in items:
        im=load(ip); tg[key]=tmean(im); cache[key]=(im,ip,lp)
    thr=float(np.median(list(tg.values())))
    print(f"transmission gate thr(median 1-t)={thr:.3f}",flush=True)
    ngate=0
    for key,(im,ip,lp) in cache.items():
        raw=(np.clip(im,0,1)*255).astype(np.uint8)
        selimg=(np.clip(sel_combined(im),0,1)*255).astype(np.uint8)
        gate = tg[key]>=thr; ngate+=int(gate)
        cv2.imwrite(str(OUT/"raw"/"images"/f"{key}.png"),raw)
        cv2.imwrite(str(OUT/"sel"/"images"/f"{key}.png"),selimg)
        cv2.imwrite(str(OUT/"gated"/"images"/f"{key}.png"), selimg if gate else raw)
        for v in ["raw","sel","gated"]: shutil.copy(lp,OUT/v/"labels"/f"{key}.txt")
    print(f"gated {ngate}/{len(items)} as dense",flush=True)
    from ultralytics import YOLO
    models={k:YOLO(str(p),task="detect") for k,p in ENGINES.items()}
    rows=[]
    for v in ["raw","sel","gated"]:
        files=[str(p) for p in sorted((OUT/v/"images").glob("*.png"))]
        lp=OUT/v/"list.txt"; lp.write_text("\n".join(files)+"\n")
        yp=OUT/v/"data.yaml"; yp.write_text(yaml.safe_dump({"path":str(OUT/v),"train":str(lp),"val":str(lp),"nc":8,"names":NAMES}))
        for d,m in models.items():
            r=m.val(data=str(yp),imgsz=1024,batch=8,conf=0.001,iou=0.7,plots=False,verbose=False,project=str(OUT/v/"_run"),name=d,exist_ok=True)
            rows.append({"config":v,"engine":d,"map50":round(float(r.box.map50),4),"map5095":round(float(r.box.map),4)})
            print(f"  {v:6s} {d:7s} mAP50={rows[-1]['map50']:.4f}",flush=True)
    OUTCSV.parent.mkdir(parents=True,exist_ok=True)
    with open(OUTCSV,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["config","engine","map50","map5095"]); w.writeheader()
        for r in rows: w.writerow(r)
    print(f"\n=== FC val (pooled beta) mAP@0.5 ===")
    print(f"{'config':8s}{'clean':>8s}{'no_dcp':>8s}{'mixed':>8s}")
    for v in ["raw","sel","gated"]:
        d={r['engine']:r['map50'] for r in rows if r['config']==v}
        print(f"{v:8s}{d.get('clean',0):8.4f}{d.get('no_dcp',0):8.4f}{d.get('mixed',0):8.4f}")
    shutil.rmtree(OUT,ignore_errors=True); print("saved:",OUTCSV,flush=True)

if __name__=="__main__": main()
