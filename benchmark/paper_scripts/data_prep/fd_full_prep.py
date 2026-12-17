"""Full Foggy Driving (101 imgs) prep: convert bboxGt->YOLO, dehaze (raw/uniform/selective),
FADE-score each image, define dense/light strata (+ FD official testdense list).
CPU only. Output: ~/dehaze_bench/fd_full/<variant>/{images,labels} + fade csv + strata."""
import csv, shutil
from pathlib import Path
import cv2, numpy as np
from pyfade import fade

FD = Path.home() / "dehaze_bench" / "Foggy_Driving" / "Foggy_Driving"
OUT = Path.home() / "dehaze_bench" / "fd_full"
PROJ = Path("/path/to/repo")
NAMES = ["person","car","train","rider","bicycle","motorcycle","bus","truck"]
VARIANTS = ["raw","dcp_gamma","sel_trans","sel_combined"]
MAXDIM = 1024

def box(i,r): return cv2.boxFilter(i,-1,(2*r+1,2*r+1),borderType=cv2.BORDER_REFLECT)
def gf(g,p,r,e):
    mI,mp=box(g,r),box(p,r); a=(box(g*p,r)-mI*mp)/(box(g*g,r)-mI*mI+e); b=mp-a*mI; return box(a,r)*g+box(b,r)
def ss(e0,e1,x):
    t=np.clip((x-e0)/(e1-e0+1e-9),0,1); return t*t*(3-2*t)
def dc(im,w=15): return cv2.erode(im.min(2),np.ones((w,w),np.uint8))
def atm(im,d):
    f=d.ravel(); k=max(int(f.size*0.001),1); idx=np.argpartition(f,-k)[-k:]; pix=im.reshape(-1,3)[idx]
    return np.clip(pix[pix.sum(1).argmax()],0.1,1.0)
def dcp(im,w=15,omega=0.97,t0=0.08):
    A=atm(im,dc(im,w)); t=1-omega*dc(im/A,w)
    gray=cv2.cvtColor((im*255).astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32)/255
    t=np.clip(gf(gray,t.astype(np.float32),40,1e-3),t0,1); return np.clip((im-A)/t[...,None]+A,0,1),t
def gg(img,g=2.2): return np.clip(img,0,1)**(1/g)
def lg(img,a,g=2.2): return np.clip(img,1e-6,1)**(1/(1+(g-1)*a)[...,None])
def maps(im,t):
    hsv=cv2.cvtColor((im*255).astype(np.uint8),cv2.COLOR_BGR2HSV).astype(np.float32); S,V=hsv[...,1]/255,hsv[...,2]/255
    gray=cv2.cvtColor((im*255).astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32)/255
    m=box(gray,7); std=np.sqrt(np.maximum(box(gray*gray,7)-m*m,0)); sky=ss(0.55,0.78,V)*(1-ss(0.012,0.045,std))
    tr=ss(0.15,0.75,1-t); cap=ss(0.05,0.45,V-S); out={}
    for k,b in {"trans":tr,"combined":np.sqrt(np.clip(cap,0,1)*np.clip(tr,0,1))}.items():
        a=gf(gray,np.clip(b*(1-sky),0,1).astype(np.float32),30,1e-3); out[k]=np.clip(a,0,1)**0.6
    return out
def make(im,v):
    if v=="raw": return im
    J,t=dcp(im)
    if v=="dcp_gamma": return gg(J)
    return lg((a:=maps(im,t)[v.replace("sel_","")])[...,None]*J+(1-a[...,None])*im,a)

def bbox_to_yolo(bpath, W, H):
    lines=[]
    for ln in Path(bpath).read_text().splitlines():
        p=ln.split()
        if len(p)<5: continue
        c=int(float(p[0])); x1,y1,x2,y2=map(float,p[1:5])
        cx=((x1+x2)/2)/W; cy=((y1+y2)/2)/H; w=abs(x2-x1)/W; h=abs(y2-y1)/H
        if w<=0 or h<=0: continue
        lines.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines

def main():
    rels=[r.strip() for r in (FD/"lists_file_names"/"leftImg8bit_testall_filenames.txt").read_text().splitlines() if r.strip()]
    print(f"FD testall: {len(rels)} images", flush=True)
    if OUT.exists(): shutil.rmtree(OUT, ignore_errors=True)
    for v in VARIANTS:
        (OUT/v/"images").mkdir(parents=True, exist_ok=True); (OUT/v/"labels").mkdir(parents=True, exist_ok=True)
    fade_rows=[]; clsfreq={}
    for n,rel in enumerate(rels,1):
        ip=FD/rel
        bp=FD/(rel.replace("leftImg8bit/","bboxGt/",1).replace("_leftImg8bit.png",".txt"))
        bgr=cv2.imread(str(ip))
        if bgr is None or not bp.exists():
            print("skip",rel,"img?",bgr is not None,"bbox?",bp.exists()); continue
        H,W=bgr.shape[:2]
        yolo=bbox_to_yolo(bp,W,H)
        for ln in yolo: clsfreq[int(ln.split()[0])]=clsfreq.get(int(ln.split()[0]),0)+1
        stem=Path(rel).name.replace("_leftImg8bit.png","")
        # FADE on raw
        try: fade_rows.append((stem, float(fade(str(ip)))))
        except Exception as e: fade_rows.append((stem, float('nan'))); print("fade err",stem,e)
        # resize for processing + write each variant
        b=bgr
        if max(H,W)>MAXDIM:
            s=MAXDIM/max(H,W); b=cv2.resize(bgr,(int(W*s),int(H*s)))
        im=b.astype(np.float32)/255
        for v in VARIANTS:
            out=make(im,v)
            cv2.imwrite(str(OUT/v/"images"/f"{stem}.png"),(np.clip(out,0,1)*255).astype(np.uint8))
            (OUT/v/"labels"/f"{stem}.txt").write_text("\n".join(yolo)+"\n")
        if n%25==0: print(f"  {n}/{len(rels)}",flush=True)
    # FADE strata
    vals=np.array([v for _,v in fade_rows if v==v]); q=np.quantile(vals,[.25,.5,.75])
    dense=[s for s,v in fade_rows if v==v and v>=q[2]]; light=[s for s,v in fade_rows if v==v and v<=q[0]]
    Path("/path/to/work/fd_dense_stems.txt").write_text("\n".join(dense))
    Path("/path/to/work/fd_light_stems.txt").write_text("\n".join(light))
    # FD official dense list -> stems
    fdden=[Path(r.strip()).name.replace("_leftImg8bit.png","") for r in (FD/"lists_file_names"/"leftImg8bit_testdense_filenames.txt").read_text().splitlines() if r.strip()]
    Path("/path/to/work/fd_official_dense_stems.txt").write_text("\n".join(fdden))
    OUTCSV=PROJ/"benchmark/results/fd_full_fade.csv"; OUTCSV.parent.mkdir(parents=True,exist_ok=True)
    with open(OUTCSV,"w",newline="") as f:
        w=csv.writer(f); w.writerow(["stem","fade"]); w.writerows(fade_rows)
    print(f"\nclass freq: {dict(sorted(clsfreq.items()))}")
    print(f"FADE on {len(vals)} imgs: Q25={q[0]:.3f} median={q[1]:.3f} Q75={q[2]:.3f} mean={vals.mean():.3f} max={vals.max():.3f}")
    print(f"FADE-dense(>= {q[2]:.3f}): {len(dense)} ; FADE-light(<= {q[0]:.3f}): {len(light)} ; FD-official-dense: {len(fdden)}")
    print("prep done ->", OUT, flush=True)

if __name__=="__main__": main()
