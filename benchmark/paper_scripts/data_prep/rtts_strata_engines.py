"""RTTS + FoggyCS-trained engines + FADE stratification.
Take RTTS test images (FADE already scored -> dense/light strata), dehaze with
raw/uniform/selective, evaluate with the Foggy-Cityscapes-trained engines
(clean/no_dcp/mixed). Mirror of the Foggy Driving analysis, on RTTS.
Q: on FADE-dense real RTTS frames, does selective dehazing help the 'clean' model (trained on DCP+gamma-dehazed Foggy Cityscapes)?"""
import csv, shutil
from pathlib import Path
import cv2, numpy as np, yaml

PROJ = Path("/path/to/repo")
ABC = Path.home()/"dehaze_bench"/"abc"/"A_raw"   # raw RTTS test images (symlinks) + labels
SRC_IMG = ABC/"images"/"test"; SRC_LAB = ABC/"labels"/"test"
OUTROOT = Path.home()/"dehaze_bench"/"rtts_strata"
NAMES=["person","car","train","rider","bicycle","motorcycle","bus","truck"]
ENGINES={"clean":PROJ/"dehazing_app/runs/detect/yolo26m_clean_only-4/weights/best.engine",
         "no_dcp":PROJ/"dehazing_app/runs/detect/yolo26m_mixed_no_dcp/weights/best.engine",
         "mixed":PROJ/"dehazing_app/runs/detect/yolo26m_mixed_v2/weights/best.engine"}
VARIANTS=["raw","dcp_gamma","sel_trans","sel_combined"]
STRATA={"all":None,"fade_dense":"/path/to/work/rtts_dense_stems.txt","fade_light":"/path/to/work/rtts_light_stems.txt"}
MAXDIM=1024
OUTCSV=PROJ/"benchmark/results/rtts_strata_engines.csv"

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

def main():
    from ultralytics import YOLO
    imgs=sorted(SRC_IMG.glob("*.png"))
    print(f"RTTS test images: {len(imgs)}",flush=True)
    if OUTROOT.exists(): shutil.rmtree(OUTROOT,ignore_errors=True)
    # phase1: dehaze each variant once
    for v in VARIANTS:
        (OUTROOT/v/"images").mkdir(parents=True,exist_ok=True); (OUTROOT/v/"labels").mkdir(parents=True,exist_ok=True)
    for n,ip in enumerate(imgs,1):
        bgr=cv2.imread(str(ip));
        if bgr is None: continue
        h,w=bgr.shape[:2]
        if max(h,w)>MAXDIM: s=MAXDIM/max(h,w); bgr=cv2.resize(bgr,(int(w*s),int(h*s)))
        im=bgr.astype(np.float32)/255; stem=ip.stem
        lab=SRC_LAB/f"{stem}.txt"
        for v in VARIANTS:
            cv2.imwrite(str(OUTROOT/v/"images"/f"{stem}.png"),(np.clip(make(im,v),0,1)*255).astype(np.uint8))
            if lab.exists(): shutil.copy(lab,OUTROOT/v/"labels"/f"{stem}.txt")
        if n%150==0: print(f"  dehazed {n}/{len(imgs)}",flush=True)
    print("phase1 done; evaluating...",flush=True)
    # phase2: eval engines x variants x strata
    models={k:YOLO(str(p),task="detect") for k,p in ENGINES.items()}
    def stems(st):
        return None if STRATA[st] is None else set(s.strip() for s in Path(STRATA[st]).read_text().splitlines() if s.strip())
    rows=[]
    for st in STRATA:
        keep=stems(st)
        for v in VARIANTS:
            idir=OUTROOT/v/"images"
            files=[str(p) for p in sorted(idir.glob("*.png")) if (keep is None or p.stem in keep)]
            tmp=OUTROOT/v/f"_eval_{st}"; tmp.mkdir(exist_ok=True)
            lp=tmp/"list.txt"; lp.write_text("\n".join(files)+"\n")
            yp=tmp/"data.yaml"; yp.write_text(yaml.safe_dump({"path":str(OUTROOT/v),"train":str(lp),"val":str(lp),"nc":8,"names":NAMES}))
            for d,m in models.items():
                r=m.val(data=str(yp),imgsz=1024,batch=16,conf=0.001,iou=0.7,plots=False,verbose=False,project=str(tmp),name=d,exist_ok=True)
                rows.append({"stratum":st,"variant":v,"engine":d,"n":len(files),"map50":round(float(r.box.map50),4),"map5095":round(float(r.box.map),4)})
                print(f"  [{st:11s}] {v:14s} {d:7s} n={len(files):3d} mAP50={rows[-1]['map50']:.4f}",flush=True)
    OUTCSV.parent.mkdir(parents=True,exist_ok=True)
    with open(OUTCSV,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["stratum","variant","engine","n","map50","map5095"]); w.writeheader()
        for r in rows: w.writerow(r)
    for st in STRATA:
        n=[r['n'] for r in rows if r['stratum']==st][0]
        print(f"\n=== RTTS {st} (n={n}) mAP@0.5 ===")
        print(f"{'variant':14s}{'clean':>8s}{'no_dcp':>8s}{'mixed':>8s}")
        for v in VARIANTS:
            dd={r['engine']:r['map50'] for r in rows if r['stratum']==st and r['variant']==v}
            print(f"{v:14s}{dd.get('clean',0):8.4f}{dd.get('no_dcp',0):8.4f}{dd.get('mixed',0):8.4f}")
    print("saved:",OUTCSV,flush=True)

if __name__=="__main__": main()
