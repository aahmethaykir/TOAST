"""A/B/C experiment data prep on RTTS (real fog, 4322 imgs, 5 classes).
Split 70/15/15 (seed 0). Build 3 preprocessing-consistent datasets:
  A = raw            (symlinks, no copies)
  B = uniform DCP+global gamma
  C = selective dehaze + local gamma (combined = CAP x transmission)
Each arm: images/{train,val,test} + labels/{...} + data.yaml. DCP computed once/img."""
import os, random, shutil
from pathlib import Path
import cv2, numpy as np, yaml

B = Path.home() / "dehaze_bench"
RTTS = B / "rtts_exp" / "raw"
ABC = B / "abc"
NAMES = ["person", "car", "train", "rider", "bicycle", "motorcycle", "bus", "truck"]
ARMS = ["A_raw", "B_uniform", "C_selective"]

# ---- dehaze lib ----
def box(i, r): return cv2.boxFilter(i, -1, (2*r+1, 2*r+1), borderType=cv2.BORDER_REFLECT)
def gf(g, p, r, e):
    mI, mp = box(g, r), box(p, r); a = (box(g*p, r)-mI*mp)/(box(g*g, r)-mI*mI+e); b = mp-a*mI
    return box(a, r)*g+box(b, r)
def ss(e0, e1, x):
    t = np.clip((x-e0)/(e1-e0+1e-9), 0, 1); return t*t*(3-2*t)
def dc(im, w=15): return cv2.erode(im.min(2), np.ones((w, w), np.uint8))
def atm(im, d):
    f = d.ravel(); k = max(int(f.size*0.001), 1); idx = np.argpartition(f, -k)[-k:]
    pix = im.reshape(-1, 3)[idx]; return np.clip(pix[pix.sum(1).argmax()], 0.1, 1.0)
def dcp(im, w=15, omega=0.97, t0=0.08):
    A = atm(im, dc(im, w)); t = 1-omega*dc(im/A, w)
    gray = cv2.cvtColor((im*255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)/255
    t = np.clip(gf(gray, t.astype(np.float32), 40, 1e-3), t0, 1)
    return np.clip((im-A)/t[..., None]+A, 0, 1), t
def gg(img, g=2.2): return np.clip(img, 0, 1)**(1/g)
def lg(img, a, g=2.2): return np.clip(img, 1e-6, 1)**(1/(1+(g-1)*a)[..., None])
def combined_alpha(im, t):
    hsv = cv2.cvtColor((im*255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    S, V = hsv[..., 1]/255, hsv[..., 2]/255
    gray = cv2.cvtColor((im*255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)/255
    m = box(gray, 7); std = np.sqrt(np.maximum(box(gray*gray, 7)-m*m, 0))
    sky = ss(0.55, 0.78, V)*(1-ss(0.012, 0.045, std))
    cap = ss(0.05, 0.45, V-S); tr = ss(0.15, 0.75, 1-t)
    comb = np.sqrt(np.clip(cap, 0, 1)*np.clip(tr, 0, 1))
    a = gf(gray, np.clip(comb*(1-sky), 0, 1).astype(np.float32), 30, 1e-3)
    return np.clip(a, 0, 1)**0.6

def main():
    imgs = sorted(p for p in (RTTS/"images").iterdir()
                  if p.suffix.lower() in (".png", ".jpg", ".jpeg") and (RTTS/"labels"/(p.stem+".txt")).exists())
    random.seed(0); random.shuffle(imgs)
    n = len(imgs); ntr, nva = int(n*0.70), int(n*0.15)
    split = {"train": imgs[:ntr], "val": imgs[ntr:ntr+nva], "test": imgs[ntr+nva:]}
    print(f"RTTS {n} imgs -> train {len(split['train'])} val {len(split['val'])} test {len(split['test'])}", flush=True)

    if ABC.exists(): shutil.rmtree(ABC, ignore_errors=True)
    for arm in ARMS:
        for s in split:
            (ABC/arm/"images"/s).mkdir(parents=True, exist_ok=True)
            (ABC/arm/"labels"/s).mkdir(parents=True, exist_ok=True)
    (ABC/"split.txt").parent.mkdir(parents=True, exist_ok=True)
    (ABC/"split.txt").write_text("\n".join(f"{s}\t{p.stem}" for s in split for p in split[s]))

    done = 0
    for s, files in split.items():
        for ip in files:
            stem = ip.stem; lab = RTTS/"labels"/(stem+".txt")
            # A = raw (symlink)
            dstA = ABC/"A_raw"/"images"/s/(stem+ip.suffix)
            try: os.symlink(ip, dstA)
            except FileExistsError: pass
            shutil.copy(lab, ABC/"A_raw"/"labels"/s/(stem+".txt"))
            # B, C from one DCP
            bgr = cv2.imread(str(ip))
            if bgr is None: continue
            im = bgr.astype(np.float32)/255
            J, t = dcp(im)
            B_img = gg(J)
            a = combined_alpha(im, t); C_img = lg(a[..., None]*J+(1-a[..., None])*im, a)
            cv2.imwrite(str(ABC/"B_uniform"/"images"/s/(stem+".png")), (np.clip(B_img, 0, 1)*255).astype(np.uint8))
            cv2.imwrite(str(ABC/"C_selective"/"images"/s/(stem+".png")), (np.clip(C_img, 0, 1)*255).astype(np.uint8))
            shutil.copy(lab, ABC/"B_uniform"/"labels"/s/(stem+".txt"))
            shutil.copy(lab, ABC/"C_selective"/"labels"/s/(stem+".txt"))
            done += 1
            if done % 200 == 0: print(f"  processed {done}/{n}", flush=True)

    for arm in ARMS:
        y = {"path": str(ABC/arm), "train": "images/train", "val": "images/val", "test": "images/test",
             "nc": 8, "names": NAMES}
        (ABC/arm/"data.yaml").write_text(yaml.safe_dump(y))
    print("DONE prep ->", ABC, flush=True)

if __name__ == "__main__":
    main()
