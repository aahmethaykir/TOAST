"""Selective Dark Channel Prior dehazing (the selective front-end of the paper).

Same functions and parameters as the dataset-preparation script `abc_prep.py`, which
generated the selective RTTS arm (`abc/C_selective`); running it reproduces those images
bit for bit. The selective map is the *combined* cue,
alpha = [G( sqrt(CAP x transmission) * (1 - sky) )]^0.6, blended in image space and finished
with a local gamma.

Public API
----------
    dehaze(bgr_u8) -> bgr_u8
    dehaze(bgr_u8, return_haze=True) -> (bgr_u8, haze_level)   # haze_level = mean(1 - t)
"""
import cv2
import numpy as np

# ---- dehaze lib (verbatim from abc_prep.py) ----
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

# ---- public API: the paper's selective ("C") transform ----
def dehaze(bgr_u8, return_haze=False):
    """Selective dehaze a BGR uint8 frame exactly as in abc_prep.py (the C arm)."""
    im = bgr_u8.astype(np.float32) / 255.0
    J, t = dcp(im)
    a = combined_alpha(im, t)
    C_img = lg(a[..., None] * J + (1 - a[..., None]) * im, a)
    out_u8 = (np.clip(C_img, 0, 1) * 255).astype(np.uint8)
    if return_haze:
        return out_u8, float(np.mean(1 - t))   # near-free transmission proxy for fog density
    return out_u8
