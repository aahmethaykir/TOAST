import glob, csv, time
from pathlib import Path
import numpy as np
from pyfade import fade

TESTDIR = Path("/home/user/dehaze_bench/abc/A_raw/images/test")  # raw RTTS test images (symlinks)
OUT = Path("/path/to/repo/benchmark/results/rtts_test_fade.csv")
files = sorted(glob.glob(str(TESTDIR/"*.png")) + glob.glob(str(TESTDIR/"*.jpg")))
print(f"scoring {len(files)} RTTS test images with FADE...", flush=True)
rows=[]; t0=time.time()
for i,f in enumerate(files,1):
    try: v=float(fade(f))
    except Exception as e: v=float('nan'); print("err",f,e)
    rows.append((Path(f).stem, v))
    if i%100==0: print(f"  {i}/{len(files)}  ({(time.time()-t0)/i:.2f}s/img)", flush=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT,"w",newline="") as fp:
    w=csv.writer(fp); w.writerow(["stem","fade"]); w.writerows(rows)
vals=np.array([v for _,v in rows if v==v])
q=np.quantile(vals,[0,.25,.5,.75,1.0])
print(f"\nFADE on {len(vals)} imgs: min={q[0]:.3f} Q25={q[1]:.3f} median={q[2]:.3f} Q75={q[3]:.3f} max={q[4]:.3f} mean={vals.mean():.3f}")
# strata: densest 25% (fade>=Q75) and lightest 25% (fade<=Q25)
dense=[s for s,v in rows if v==v and v>=q[3]]
light=[s for s,v in rows if v==v and v<=q[1]]
Path("/path/to/work/rtts_dense_stems.txt").write_text("\n".join(dense))
Path("/path/to/work/rtts_light_stems.txt").write_text("\n".join(light))
print(f"dense stratum (FADE>={q[3]:.3f}): {len(dense)} imgs ; light (<= {q[1]:.3f}): {len(light)} imgs")
print("saved:", OUT, flush=True)
