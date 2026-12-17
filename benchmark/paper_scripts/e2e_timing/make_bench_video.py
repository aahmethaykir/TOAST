"""300 dense-fog Foggy Cityscapes frames (beta=0.02) at 1024x512 -> mp4, for the end-to-end timing."""
import glob, cv2
fr = sorted(glob.glob("/home/user/dehaze_bench/foggy_cs_native/leftImg8bit_foggy/val/*/*_beta_0.02.png"))[:300]
vw = cv2.VideoWriter("/home/user/dehaze_bench/e2e_bench_b002.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (1024, 512))
for p in fr:
    vw.write(cv2.resize(cv2.imread(p), (1024, 512), interpolation=cv2.INTER_AREA))
vw.release(); print(f"bench video: {len(fr)} frames at 1024x512")
