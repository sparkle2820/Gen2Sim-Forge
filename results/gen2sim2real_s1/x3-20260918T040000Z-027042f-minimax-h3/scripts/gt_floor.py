import sys, numpy as np
from PIL import Image
GT = sys.argv[1]
def psnr(a,b):
    m=float(np.mean((a.astype(np.float32)-b.astype(np.float32))**2)); return 99.0 if m==0 else 10*np.log10(255**2/m)
gt=[np.asarray(Image.open(f"{GT}/cam{1000+i:03d}.png").convert("RGB")) for i in range(16)]
print("GT render vs GT render (metric floor for 'vs input'):")
print("  gt[i] vs gt[0]   i=1,5,10,15:", [round(psnr(gt[i],gt[0]),1) for i in (1,5,10,15)])
print("  gt[i] vs gt[i-1] (adjacent, 6 deg):", [round(psnr(gt[i],gt[i-1]),1) for i in (1,5,10,15)])
print("  gt[i] vs gt[i+2] (12 deg):", [round(psnr(gt[i],gt[i+2]),1) for i in (0,5,10,13)])
# H3 interior frames vs the *neighbouring* target renders: is the frame closer to its own target than to +-1 target?
import os
H3 = sys.argv[2]
h3=[np.asarray(Image.open(f"{H3}/f{i:02d}.png").convert("RGB")) for i in range(16)]
rows=[]
for i in range(16):
    best=max(range(16), key=lambda j: psnr(h3[i],gt[j]))
    rows.append((i,best,round(psnr(h3[i],gt[i]),1),round(psnr(h3[i],gt[best]),1)))
print("H3 frame i -> nearest GT pose index (argmax PSNR), psnr@own, psnr@best:")
print(" ", rows)
print("  frames whose nearest GT is their own target:", sum(1 for r in rows if r[0]==r[1]), "/16")
