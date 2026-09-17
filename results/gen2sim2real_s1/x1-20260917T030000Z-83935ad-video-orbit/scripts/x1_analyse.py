import json, math, numpy as np
fit = json.load(open("/root/x1_video/x1_fit_G01.json"))
test = json.load(open("/root/w5_appearance/run/camera_test_G01.json"))["cameras"]
az = []; pol = []
for c in test:
    T = np.array(c["T_world_camera"]); p = T[:3, 3]; r = np.linalg.norm(p)
    az.append(math.degrees(math.atan2(p[1], p[0])) % 360); pol.append(math.degrees(math.acos(p[2] / r)))
az, pol = np.array(az), np.array(pol)
print("test views: %d, polar range %.1f-%.1f, az sorted %s" % (len(az), pol.min(), pol.max(), np.round(np.sort(az)).astype(int).tolist()))
def angdist(a, lo, hi):
    # angular distance from azimuth a to the arc [lo,hi] (deg)
    a = a % 360
    if lo <= a <= hi: return 0.0
    return min((a - hi) % 360, (lo - a) % 360)
for row in fit["rows"]:
    ps = np.array(row["psnr_per_view"])
    tag = row["tag"]
    span = 90 if "90" in tag else (30 if "30" in tag else None)
    if span is None:
        print("%-16s mean %.2f" % (tag, ps.mean())); continue
    d = np.array([angdist(a, 45, 45 + span) for a in az])
    inside, near, far = d == 0, (d > 0) & (d <= 45), d > 45
    print("%-16s inside-arc(n=%d) %.2f | within45deg(n=%d) %.2f | beyond(n=%d) %.2f | min %.2f at az %d polar %d" % (
        tag, inside.sum(), ps[inside].mean(), near.sum(), ps[near].mean(), far.sum(), ps[far].mean(), ps.min(), az[ps.argmin()], pol[ps.argmin()]))
print()
for t in ("z90", "z30"):
    m = json.load(open(f"/root/x1_video/gen/{t}/poses.json"))
    print(t, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if k.startswith("zoe") or k in ("d_used", "d_true_m", "translation_scale_to_metric")})
for t in ("g90", "z90", "g30", "z30"):
    v = json.load(open(f"/root/x1_video/gen/{t}/vggt.json"))
    print(t, "vggt gen rot err per frame:", [round(x, 1) for x in v["gen"]["rot_err_deg"]])
