"""Time and memory-profile the gate step alone, on the arms already built.

The four-arm run died without a traceback partway through seed43's gates, so the
question is which measurement costs what.  Everything here reads artefacts that
already exist under /root/w5c; nothing is rebuilt.
"""
import glob
import os
import resource
import sys
import time

sys.path.insert(0, "/root/a07_testrepo/pipeline/assets")


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0 / 1024.0


for tag in sys.argv[1:]:
    d = "/root/w5c/" + tag
    visual = d + "/canonical.obj"
    hulls = sorted(glob.glob(d + "/coacd/assets/*/part_*.obj"))
    print("== %s: %s, %d hulls" % (tag, os.path.basename(visual), len(hulls)), flush=True)

    import asset_gates as G
    t = time.perf_counter()
    r = G.check_watertight(hulls, visual)
    print("   watertight %5.1fs peak %.1f GB -> %s" % (time.perf_counter() - t, rss_gb(),
                                                       r.passed), flush=True)

    from coacd_solid_metrics import measure_solid_coverage
    t = time.perf_counter()
    try:
        cov = measure_solid_coverage(visual, hulls, seed=0)
        print("   solid      %5.1fs peak %.1f GB -> under %.4f over %.4f"
              % (time.perf_counter() - t, rss_gb(), cov["under_coverage"],
                 cov["over_coverage"]), flush=True)
    except Exception as exc:  # noqa: BLE001
        print("   solid      %5.1fs peak %.1f GB -> refused: %s"
              % (time.perf_counter() - t, rss_gb(), str(exc)[:120]), flush=True)

    from pathlib import Path
    from coacd_surface_metrics import measure_surface_hausdorff
    t = time.perf_counter()
    h = measure_surface_hausdorff(Path(visual), Path(hulls[0]).parents[2],
                                  scale=(1.0, 1.0, 1.0), seed=0)
    print("   hausdorff  %5.1fs peak %.1f GB -> %.5f norm (%.2f mm)"
          % (time.perf_counter() - t, rss_gb(),
             h["sampled_symmetric_hausdorff_normalized"],
             h["sampled_symmetric_hausdorff_mm"]), flush=True)
