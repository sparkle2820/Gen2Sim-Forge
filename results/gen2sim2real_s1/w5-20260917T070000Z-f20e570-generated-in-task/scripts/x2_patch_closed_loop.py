"""Derive /root/x2/x2_closed_loop.py from /root/w3_closed_loop.py: one new flag,
--swap-object obj=xml[,obj=xml], installed before any env is built, and
recorded in the output."""
from pathlib import Path

src = Path("/root/w3_closed_loop.py").read_text()
dst = Path("/root/x2/x2_closed_loop.py")
a = '    ap.add_argument("--output", required=True)\n'
assert src.count(a) == 1
src = src.replace(a, a + '    ap.add_argument("--swap-object", default="",\n'
                  '                    help="W5 step 6: obj=xml[,obj=xml]; replaces the LIBERO hope object XML process-wide")\n')
b = '    args = ap.parse_args()\n'
assert src.count(b) == 1
src = src.replace(b, b + '    sys.path.insert(0, "/root/x2")\n'
                  '    import x2_swap\n'
                  '    swap_map = x2_swap.parse(args.swap_object)\n'
                  '    if swap_map:\n'
                  '        x2_swap.install(swap_map)\n'
                  '        print("[x2] swapped objects: %s" % swap_map, flush=True)\n')
c = '        "steps": args.steps, "target_body": body, "target_geoms": geoms,\n'
assert src.count(c) == 1
src = src.replace(c, c + '        "swap_object": swap_map,\n')
dst.write_text(src)
print("wrote", dst, "(%d lines)" % src.count("\n"))
