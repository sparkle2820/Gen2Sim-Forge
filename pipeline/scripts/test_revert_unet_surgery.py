#!/usr/bin/env python3
"""Tests for revert_unet_surgery.py.

The two checks worth testing are the ones that catch a *silently plausible*
result: a surgery that half-applies, and a surgery whose input never trained.
Both produce a loadable checkpoint that scores something, so neither shows up
as a crash.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import torch

SCRIPT = Path(__file__).with_name("revert_unet_surgery.py")


def make_ckpt(seed: int, *, unet_seed: int | None = None) -> dict:
    """A minimal checkpoint with the three parameter groups the real one has."""
    g = torch.Generator().manual_seed(seed)
    gu = torch.Generator().manual_seed(unet_seed if unet_seed is not None else seed)
    return {
        "noise_pred_net": {"w": torch.randn(4, 3, generator=gu),
                           "b": torch.randn(4, generator=gu)},
        "vision_encoder": {"w": torch.randn(5, 2, generator=g)},
        "text_encoder_lora": {"a": torch.randn(3, 3, generator=g)},
        "args": {"tag": f"seed{seed}"},
        "epoch": seed,
    }


def run(tmp: Path, *extra: str, coadapted: str = "co.pth", donor: str = "donor.pth",
        out: str = "out.pth") -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT),
         "--coadapted", str(tmp / coadapted),
         "--donor", str(tmp / donor),
         "--out", str(tmp / out), *extra],
        capture_output=True, text=True)


def test_happy_path(tmp: Path) -> None:
    """UNet comes from the donor; encoders come from the co-adapted checkpoint."""
    donor = make_ckpt(1)
    co = make_ckpt(2)
    torch.save(donor, tmp / "donor.pth")
    torch.save(co, tmp / "co.pth")

    r = run(tmp)
    assert r.returncode == 0, f"expected success, got:\n{r.stdout}\n{r.stderr}"

    got = torch.load(tmp / "out.pth", map_location="cpu", weights_only=False)
    for k, v in donor["noise_pred_net"].items():
        assert torch.equal(got["noise_pred_net"][k], v), f"UNet '{k}' is not the donor's"
    for group in ("vision_encoder", "text_encoder_lora"):
        for k, v in co[group].items():
            assert torch.equal(got[group][k], v), f"{group} '{k}' is not the co-adapted one"
    # args must follow the reverted decoder, not the fine-tune.
    assert got["args"]["tag"] == "seed1", "args should come from the donor"
    assert got["surgery"]["reverted_part"] == "noise_pred_net"
    assert set(got["surgery"]["groups_kept_from_coadapted"]) == {
        "vision_encoder", "text_encoder_lora"}
    print("PASS test_happy_path")


def test_rejects_noop_finetune(tmp: Path) -> None:
    """A 'co-adapted' checkpoint identical to the donor means training never ran.

    This is the failure that motivated the check: a training run can complete,
    write a checkpoint, and have changed nothing (wrong LR, frozen everything,
    resumed and immediately stopped). The surgery then yields a perfect copy of
    the baseline, which evaluates to the baseline score -- and reads as 'the
    method does not work' rather than 'the experiment did not happen'.
    """
    donor = make_ckpt(1)
    torch.save(donor, tmp / "donor.pth")
    torch.save(make_ckpt(1), tmp / "co.pth")  # byte-identical content

    r = run(tmp, out="noop.pth")
    assert r.returncode != 0, f"a no-op fine-tune must be rejected, got:\n{r.stdout}"
    assert "refusing to write" in (r.stdout + r.stderr)
    assert not (tmp / "noop.pth").exists(), "rejected surgery must not leave a file"

    # ...unless explicitly overridden.
    r2 = run(tmp, "--allow-noop", out="noop_ok.pth")
    assert r2.returncode == 0, f"--allow-noop should permit it:\n{r2.stdout}\n{r2.stderr}"
    assert (tmp / "noop_ok.pth").exists()
    print("PASS test_rejects_noop_finetune")


def test_rejects_shape_mismatch(tmp: Path) -> None:
    """Different architectures must fail loudly, not produce a mixed checkpoint."""
    donor = make_ckpt(1)
    co = make_ckpt(2)
    co["noise_pred_net"]["w"] = torch.randn(8, 3)  # different width
    torch.save(donor, tmp / "donor.pth")
    torch.save(co, tmp / "co.pth")

    r = run(tmp, out="bad.pth")
    assert r.returncode != 0, "shape mismatch must fail"
    assert "shape mismatch" in (r.stdout + r.stderr)
    print("PASS test_rejects_shape_mismatch")


def test_missing_part_is_named(tmp: Path) -> None:
    """The error must say which checkpoint lacked the group -- a bare 'KeyError'
    sent us looking at the wrong file once already."""
    donor = make_ckpt(1)
    co = make_ckpt(2)
    del co["vision_encoder"]
    torch.save(donor, tmp / "donor.pth")
    torch.save(co, tmp / "co.pth")

    r = run(tmp, "--part", "vision_encoder", out="miss.pth")
    assert r.returncode != 0
    combined = r.stdout + r.stderr
    assert "co-adapted" in combined and "vision_encoder" in combined, combined
    print("PASS test_missing_part_is_named")


def main() -> int:
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_happy_path(tmp)
        test_rejects_noop_finetune(tmp)
        test_rejects_shape_mismatch(tmp)
        test_missing_part_is_named(tmp)
    print("all tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
