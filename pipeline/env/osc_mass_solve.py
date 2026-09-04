#!/usr/bin/env python3
"""Fail-closed batched mass-matrix solves for operational-space control.

The fast matrix may come from an implementation-specific sparse gather.  A
caller can provide a slower public-API reconstruction as an independent
fallback.  We only accept that fallback when it is finite and solves the exact
same linear system for every world rejected by the fast path.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


class MassMatrixSolveError(RuntimeError):
    """Neither the fast matrix nor the independent reconstruction is usable."""

    def __init__(
        self,
        message: str,
        *,
        worlds: tuple[int, ...] = (),
        nonfinite: bool = False,
    ) -> None:
        self.worlds = tuple(int(world) for world in worlds)
        self.nonfinite = bool(nonfinite)
        super().__init__(message)


@dataclass(frozen=True)
class MassSolveResult:
    solution: torch.Tensor
    effective_mass: torch.Tensor
    fallback_worlds: tuple[int, ...]


def _solve_status(matrix: torch.Tensor, rhs: torch.Tensor):
    solution, info = torch.linalg.solve_ex(matrix, rhs, check_errors=False)
    finite_matrix = torch.isfinite(matrix).flatten(1).all(dim=1)
    finite_solution = torch.isfinite(solution).flatten(1).all(dim=1)
    return solution, info, finite_matrix & finite_solution & info.eq(0)


def _spectrum_summary(matrix: torch.Tensor, worlds: torch.Tensor) -> str:
    rows = []
    for world in worlds.tolist():
        candidate = matrix[world]
        if not bool(torch.isfinite(candidate).all()):
            rows.append(f"{world}:nonfinite")
            continue
        try:
            symmetric = 0.5 * (candidate + candidate.transpose(0, 1))
            eig = torch.linalg.eigvalsh(symmetric)
            rows.append(
                f"{world}:eig=[{float(eig.min()):.3e},{float(eig.max()):.3e}]"
            )
        except RuntimeError as exc:
            rows.append(f"{world}:spectrum_error={type(exc).__name__}")
    return ",".join(rows)


def solve_mass_system(
    fast_mass: torch.Tensor,
    rhs: torch.Tensor,
    reconstruct: Callable[[], torch.Tensor],
    *,
    context: str = "",
) -> MassSolveResult:
    """Solve ``M X = rhs`` and independently reconstruct rejected worlds.

    This is not a pseudoinverse or regularizer.  If the public reconstruction
    is also singular, the caller gets a diagnostic exception rather than a
    plausible-looking torque from a changed controller.
    """
    fast_mass = torch.as_tensor(fast_mass)
    rhs = torch.as_tensor(rhs, device=fast_mass.device, dtype=fast_mass.dtype)
    if fast_mass.ndim != 3 or fast_mass.shape[1] != fast_mass.shape[2]:
        raise ValueError(f"fast_mass must be [world,n,n], got {fast_mass.shape}")
    if rhs.ndim != 3 or rhs.shape[0] != fast_mass.shape[0] or rhs.shape[1] != fast_mass.shape[1]:
        raise ValueError(
            f"rhs must be [world,n,k] aligned with {fast_mass.shape}, got {rhs.shape}"
        )

    fast_solution, fast_info, fast_ok = _solve_status(fast_mass, rhs)
    bad = torch.nonzero(~fast_ok, as_tuple=False).flatten()
    if bad.numel() == 0:
        return MassSolveResult(fast_solution, fast_mass, ())

    public_mass = torch.as_tensor(
        reconstruct(), device=fast_mass.device, dtype=fast_mass.dtype
    )
    if public_mass.shape != fast_mass.shape:
        raise MassMatrixSolveError(
            f"{context} public mass shape {tuple(public_mass.shape)} does not match "
            f"fast mass {tuple(fast_mass.shape)}",
            worlds=tuple(int(world) for world in bad.tolist()),
        )
    public_solution, public_info, public_ok = _solve_status(public_mass, rhs)
    public_bad = bad[~public_ok.index_select(0, bad)]
    if public_bad.numel():
        label = f"{context} " if context else ""
        nonfinite = not bool(
            torch.isfinite(public_mass.index_select(0, public_bad)).all()
            and torch.isfinite(rhs.index_select(0, public_bad)).all()
        )
        raise MassMatrixSolveError(
            f"{label}mass matrix rejected by both paths; worlds={bad.tolist()} "
            f"public_bad={public_bad.tolist()} fast_info="
            f"{fast_info.index_select(0, bad).tolist()} public_info="
            f"{public_info.index_select(0, public_bad).tolist()} fast_spectrum="
            f"{_spectrum_summary(fast_mass, bad)} public_spectrum="
            f"{_spectrum_summary(public_mass, public_bad)}",
            worlds=tuple(int(world) for world in public_bad.tolist()),
            nonfinite=nonfinite,
        )

    solution = fast_solution.clone()
    effective_mass = fast_mass.clone()
    solution.index_copy_(0, bad, public_solution.index_select(0, bad))
    effective_mass.index_copy_(0, bad, public_mass.index_select(0, bad))
    return MassSolveResult(
        solution,
        effective_mass,
        tuple(int(world) for world in bad.tolist()),
    )
