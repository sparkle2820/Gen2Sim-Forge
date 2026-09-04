from __future__ import annotations

import pytest
import torch

from osc_mass_solve import MassMatrixSolveError, solve_mass_system


def test_fast_spd_path_does_not_call_fallback():
    mass = torch.diag_embed(torch.tensor([[2.0, 4.0], [3.0, 6.0]]))
    rhs = torch.ones(2, 2, 1)

    def forbidden():
        raise AssertionError("fallback called for a healthy fast matrix")

    result = solve_mass_system(mass, rhs, forbidden)
    assert result.fallback_worlds == ()
    assert torch.allclose(mass @ result.solution, rhs)
    assert result.effective_mass.data_ptr() == mass.data_ptr()


def test_singular_fast_world_uses_independent_public_matrix_only_for_that_world():
    fast = torch.stack((torch.eye(2), torch.zeros(2, 2)))
    public = torch.stack((torch.eye(2) * 7.0, torch.eye(2) * 2.0))
    rhs = torch.ones(2, 2, 1)
    calls = 0

    def reconstruct():
        nonlocal calls
        calls += 1
        return public

    result = solve_mass_system(fast, rhs, reconstruct, context="suite task=4")
    assert calls == 1
    assert result.fallback_worlds == (1,)
    assert torch.equal(result.effective_mass[0], fast[0])
    assert torch.equal(result.effective_mass[1], public[1])
    assert torch.allclose(result.effective_mass @ result.solution, rhs)


def test_nonfinite_fast_world_can_be_reconstructed():
    fast = torch.eye(2).repeat(2, 1, 1)
    fast[0, 0, 0] = float("nan")
    rhs = torch.ones(2, 2, 1)
    result = solve_mass_system(fast, rhs, lambda: torch.eye(2).repeat(2, 1, 1))
    assert result.fallback_worlds == (0,)
    assert torch.isfinite(result.solution).all()


def test_both_paths_singular_is_a_diagnostic_failure_not_a_pseudoinverse():
    singular = torch.zeros(2, 2, 2)
    rhs = torch.ones(2, 2, 1)
    with pytest.raises(MassMatrixSolveError, match=r"task=8.*worlds=\[0, 1\].*spectrum"):
        solve_mass_system(
            singular, rhs, lambda: singular.clone(), context="libero task=8"
        )


def test_nonfinite_failure_carries_machine_readable_worlds_for_outer_guard():
    broken = torch.eye(2).repeat(2, 1, 1)
    broken[1, 0, 0] = float("nan")
    with pytest.raises(MassMatrixSolveError) as caught:
        solve_mass_system(
            broken,
            torch.ones(2, 2, 1),
            lambda: broken.clone(),
            context="future task",
        )
    assert caught.value.worlds == (1,)
    assert caught.value.nonfinite is True


def test_finite_singular_failure_is_not_mislabeled_nonfinite():
    singular = torch.zeros(1, 2, 2)
    with pytest.raises(MassMatrixSolveError) as caught:
        solve_mass_system(singular, torch.ones(1, 2, 1), lambda: singular.clone())
    assert caught.value.worlds == (0,)
    assert caught.value.nonfinite is False


def test_shape_mismatch_is_refused_before_linalg():
    with pytest.raises(ValueError, match="fast_mass"):
        solve_mass_system(torch.eye(2), torch.ones(1, 2, 1), lambda: torch.eye(2))
