"""Check asset restoration against partial writes and explicit failure signals.

These fixtures write real temporary files at the injected transaction boundary.
They exercise lifecycle and identity behavior independently of the expensive
CoACD generator and GPU evaluator. Real LIBERO loading belongs to the remote
smoke check, while official success remains an evaluator-owned result.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from asset_transaction import (
    DirtyAssetsError, FrozenAssetMismatch, StageReturnError, TransactionFailure,
    freeze_tree, run_asset_transaction, verify_frozen_tree,
)


class AssetTransactionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "visual.msh"
        self.path.write_bytes(b"original")
        self.calls = []

    def diff(self):
        self.calls.append("diff")
        return [] if self.path.read_bytes() == b"original" else [str(self.path)]

    def mutate(self):
        self.calls.append("mutate")
        self.path.write_bytes(b"modified")
        return 0

    def restore(self):
        self.calls.append("restore")
        self.path.write_bytes(b"original")
        return 0

    def run_condition(self, **overrides):
        callbacks = dict(preflight=self.diff, mutate=self.mutate, evaluate=lambda: {"success": False},
                         restore=self.restore, diff=self.diff)
        callbacks.update(overrides)
        return run_asset_transaction(**callbacks)

    def test_good_finish_requires_restoration_and_accepts_official_failure(self):
        self.assertEqual(self.run_condition(), {"success": False})
        self.assertEqual(self.path.read_bytes(), b"original")
        self.assertEqual(self.calls, ["diff", "mutate", "restore", "diff"])

    def test_partial_mutation_exception_restores_and_preserves_original_error(self):
        failure = RuntimeError("CoACD failed after visual write")
        def partial():
            self.mutate()
            raise failure
        with self.assertRaises(RuntimeError) as raised:
            self.run_condition(mutate=partial)
        self.assertIs(raised.exception, failure)
        self.assertEqual(self.path.read_bytes(), b"original")
        self.assertEqual(self.calls[-2:], ["restore", "diff"])

    def test_evaluation_exception_restores(self):
        failure = ValueError("evaluation incomplete")
        def evaluate():
            raise failure
        with self.assertRaises(ValueError) as raised:
            self.run_condition(evaluate=evaluate)
        self.assertIs(raised.exception, failure)
        self.assertEqual(self.path.read_bytes(), b"original")

    def test_frozen_condition_failure_restores_before_evaluation(self):
        def verify():
            raise RuntimeError("unexpected hull file identity")
        with self.assertRaisesRegex(RuntimeError, "unexpected hull"):
            self.run_condition(verify=verify, evaluate=lambda: self.fail("evaluation ran"))
        self.assertEqual(self.path.read_bytes(), b"original")

    def test_system_exit_and_keyboard_interrupt_restore_and_propagate(self):
        for failure in (SystemExit(3), KeyboardInterrupt()):
            with self.subTest(exception=type(failure).__name__):
                def evaluate():
                    raise failure
                with self.assertRaises(type(failure)) as raised:
                    self.run_condition(evaluate=evaluate)
                self.assertIs(raised.exception, failure)
                self.assertEqual(self.path.read_bytes(), b"original")

    def test_restore_nonzero_fails_even_if_bytes_are_clean(self):
        def restore():
            self.restore()
            return 1
        with self.assertRaises(TransactionFailure) as raised:
            self.run_condition(restore=restore)
        self.assertIsNone(raised.exception.primary_error)
        self.assertIsInstance(raised.exception.restore_errors[0], StageReturnError)
        self.assertEqual(self.calls[-1], "diff")

    def test_restore_zero_with_dirty_diff_fails(self):
        with self.assertRaises(TransactionFailure) as raised:
            self.run_condition(restore=lambda: 0)
        self.assertIn("still differs", str(raised.exception))

    def test_primary_and_restore_errors_are_both_visible(self):
        primary = RuntimeError("evaluation failed")
        cleanup = OSError("restore IO failed")
        def evaluate():
            raise primary
        def restore():
            raise cleanup
        with self.assertRaises(TransactionFailure) as raised:
            self.run_condition(evaluate=evaluate, restore=restore)
        self.assertIs(raised.exception.primary_error, primary)
        self.assertIs(raised.exception.__cause__, primary)
        self.assertIs(raised.exception.restore_errors[0], cleanup)
        self.assertEqual(len(raised.exception.restore_errors), 2)

    def test_dirty_preflight_leaves_existing_files_untouched(self):
        self.path.write_bytes(b"foreign")
        with self.assertRaises(DirtyAssetsError):
            self.run_condition()
        self.assertEqual(self.path.read_bytes(), b"foreign")
        self.assertEqual(self.calls, ["diff"])

    def test_mutation_nonzero_or_missing_return_restores_and_skips_eval(self):
        for rc in (1, None, False):
            with self.subTest(returncode=rc):
                def mutate():
                    self.mutate()
                    return rc
                with self.assertRaises(StageReturnError):
                    self.run_condition(mutate=mutate, evaluate=lambda: self.fail("evaluation ran"))
                self.assertEqual(self.path.read_bytes(), b"original")

    def test_original_condition_also_checks_cleanup(self):
        self.assertEqual(self.run_condition(mutate=None), {"success": False})
        self.assertNotIn("mutate", self.calls)


class FrozenIdentityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.obj = self.root / "turbosquid_objects" / "basket"
        self.obj.mkdir(parents=True)
        (self.obj / "basket.xml").write_bytes(b"aaaa")
        self.scope = "turbosquid_objects/basket"

    def test_manifest_json_roundtrip_and_equal_size_byte_change(self):
        frozen = json.loads(json.dumps(freeze_tree(self.root, [self.scope])))
        verify_frozen_tree(self.root, frozen)
        (self.obj / "basket.xml").write_bytes(b"bbbb")
        with self.assertRaises(FrozenAssetMismatch) as raised:
            verify_frozen_tree(self.root, frozen)
        self.assertEqual(raised.exception.changed, (self.scope + "/basket.xml",))

    def test_added_or_missing_hull_files_fail(self):
        hull = self.obj / "hull.obj"
        hull.write_bytes(b"hull")
        frozen = freeze_tree(self.root, [self.scope])
        hull.unlink()
        (self.obj / "new_hull.obj").write_bytes(b"hull")
        with self.assertRaises(FrozenAssetMismatch) as raised:
            verify_frozen_tree(self.root, frozen)
        self.assertEqual(raised.exception.missing, (self.scope + "/hull.obj",))
        self.assertEqual(raised.exception.added, (self.scope + "/new_hull.obj",))

    def test_explicit_file_scope_and_scope_path_refusal(self):
        frozen = freeze_tree(self.root, [self.scope + "/basket.xml"])
        self.assertEqual(len(frozen["files"]), 1)
        for scope in ("../outside", "/absolute", "C:/outside", "a\\b", ""):
            with self.subTest(scope=scope), self.assertRaises(ValueError):
                freeze_tree(self.root, [scope])

    def test_empty_scope_fails(self):
        with self.assertRaises(ValueError):
            freeze_tree(self.root, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
