"""Exercise the transaction against the repository's real backup implementation.

Set LIBERO_BACKUP_MODULE to the checked local libero_asset_backup.py path. The
fixture contains both a scene copy and the operative object. A partial swap edits
real visual/XML/texture files and creates collision_coacd before raising, so the
test checks actual resolver, diff, and restore behavior through the new boundary.
"""
from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

from asset_transaction import checked_backup_diff, freeze_tree, run_asset_transaction, verify_frozen_tree


class RealBackupIntegrationTests(unittest.TestCase):
    def test_partial_visual_swap_restores_runtime_object_and_preserves_scene_copy(self):
        source = (Path(os.environ["LIBERO_BACKUP_MODULE"]) if os.environ.get("LIBERO_BACKUP_MODULE")
                  else Path(__file__).resolve().parents[2] / "assets/libero_asset_backup.py")
        spec = importlib.util.spec_from_file_location("tested_libero_asset_backup", source)
        backup_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(backup_module)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            assets, backup = root / "assets", root / "backup"
            scene = assets / "scenes" / "black_book"
            runtime = assets / "turbosquid_objects" / "black_book"
            scene.mkdir(parents=True)
            (runtime / "visual").mkdir(parents=True)
            (scene / "black_book.xml").write_bytes(b"scene source")
            files = {
                "black_book.xml": b"runtime source", "visual/body.msh": b"mesh source",
                "texture.png": b"texture source",
            }
            for name, content in files.items():
                (runtime / name).write_bytes(content)
            backup_module.backup_once(assets, backup)
            frozen = freeze_tree(assets, ["turbosquid_objects/black_book"])
            self.assertEqual(backup_module.object_dir(assets, "black_book"), runtime)

            failure = RuntimeError("collision generator failed after visual mutation")
            def mutate():
                for name in files:
                    (runtime / name).write_bytes(b"modified " + files[name])
                (runtime / "collision_coacd").mkdir()
                (runtime / "collision_coacd" / "hull.obj").write_bytes(b"hull")
                raise failure

            def diff():
                return checked_backup_diff(assets, backup, ["black_book"],
                                           object_dir=backup_module.object_dir,
                                           diff_objects=backup_module.diff_objects)

            def restore():
                backup_module.restore(assets, backup, ["black_book"])
                return 0

            with self.assertRaises(RuntimeError) as raised:
                run_asset_transaction(preflight=diff, mutate=mutate,
                                      evaluate=lambda: self.fail("evaluation ran"), restore=restore, diff=diff)
            self.assertIs(raised.exception, failure)
            self.assertEqual(diff(), [])
            verify_frozen_tree(assets, frozen)
            self.assertEqual((scene / "black_book.xml").read_bytes(), b"scene source")

    def test_missing_backup_xml_fails_before_mutation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            assets, backup = root / "assets", root / "backup"
            (assets / "objects" / "basket").mkdir(parents=True)
            backup.mkdir()
            (assets / "objects" / "basket" / "basket.xml").write_bytes(b"xml")
            with self.assertRaises(FileNotFoundError):
                checked_backup_diff(assets, backup, ["basket"],
                                    object_dir=lambda assets, name: assets / "objects" / name,
                                    diff_objects=lambda *args: [])

    def test_equal_size_mtime_changes_override_fast_clean_diff(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            assets, backup = root / "assets", root / "backup"
            for directory in (assets, backup):
                (directory / "objects" / "basket").mkdir(parents=True)
                path = directory / "objects" / "basket" / "basket.xml"
                path.write_bytes(b"old!")
                os.utime(path, (1000000, 1000000))
            changed = assets / "objects" / "basket" / "basket.xml"
            changed.write_bytes(b"new!")
            os.utime(changed, (1000000, 1000000))
            differences = checked_backup_diff(assets, backup, ["basket"],
                                               object_dir=lambda assets, name: assets / "objects" / name,
                                               diff_objects=lambda *args: [])
            self.assertEqual(differences, [str(changed)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
