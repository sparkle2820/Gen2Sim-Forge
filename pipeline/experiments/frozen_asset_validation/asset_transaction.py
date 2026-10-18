"""Guard an installed-asset experiment and verify frozen asset file identities.

The caller owns the single-process experiment schedule, original asset backup,
runtime-object resolution, and evaluation-result validation. Callbacks have no
implicit imports or GPU work. A return value is released only after restoration
returns integer zero and the post-restoration comparison reports an empty diff.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import TypeVar, cast

T = TypeVar("T")
_RUNTIME_PATTERNS = ("*.xml", "visual/*.msh", "*.png", "*.jpg", "*.jpeg")


class DirtyAssetsError(RuntimeError):
    """The original condition differs from its checked backup."""

    def __init__(self, differences: Sequence[str]):
        self.differences = tuple(differences)
        super().__init__(f"asset preflight differs from backup: {list(self.differences)}")


class StageReturnError(RuntimeError):
    """A mutating command returned something other than integer zero."""

    def __init__(self, stage: str, returncode: object):
        self.stage, self.returncode = stage, returncode
        super().__init__(f"{stage} returned {returncode!r}; expected integer 0")


class TransactionFailure(RuntimeError):
    """Cleanup failed, with the primary experiment exception retained separately."""

    def __init__(self, primary_error: BaseException | None, restore_errors: Sequence[BaseException]):
        self.primary_error = primary_error
        self.restore_errors = tuple(restore_errors)
        parts = []
        if primary_error is not None:
            parts.append(f"experiment: {type(primary_error).__name__}: {primary_error}")
        parts.extend(f"restore: {type(error).__name__}: {error}" for error in restore_errors)
        super().__init__("; ".join(parts))


def _require_zero(stage: str, returncode: object) -> None:
    # bool and None are common accidental success values at a CLI boundary.
    if type(returncode) is not int or returncode != 0:
        raise StageReturnError(stage, returncode)


def run_asset_transaction(
    *,
    preflight: Callable[[], Sequence[str]],
    mutate: Callable[[], int] | None,
    evaluate: Callable[[], T],
    restore: Callable[[], int],
    diff: Callable[[], Sequence[str]],
    verify: Callable[[], None] | None = None,
) -> T:
    """Run one condition, restoring after partial mutation, evaluation or cancellation.

    ``preflight`` compares the selected runtime objects with the original backup;
    a dirty preflight raises before any mutation or restoration. ``mutate=None``
    supports the original condition. ``verify`` checks the frozen condition files
    after mutation. ``evaluate`` must raise on an incomplete/failed evaluation;
    its result may describe a completed episode with official success=False.

    A primary failure with successful cleanup is re-raised unchanged. Cleanup
    failures raise ``TransactionFailure`` with both errors accessible, and both
    restore and diff are attempted even when either raises. SIGKILL/power loss
    requires the caller's persisted recovery record and subsequent preflight.
    """
    dirty = tuple(preflight())
    if dirty:
        raise DirtyAssetsError(dirty)

    primary: BaseException | None = None
    primary_traceback = None
    restore_errors: list[BaseException] = []
    result: object = None
    try:
        if mutate is not None:
            _require_zero("mutation", mutate())
        if verify is not None:
            verify()
        result = evaluate()
    except BaseException as error:
        # Includes SystemExit/KeyboardInterrupt: a partially swapped tree still
        # requires restoration, and cancellation must remain observable.
        primary, primary_traceback = error, error.__traceback__
    finally:
        try:
            _require_zero("restore", restore())
        except BaseException as error:
            restore_errors.append(error)
        try:
            remaining = tuple(diff())
            if remaining:
                restore_errors.append(RuntimeError(f"asset restore still differs: {list(remaining)}"))
        except BaseException as error:
            restore_errors.append(error)

    if restore_errors:
        error = TransactionFailure(primary, restore_errors)
        raise error from (primary if primary is not None else restore_errors[0])
    if primary is not None:
        raise primary.with_traceback(primary_traceback)
    return cast(T, result)


class FrozenAssetMismatch(RuntimeError):
    """Actual files differ from the condition's frozen file-set and byte identities."""

    def __init__(self, *, missing: Sequence[str], added: Sequence[str], changed: Sequence[str]):
        self.missing, self.added, self.changed = tuple(missing), tuple(added), tuple(changed)
        super().__init__(f"frozen assets differ: missing={list(missing)}, added={list(added)}, changed={list(changed)}")


def _relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value:
        raise ValueError(f"expected a safe root-relative POSIX path: {value!r}")
    return path.as_posix()


def _identity(path: Path) -> dict[str, int | str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(block)
            digest.update(block)
    return {"size": size, "sha256": digest.hexdigest()}


def checked_backup_diff(
    assets: str | Path,
    backup: str | Path,
    names: Iterable[str],
    *,
    object_dir: Callable[[str | Path, str], Path],
    diff_objects: Callable[[str | Path, str | Path, Sequence[str]], Sequence[str]],
) -> list[str]:
    """Check real runtime backup files by bytes and retain the factory's extra-dir checks.

    This callback adapter refuses absent backup objects and scene-copy resolution.
    It hashes the runtime files the existing restore owns; auxiliary source mesh
    files have their separate frozen-condition identity contract.
    """
    assets, backup = Path(assets).resolve(strict=True), Path(backup).resolve(strict=True)
    if not assets.is_dir() or not backup.is_dir() or assets == backup:
        raise ValueError("assets and backup must be distinct existing directories")
    names = tuple(names)
    if not names:
        raise ValueError("at least one runtime object is required")
    differences: set[str] = set()
    for name in names:
        runtime = Path(object_dir(assets, name))
        relative = runtime.relative_to(assets)
        if not relative.parts or relative.parts[0] == "scenes":
            raise ValueError(f"object resolver selected a scene copy: {name}")
        original = backup / relative
        if not (original / f"{name}.xml").is_file():
            raise FileNotFoundError(f"backup runtime XML missing: {original / (name + '.xml')}")
        expected = {path.relative_to(original) for pattern in _RUNTIME_PATTERNS for path in original.glob(pattern)}
        current = {path.relative_to(runtime) for pattern in _RUNTIME_PATTERNS for path in runtime.glob(pattern)}
        for relative_file in expected | current:
            source, target = original / relative_file, runtime / relative_file
            if not source.is_file() or not target.is_file() or _identity(source) != _identity(target):
                differences.add(str(target))
    differences.update(diff_objects(assets, backup, names))
    return sorted(differences)


def freeze_tree(root: str | Path, scopes: Iterable[str]) -> dict:
    """Hash every regular file in explicit object directories or individual files.

    Scopes and keys use root-relative POSIX paths, allowing verification on a
    separately deployed root. Symlinks raise rather than silently fingerprinting
    files outside the experiment's asset ownership. Store the returned JSON
    before evaluating the frozen condition; regeneration changes the condition.
    """
    root = Path(root).resolve(strict=True)
    scope_names = sorted({_relative_path(scope) for scope in scopes})
    if not scope_names:
        raise ValueError("at least one frozen asset scope is required")
    files: dict[str, dict[str, int | str]] = {}
    for scope in scope_names:
        path = root / scope
        # Check every parent because rglob does not traverse linked directories.
        relative_parts = PurePosixPath(scope).parts
        for i in range(1, len(relative_parts) + 1):
            if root.joinpath(*relative_parts[:i]).is_symlink():
                raise ValueError(f"frozen asset scope contains a symlink: {scope}")
        if not path.exists():
            raise FileNotFoundError(path)
        members = [path] if path.is_file() else sorted(path.rglob("*"))
        for member in members:
            relative = member.relative_to(root).as_posix()
            if member.is_symlink():
                raise ValueError(f"frozen asset tree contains a symlink: {relative}")
            if member.is_file():
                files[relative] = _identity(member)
    if not files:
        raise ValueError("frozen asset scopes contain no regular files")
    return {"schema_version": 1, "scopes": scope_names, "files": dict(sorted(files.items()))}


def verify_frozen_tree(root: str | Path, manifest: Mapping) -> None:
    """Reject missing/added files and changed bytes, including equal-size changes."""
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported frozen asset manifest schema")
    expected = manifest["files"]
    if not isinstance(expected, Mapping) or not expected:
        raise ValueError("frozen asset manifest requires file identities")
    for name, identity in expected.items():
        _relative_path(name)
        if not isinstance(identity, Mapping) or set(identity) != {"size", "sha256"}:
            raise ValueError(f"invalid frozen file identity: {name}")
    actual = freeze_tree(root, manifest["scopes"])["files"]
    missing = sorted(set(expected) - set(actual))
    added = sorted(set(actual) - set(expected))
    changed = sorted(name for name in set(expected) & set(actual) if expected[name] != actual[name])
    if missing or added or changed:
        raise FrozenAssetMismatch(missing=missing, added=added, changed=changed)
