#!/usr/bin/env python3
"""Install fail-closed global-training seams into an RLinf checkout.

RLinf is vendored outside this repository on the run host. This installer keeps
the portable source of the two small integration patches here, checks exact AST
methods and anchors, and is idempotent. It refuses upstream drift instead of
writing a best-effort patch into the wrong method.
"""
from __future__ import annotations

import argparse
import ast
import io
import os
import shutil
import sys


TASK_SLOT_MARKER = "global-task-slot-v1"
OPTIMIZER_MARKER = "global-optimizer-roles-v1"
OBSERVATION_METADATA_MARKER = "global-observation-metadata-v1"


def _method_span(source: str, cls_name: str, method_name: str) -> tuple[int, int]:
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            for child in node.body:
                if (
                    isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and child.name == method_name
                ):
                    return offsets[child.lineno - 1], offsets[child.end_lineno]
    raise ValueError(f"missing {cls_name}.{method_name}")


def _method(source: str, cls_name: str, method_name: str) -> str:
    start, end = _method_span(source, cls_name, method_name)
    return source[start:end]


def install_task_slots(
    source: str, cls_name: str, method_name: str, batch_expr: str
) -> str:
    if not batch_expr or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_." for c in batch_expr):
        raise ValueError(f"unsafe batch expression {batch_expr!r}")
    method = _method(source, cls_name, method_name)
    if TASK_SLOT_MARKER in method:
        if '"task_slots"' not in method or "training_task_slot" not in method:
            raise ValueError(f"{TASK_SLOT_MARKER} marker is incomplete")
        return source

    anchor = (
        f'            "loss_mask_sum": {batch_expr}.get("loss_mask_sum", None),\n'
    )
    if method.count(anchor) != 1:
        raise ValueError(
            f"loss-mask anchor occurs {method.count(anchor)} times in "
            f"{cls_name}.{method_name}, expected 1"
        )
    block = anchor + (
        f"            # {TASK_SLOT_MARKER}: task identity is GAE metadata.\n"
        "            \"task_slots\": (\n"
        f"                {batch_expr}.get(\"forward_inputs\", {{}}).get(\n"
        "                    \"training_task_slot\", None)\n"
        f"                if isinstance({batch_expr}.get(\"forward_inputs\", None), dict)\n"
        "                else None\n"
        "            ),\n"
    )
    method = method.replace(anchor, block, 1)
    start, end = _method_span(source, cls_name, method_name)
    updated = source[:start] + method + source[end:]
    compile(updated, f"<{cls_name}.{method_name}>", "exec")
    return updated


def install_observation_metadata(source: str) -> str:
    """Preserve benchmark-neutral sampler metadata across EnvOutput transport.

    RLinf intentionally enumerates the observation keys sent through Ray.
    Global task slots are not policy features, but they must travel beside each
    row until GAE.  Adding the key here keeps it out of image/state encoders
    while preventing the transport schema from silently discarding it.
    """
    method = _method(source, "EnvOutput", "prepare_observations")
    if OBSERVATION_METADATA_MARKER in method:
        if method.count('"training_task_slot"') != 2:
            raise ValueError(
                f"{OBSERVATION_METADATA_MARKER} marker is incomplete"
            )
        return source

    anchor = '            "states": states,\n'
    if method.count(anchor) != 1:
        raise ValueError(
            f"states return anchor occurs {method.count(anchor)} times in "
            "EnvOutput.prepare_observations, expected 1"
        )
    replacement = anchor + (
        f"            # {OBSERVATION_METADATA_MARKER}: sampler metadata only.\n"
        "            \"training_task_slot\": obs.get(\n"
        "                \"training_task_slot\", None\n"
        "            ),\n"
    )
    method = method.replace(anchor, replacement, 1)
    start, end = _method_span(source, "EnvOutput", "prepare_observations")
    updated = source[:start] + method + source[end:]
    compile(updated, "<EnvOutput.prepare_observations>", "exec")
    return updated


def _check_optimizer_source(source: str) -> None:
    setup = _method(source, "FSDPModelManager", "setup_model_and_optimizer")
    helper = _method(source, "FSDPModelManager", "_global_optimizer_role")
    build = _method(source, "FSDPModelManager", "build_optimizer")
    required = (
        OPTIMIZER_MARKER,
        "optimizer_parameter_roles",
        "ParameterRoleManifest",
    )
    if any(item not in setup for item in required):
        raise ValueError("optimizer setup lacks the explicit role manifest")
    if "resolve_wrapped_parameter_role" not in helper:
        raise ValueError("optimizer role helper is incomplete")
    if build.count('self._global_optimizer_role(name) == "critic"') != 2:
        raise ValueError("optimizer build does not use explicit roles twice")


def install_optimizer_roles(source: str) -> str:
    if OPTIMIZER_MARKER in source:
        _check_optimizer_source(source)
        return source

    setup_start, setup_end = _method_span(
        source, "FSDPModelManager", "setup_model_and_optimizer"
    )
    setup = source[setup_start:setup_end]
    setup_anchor = (
        "        self.param_names_need_sync = collect_param_names_need_sync(module)\n"
    )
    if setup.count(setup_anchor) != 1:
        raise ValueError(
            f"optimizer setup anchor occurs {setup.count(setup_anchor)} times, expected 1"
        )
    setup_block = setup_anchor + (
        f"\n        # {OPTIMIZER_MARKER}: roles come from module ownership, not names.\n"
        "        self._optimizer_parameter_roles = None\n"
        "        role_manifest_fn = getattr(module, \"optimizer_parameter_roles\", None)\n"
        "        if callable(role_manifest_fn):\n"
        "            roles = role_manifest_fn()\n"
        "            from rlinf_global_training import ParameterRoleManifest\n"
        "            manifest = ParameterRoleManifest(\n"
        "                actor=tuple(roles.get(\"actor\", ())),\n"
        "                critic=tuple(roles.get(\"critic\", ())),\n"
        "            )\n"
        "            trainable_names = tuple(\n"
        "                name for name, param in module.named_parameters()\n"
        "                if param.requires_grad\n"
        "            )\n"
        "            manifest.validate(trainable_names)\n"
        "            self._optimizer_parameter_roles = {\n"
        "                \"actor\": manifest.actor, \"critic\": manifest.critic\n"
        "            }\n"
        "            self._logger.info(\n"
        "                \"[FSDP] explicit optimizer roles: actor=%d critic=%d\",\n"
        "                len(manifest.actor), len(manifest.critic),\n"
        "            )\n"
    )
    setup = setup.replace(setup_anchor, setup_block, 1)
    source = source[:setup_start] + setup + source[setup_end:]

    build_start, _ = _method_span(source, "FSDPModelManager", "build_optimizer")
    helper = (
        "    def _global_optimizer_role(self, name: str) -> str:\n"
        "        roles = getattr(self, \"_optimizer_parameter_roles\", None)\n"
        "        if roles is None:\n"
        "            return (\"critic\" if \"value_head\" in name or \"model.value_head\" in name\n"
        "                    else \"actor\")\n"
        "        from rlinf_global_training import resolve_wrapped_parameter_role\n"
        "        return resolve_wrapped_parameter_role(name, roles)\n\n"
    )
    source = source[:build_start] + helper + source[build_start:]

    build_start, build_end = _method_span(source, "FSDPModelManager", "build_optimizer")
    build = source[build_start:build_end]
    heuristic = 'if "value_head" in name or "model.value_head" in name:'
    if build.count(heuristic) != 2:
        raise ValueError(
            f"parameter-name heuristic occurs {build.count(heuristic)} times, expected 2"
        )
    build = build.replace(
        heuristic, 'if self._global_optimizer_role(name) == "critic":'
    )
    source = source[:build_start] + build + source[build_end:]
    compile(source, "<fsdp_model_manager>", "exec")
    _check_optimizer_source(source)
    return source


def _write_installed(target: str, updated: str, backup_suffix: str) -> None:
    original = io.open(target, encoding="utf-8").read()
    if updated == original:
        return
    backup = target + backup_suffix
    if not os.path.exists(backup):
        shutil.copy2(target, backup)
    with io.open(target, "w", encoding="utf-8") as handle:
        handle.write(updated)


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    optimizer = sub.add_parser("optimizer")
    optimizer.add_argument("target")
    observation = sub.add_parser("observation-metadata")
    observation.add_argument("target")
    slots = sub.add_parser("task-slots")
    slots.add_argument("target")
    slots.add_argument("class_name")
    slots.add_argument("method_name")
    slots.add_argument("batch_expr")
    args = parser.parse_args()

    source = io.open(args.target, encoding="utf-8").read()
    if args.mode == "optimizer":
        updated = install_optimizer_roles(source)
        _write_installed(args.target, updated, ".bak_global_optimizer_roles")
    elif args.mode == "observation-metadata":
        updated = install_observation_metadata(source)
        _write_installed(args.target, updated, ".bak_global_observation_metadata")
    else:
        updated = install_task_slots(
            source, args.class_name, args.method_name, args.batch_expr
        )
        _write_installed(args.target, updated, ".bak_global_task_slots")
    print(f"PASS: installed {args.mode} contract in {args.target}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (SyntaxError, ValueError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        sys.exit(1)
