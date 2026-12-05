"""Pure contracts for suite-matched generated-scene policy diagnostics."""
from __future__ import annotations

import ast


def original_goal_diagnostics(domain, expected_success: bool) -> list[dict]:
    """Read each original conjunction goal through the domain's own predicate evaluator."""
    goals=domain.parsed_problem['goal_state']
    rows=[{'predicate':list(goal),'value':bool(domain._eval_predicate(goal))} for goal in goals]
    if not rows or all(row['value']for row in rows)!=expected_success:
        raise ValueError('Original per-goal diagnostics differ from original global success')
    return rows


def validate_policy_actions(actions) -> None:
    """Official np.sign gripper processing admits -1, 0 and +1."""
    import numpy as np
    if actions.shape != (1,8,7) or not np.isfinite(actions).all():
        raise ValueError('Policy action must be finite 1x8x7')
    if not np.isin(actions[0,:,6],[-1.,0.,1.]).all():
        raise ValueError('Policy gripper differs from official signed-command processing')


def suite_horizons(source: str) -> dict[str, int]:
    """Read the installed official runner's declared limits without importing it."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'TASK_MAX_STEPS' for t in node.targets):
            if not isinstance(node.value, ast.Dict):
                raise ValueError('TASK_MAX_STEPS is not a literal dictionary')
            result = {}
            for key, value in zip(node.value.keys, node.value.values):
                if isinstance(key, ast.Attribute) and isinstance(key.value, ast.Name) and key.value.id == 'TaskSuite':
                    name = key.attr.lower()
                elif isinstance(key, ast.Constant) and isinstance(key.value, str):
                    name = key.value
                else:
                    raise ValueError('Unsupported suite key in installed runner')
                limit = ast.literal_eval(value)
                if not isinstance(limit, int) or limit <= 0:
                    raise ValueError('Invalid control limit')
                result[name] = limit
            return result
    raise ValueError('TASK_MAX_STEPS is absent from installed runner')


def normalization_key(suite: str, keys: list[str]) -> str:
    """Match the official runner's suite-first/no-noops fallback exactly."""
    for key in [suite, suite + '_no_noops']:
        if key in keys:
            return key
    raise ValueError(f'Checkpoint does not support task suite {suite}: {keys}')


def validate_scene_task(bundle: dict, suite: str, index: int) -> None:
    if bundle.get('task', {}).get('suite') != suite or bundle.get('task', {}).get('index') != index:
        raise ValueError('Scene task and requested policy task differ')
    if 'physics_diagnostic' not in bundle.get('allowed_uses', []):
        raise ValueError('Scene lacks bounded physics-diagnostic use')


def ending_reason(done: bool, predicate: bool, controls: int, limit: int) -> str:
    if done != predicate:
        raise ValueError('Environment done and original success predicate disagree')
    if done:
        return 'first_original_done'
    if controls != limit:
        raise ValueError('A failed full episode must reach the declared suite horizon')
    return 'policy_horizon'
