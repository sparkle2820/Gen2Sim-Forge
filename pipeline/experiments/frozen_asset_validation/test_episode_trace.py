"""Behavior checks against the installed predicate source and wrapper contracts."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from episode_trace import (
    EpisodeTrace, TraceContractError, official_box_diagnostic, task_goal_geometry,
)


def installed_predicate():
    path = Path(os.environ['LIBERO_SITE_OBJECT_SOURCE']) if os.environ.get('LIBERO_SITE_OBJECT_SOURCE') else Path(__file__).resolve().parent / "protocol/installed-site_object.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SiteObject")
    fn = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "in_box")
    namespace = {"np": np}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["in_box"]


OFFICIAL_IN_BOX = installed_predicate()


class Site:
    in_box = OFFICIAL_IN_BOX

    def __init__(self):
        self.name = "basket_1_contain_region"
        self.parent_name = "basket_1"
        self.size = np.array([0.2, 0.15, 0.1])


class Model:
    bodies = {"alphabet_soup_1_main": 0, "tomato_sauce_1_main": 1, "basket_1_main": 2}
    sites = {"basket_1_contain_region": 0}

    def body_name2id(self, name):
        return self.bodies[name]

    def site_name2id(self, name):
        return self.sites[name]


class Env:
    def __init__(self):
        self.physical_steps = 0
        self.site = Site()
        self.sim = SimpleNamespace(
            model=Model(), data=SimpleNamespace(
                time=0.0,
                body_xpos=np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.0]]),
                body_xmat=np.tile(np.eye(3).reshape(1, 9), (3, 1)),
                site_xpos=np.zeros((1, 3)), site_xmat=np.eye(3).reshape(1, 9),
            ))

    def step(self, action):
        self.physical_steps += 1
        self.sim.data.time += 0.05
        self.site.in_box(self.sim.data.site_xpos[0], np.eye(3), self.sim.data.body_xpos[0])
        self.site.in_box(self.sim.data.site_xpos[0], np.eye(3), self.sim.data.body_xpos[1])
        return {"obs": True}, 0.0, self.physical_steps % 2 == 0, {}

    def _check_success(self):
        raise AssertionError("collector must not add success queries")


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.env = Env()
        self.rows = []
        self.names = {
            "alphabet_soup_1": "alphabet_soup_1_main",
            "tomato_sauce_1": "tomato_sauce_1_main",
            "basket_1": "basket_1_main",
        }

    def context(self, **kwargs):
        args = dict(
            key={"arm": "O", "task_id": 0, "init_state_index": 10, "episode_id": "O/0/10"},
            body_names=self.names, site_names={"basket_1_contain_region": "basket_1_contain_region"},
            predicate_owner=Site, sink=self.rows.append, warmup_steps=1,
        )
        args.update(kwargs)
        return EpisodeTrace(self.env, **args)

    def test_official_predicate_random_and_strict_boundaries(self):
        rng = np.random.default_rng(72)
        site = Site()
        checked = 0
        for _ in range(200):
            rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            position, other = rng.normal(size=(2, 3))
            site.size = rng.uniform(0.01, 0.6, size=3)
            original = OFFICIAL_IN_BOX(site, position, rotation, other)
            got = official_box_diagnostic(position, rotation, site.size, other)
            self.assertEqual(got["recomputed_result"], bool(original))
            checked += 1
        site.size = np.array([0.2, 0.15, 0.1])
        for point in ([0.2, 0, 0], [-0.2, 0, 0], [0, 0, -0.11], [0, 0, 0.1]):
            self.assertFalse(official_box_diagnostic(np.zeros(3), np.eye(3), site.size, point)["recomputed_result"])
        self.assertEqual(checked, 200)

    def test_half_extent_preserved(self):
        got = official_box_diagnostic([0, 0, 0], np.eye(3), [0.2, 0.1, 0.1], [0.15, 0, 0])
        self.assertTrue(got["recomputed_result"])
        self.assertEqual(got["upper"], [0.2, 0.1, 0.1])

    def test_installed_rotation_formula_is_preserved(self):
        angle = np.pi / 4
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        size = np.array([0.2, 0.2, 0.1])
        point = np.array([0.01, 0, 0])
        site = Site()
        site.size = size
        self.assertFalse(OFFICIAL_IN_BOX(site, np.zeros(3), rotation, point))
        got = official_box_diagnostic(np.zeros(3), rotation, size, point)
        self.assertFalse(got["recomputed_result"])
        self.assertLess(got["half_extent_world"][0], 1e-15)

    def test_native_named_model_and_native_data_arrays(self):
        self.env.sim.model = SimpleNamespace(
            body=lambda name: SimpleNamespace(id=Model.bodies[name]),
            site=lambda name: SimpleNamespace(id=Model.sites[name]),
        )
        old_data = self.env.sim.data
        self.env.sim.data = SimpleNamespace(
            xpos=old_data.body_xpos, xmat=old_data.body_xmat,
            site_xpos=old_data.site_xpos, site_xmat=old_data.site_xmat, time=0.05,
        )
        self.env.step = lambda action: ({}, 0.0, False, {})
        with self.context():
            self.env.step([])
        self.assertEqual(self.rows[0]["objects"]["tomato_sauce_1"]["body_id"], 1)

    def test_records_two_objects_and_physical_steps_without_extra_predicate_calls(self):
        with self.context() as trace:
            first = self.env.step([1])
            second = self.env.step([2])
        trace.raise_if_failed()
        steps = [row for row in self.rows if row["kind"] == "step"]
        predicates = [row for row in self.rows if row["kind"] == "in_box"]
        self.assertEqual((len(steps), len(predicates), self.env.physical_steps), (2, 4, 2))
        self.assertEqual([row["step_index"] for row in steps], [0, 1])
        self.assertEqual([row["phase"] for row in steps], ["warmup", "policy"])
        self.assertEqual([row["done"] for row in steps], [False, True])
        self.assertEqual([row["action"] for row in steps], [[1.0], [2.0]])
        self.assertEqual([first[2], second[2]], [False, True])
        self.assertEqual(set(steps[0]["objects"]), set(self.names))
        self.assertEqual(predicates[0]["other_object_labels"], ["alphabet_soup_1", "basket_1"])
        self.assertEqual(predicates[1]["other_object_labels"], ["tomato_sauce_1"])
        self.assertEqual(steps[1]["time_s"], 0.1)
        json.dumps(self.rows)

    def test_action_snapshot_precedes_physics_mutation(self):
        def mutating_step(*, action):
            action[0] = 99.0
            return {}, 0.0, False, {}
        self.env.step = mutating_step
        action = np.array([0.1, -0.2])
        with self.context():
            self.env.step(action=action)
        self.assertEqual(self.rows[0]["action"], [0.1, -0.2])
        self.assertEqual(action[0], 99.0)

    def test_same_env_repeated_episode_does_not_accumulate_wrappers(self):
        original_step = self.env.step
        for _ in range(3):
            with self.context():
                self.env.step([])
                self.env.step([])
            self.assertEqual(self.env.step, original_step)
            self.assertNotIn("step", vars(self.env))
            self.assertIs(Site.in_box, OFFICIAL_IN_BOX)
        self.assertEqual(self.env.physical_steps, 6)
        self.assertEqual(sum(row["kind"] == "step" for row in self.rows), 6)

    def test_cleanup_when_episode_raises(self):
        with self.assertRaisesRegex(RuntimeError, "evaluation failed"):
            with self.context():
                self.env.step([])
                raise RuntimeError("evaluation failed")
        self.assertNotIn("step", vars(self.env))
        self.assertIs(Site.in_box, OFFICIAL_IN_BOX)
        self.env.step([])
        self.assertEqual(sum(row["kind"] == "step" for row in self.rows), 1)

    def test_missing_exact_name_is_promoted_after_upstream_catches(self):
        with self.context(body_names={"missing": "alphabet_soup"}) as trace:
            try:
                self.env.step([])
            except Exception:
                pass
        with self.assertRaisesRegex(TraceContractError, "episode trace failed"):
            trace.raise_if_failed()
        self.assertIsInstance(trace.error, TraceContractError)
        self.assertIn("exact body name missing", str(trace.error))
        self.assertNotIn("step", vars(self.env))
        self.assertIs(Site.in_box, OFFICIAL_IN_BOX)

    def test_step_exception_latched_and_cleanup(self):
        def broken_step(action):
            raise ValueError("physics failed")
        self.env.step = broken_step
        with self.context() as trace:
            with self.assertRaisesRegex(ValueError, "physics failed"):
                self.env.step([])
        self.assertIs(self.env.step, broken_step)
        with self.assertRaises(TraceContractError):
            trace.raise_if_failed()

    def test_nested_context_rejected(self):
        with self.context():
            with self.assertRaisesRegex(TraceContractError, "already active"):
                with self.context():
                    pass
            self.env.step([])
        self.assertEqual(sum(row["kind"] == "step" for row in self.rows), 1)

    def test_missing_site_and_sink_failure_are_explicit(self):
        with self.context(site_names={"missing": "basket"}) as trace:
            with self.assertRaisesRegex(TraceContractError, "exact site name missing"):
                self.env.step([])
        with self.assertRaises(TraceContractError):
            trace.raise_if_failed()
        def bad_sink(record):
            raise OSError("disk unavailable")
        with self.context(sink=bad_sink) as trace:
            with self.assertRaisesRegex(TraceContractError, "trace sink failed"):
                self.env.step([])
        with self.assertRaises(TraceContractError):
            trace.raise_if_failed()

    def test_task_goal_geometry_both_cans_and_region_parent(self):
        core = SimpleNamespace(
            parsed_problem={"goal_state": ["And", ["In", "alphabet_soup_1", "basket_1_contain_region"], ["In", "tomato_sauce_1", "basket_1_contain_region"]]},
            obj_body_id={name: i for i, name in enumerate(self.names)},
            object_sites_dict={self.env.site.name: self.env.site},
            get_object=lambda name: SimpleNamespace(root_body=self.names[name]),
        )
        bodies, sites = task_goal_geometry(SimpleNamespace(env=core))
        self.assertEqual(bodies, self.names)
        self.assertEqual(sites, {self.env.site.name: self.env.site.name})
        core.parsed_problem["goal_state"] = [["Close", "basket_1"]]
        bodies, sites = task_goal_geometry(core)
        self.assertEqual(bodies, {"basket_1": "basket_1_main"})
        self.assertEqual(sites, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
