"""Real LIBERO regression for the task-source exporter.

LIBERO places fixture root bodies (stove, cabinet, microwave, ...) at reset by writing the live
model, not the MJCF.  An exported scene must reload, through the evaluator's deterministic
XML reset, with the same fixture placement as a seeded native reset.
"""
import xml.etree.ElementTree as ET

import numpy as np
import pytest

pytest.importorskip('libero.libero')
pytest.importorskip('experiments.robot.libero.libero_utils')

from workflow import libero_source

STOVE = 'flat_stove_1_main'


def test_task8_export_reloads_reset_placed_stove(tmp_path, monkeypatch):
    from libero.libero import benchmark
    from experiments.robot.libero.libero_utils import get_libero_env

    # Task 8 has two moka-pot goal referents; pin one so the unique-referent rule accepts the export.
    original = libero_source.goal_asset_slot
    monkeypatch.setattr(libero_source, 'goal_asset_slot', lambda names, text, _: original(names, text, 'moka_pot_1'))
    root = tmp_path / 'source'
    doc = libero_source.export(root, {'suite': 'libero_10', 'index': 8, 'initial_state_index': 0, 'env_seed': 0},
                               'moka_pot')
    baked = doc['runtime_fixture_poses']['bodies']
    assert [row['body'] for row in baked] == [STOVE]
    assert baked[0]['mjcf_pos'] == [0.0, 0.0, 0.0] and baked[0]['live_pos'][2] > 0.8
    assert max(doc['compiled_model_array_differences'].values()) <= 1e-10

    # Evaluator order: seeded reset, then the exported MJCF under a deterministic reset.
    task = benchmark.get_benchmark_dict()['libero_10']().get_task(8)
    env, _ = get_libero_env(task, 'openvla', resolution=64)
    try:
        env.seed(0)
        env.reset()
        model = env.env.sim.model
        native_pos = model.body_pos[model.body_name2id(STOVE)].copy()
        native_quat = model.body_quat[model.body_name2id(STOVE)].copy()
        tree = ET.parse(root / 'scene.xml')
        for node in tree.getroot().iter():
            if 'file' in node.attrib:
                node.set('file', str((root / node.get('file')).resolve(strict=True)))
        env.reset_from_xml_string(ET.tostring(tree.getroot(), encoding='unicode'))
        model = env.env.sim.model
        reloaded_pos = model.body_pos[model.body_name2id(STOVE)].copy()
        reloaded_quat = model.body_quat[model.body_name2id(STOVE)].copy()
    finally:
        env.close()
    assert np.array_equal(native_pos, np.asarray(baked[0]['live_pos']))
    assert np.array_equal(reloaded_pos, native_pos) and np.array_equal(reloaded_quat, native_quat)


def test_bake_leaves_scenes_without_reset_placed_fixtures_unchanged():
    import mujoco

    class Fixture:
        root_body = 'shelf'

    xml = '<mujoco><worldbody><body name="shelf" pos="0.1 0 0.9"><geom type="box" size="0.1 0.1 0.1"/></body></worldbody></mujoco>'
    tree = ET.ElementTree(ET.fromstring(xml))
    before = ET.tostring(tree.getroot())
    model = mujoco.MjModel.from_xml_string(xml)
    assert libero_source.bake_fixture_poses(tree, xml, model, {'shelf_1': Fixture()}) == []
    assert ET.tostring(tree.getroot()) == before
