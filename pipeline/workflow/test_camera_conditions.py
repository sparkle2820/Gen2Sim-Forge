import numpy as np
import pytest

from workflow.camera_conditions import apply


def test_camera_change_preserves_physics_state():
    import mujoco
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><camera name="agentview" pos="0 -1 1"/><body><joint type="free"/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    qpos, qvel, qacc, masses, clock = data.qpos.copy(), data.qvel.copy(), data.qacc.copy(), model.body_mass.copy(), float(data.time)
    result = apply(model, data, {'camera': 'agentview', 'translation_local_m': [.04, 0, 0], 'rotation_local_y_deg': 10})
    np.testing.assert_allclose(result['after']['pos'], [.04, -1, 1])
    assert not np.array_equal(result['before']['quat_wxyz'], result['after']['quat_wxyz'])
    np.testing.assert_array_equal(data.qpos, qpos)
    np.testing.assert_array_equal(data.qvel, qvel)
    np.testing.assert_array_equal(data.qacc, qacc)
    np.testing.assert_array_equal(model.body_mass, masses)
    assert float(data.time) == clock
    with pytest.raises(ValueError, match='absent'):
        apply(model, data, {'camera': 'missing', 'translation_local_m': [0, 0, 0], 'rotation_local_y_deg': 0})
