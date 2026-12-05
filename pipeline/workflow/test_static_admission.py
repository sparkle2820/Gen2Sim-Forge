"""Static admission node: parameter contract, verdict thresholds and failure attribution.
The simulation itself is checked against the R105/LXC records by lateral-gaps-20261124/fixes/equivalence.py."""
import pytest

from workflow.engine import WorkflowError
from workflow.nodes import registry
from workflow import static_admission as SA


def row(state, passed, moved=(), noop=None):
    maxima = {'milk_1': 0.0, 'butter_1': 0.0}
    maxima.update({k: 0.05 for k in moved})
    return {'state': state, 'passed': passed, 'max_displacement_after_wait_m': maxima,
            'first_noop_success_control': noop}


def test_registered_as_observation_node():
    node = registry()['check_static_admission']
    assert node.input_types == {'bundle': 'SceneBundle'} and node.output_type == 'StaticAdmission'
    assert node.cacheable is False


@pytest.mark.parametrize('params', [
    {'runtime': 'r.json'},
    {'runtime': 'r.json', 'states': [0, 3, 7], 'native_control': False, 'mode': 'observe'},
])
def test_parameters_accepted(params):
    SA._parameters(params)


@pytest.mark.parametrize('params', [
    {},                                                     # runtime profile missing
    {'runtime': 'r.json', 'mode': 'enforce'},               # blocking mode not available yet
    {'runtime': 'r.json', 'states': []},
    {'runtime': 'r.json', 'states': [1, 1]},
    {'runtime': 'r.json', 'states': [-1]},
    {'runtime': 'r.json', 'native_control': 'yes'},
    {'runtime': 'r.json', 'extra': 1},
])
def test_parameters_refused(params):
    with pytest.raises(WorkflowError):
        SA._parameters(params)


def test_classify_matches_scan_thresholds():
    assert SA.classify(45, 50) == 'admitted'
    assert SA.classify(44, 50) == 'partial'
    assert SA.classify(25, 50) == 'partial'
    assert SA.classify(24, 50) == 'scene_defect'
    assert SA.classify(0, 50) == 'scene_defect'
    with pytest.raises(ValueError):
        SA.classify(0, 0)


def test_attribution_separates_slot_other_and_noop():
    scene = [row(0, True), row(1, False, moved=['milk_1']), row(2, False, moved=['butter_1']),
             row(3, False, noop=12), row(4, False, moved=['milk_1', 'butter_1'])]
    native = [row(0, True), row(1, True), row(2, False, moved=['butter_1']), row(3, True), row(4, True)]
    counts = SA.attribute(scene, native, ['milk_1'])
    assert counts == {'generated_slot': 2, 'other_object_only': 1, 'noop_success_only': 1, 'native_also_failed': 1}
    assert SA.attribute(scene, None, ['milk_1'])['native_also_failed'] == 0
