"""Reject incomplete joint-treatment receipts before their files acquire frozen identity.

The factory explicitly reports a skipped texture and collision no-op as ordinary
records. These cases preserve valid loads and masses, so those two checks alone
cannot establish that the declared joint treatment completed. The tests exercise
the capsule's actual receipt gate with data at that owned boundary.
"""
from __future__ import annotations

from copy import deepcopy
import unittest

from frozen_asset_eval import validate_build_rows


def complete():
    return {'bowl': {'ok': True, 'loads': True, 'visual': {'texture_swapped': True},
                     'collision': [{'xml': '/isolated/bowl/bowl.xml', 'hulls': 2,
                                    'removed': 1, 'note': ''}],
                     'mass': {'bowl.xml': {'target': 0.1, 'got': 0.1}}}}


class BuildReceiptTests(unittest.TestCase):
    def test_complete_joint_treatment_is_accepted(self):
        validate_build_rows(complete(), ['bowl'])

    def test_skipped_texture_rejected_with_valid_load_and_mass(self):
        rows = complete()
        rows['bowl']['visual']['texture_swapped'] = False
        with self.assertRaisesRegex(RuntimeError, 'texture contract'):
            validate_build_rows(rows, ['bowl'])

    def test_collision_noops_are_rejected_with_valid_load_and_mass(self):
        for changes in [{'hulls': None, 'removed': 0, 'note': 'no visual mesh'},
                        {'hulls': 0}, {'removed': 0}, {'note': 'no group=0 collision geom'}]:
            with self.subTest(changes=changes):
                rows = complete()
                rows['bowl']['collision'][0].update(changes)
                with self.assertRaisesRegex(RuntimeError, 'collision contract'):
                    validate_build_rows(rows, ['bowl'])

    def test_missing_extra_and_duplicate_collision_xmls_rejected(self):
        for names in [[], ['other.xml'], ['bowl.xml', 'bowl.xml']]:
            with self.subTest(names=names):
                rows = complete()
                record = rows['bowl']['collision'][0]
                rows['bowl']['collision'] = [{**deepcopy(record), 'xml': n} for n in names]
                with self.assertRaisesRegex(RuntimeError, 'collision XML coverage'):
                    validate_build_rows(rows, ['bowl'])

    def test_mass_and_object_identity_gates_remain_effective(self):
        for mass in [{'error': 'compiler failure'}, {'target': 0.1, 'got': float('nan')},
                     {'target': 0.1, 'got': 0.11}, {'target': 0, 'got': 0}]:
            with self.subTest(mass=mass):
                rows = complete()
                rows['bowl']['mass']['bowl.xml'] = mass
                with self.assertRaisesRegex(RuntimeError, 'mass contract'):
                    validate_build_rows(rows, ['bowl'])
        with self.assertRaisesRegex(RuntimeError, 'omitted'):
            validate_build_rows(complete(), ['other'])


if __name__ == '__main__':
    unittest.main()
