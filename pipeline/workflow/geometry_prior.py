"""Uniform-solid geometric priors with explicitly sourced density intervals.

Run with the existing Gen2Sim Python environment. Inputs are baked triangle
meshes with explicit units/frame. This module writes a separate prior record;
it never edits the mesh or applies scene physics automatically.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh

from workflow.asset_metadata import property_record, validate_overrides


FRAMES = ('asset local, +Z up', 'glTF scene, +Y up')
UNIT_SCALE = {'m': 1., 'cm': .01, 'mm': .001}


@dataclass(frozen=True)
class DensityInterval:
    minimum: float
    maximum: float
    source_kind: str
    evidence: tuple[str, ...]
    material: str | None = None

    def validate(self) -> None:
        if not np.isfinite([self.minimum, self.maximum]).all() or not 0 < self.minimum <= self.maximum:
            raise ValueError('Density interval requires finite 0 < minimum <= maximum in kg/m^3')
        if self.source_kind not in ('user_declared', 'manufacturer_declared', 'task_declared', 'class_prior'):
            raise ValueError('Density source must be an explicit declaration or class prior')
        if not self.evidence or any(not isinstance(s, str) or not s.strip() for s in self.evidence):
            raise ValueError('Density interval requires nonempty evidence references')
        if self.material is not None and (not isinstance(self.material, str) or not self.material.strip()):
            raise ValueError('Material label must be a nonempty declaration')


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _solid_integrals(vertices: np.ndarray, faces: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Signed tetrahedral integration, recentered to reduce cancellation."""
    reference = .5 * (vertices.min(axis=0) + vertices.max(axis=0))
    first = np.zeros(3, dtype=np.float64)
    second = np.zeros((3, 3), dtype=np.float64)
    volume = 0.
    for start in range(0, len(faces), 65536):
        triangles = vertices[faces[start:start+65536]] - reference
        a, b, c = (triangles[:, k] for k in range(3))
        signed = np.einsum('ij,ij->i', a, np.cross(b, c)) / 6.
        total = a + b + c
        volume += float(signed.sum(dtype=np.float64))
        first += np.einsum('i,ij->j', signed / 4., total)
        second += np.einsum('i,ij,ik->jk', signed / 20., total, total)
        for value in (a, b, c):
            second += np.einsum('i,ij,ik->jk', signed / 20., value, value)
    if not np.isfinite(volume) or volume <= 0:
        return volume, np.full(3, np.nan), np.full((3, 3), np.nan)
    center = first / volume
    central_second = second - volume * np.outer(center, center)
    unit_inertia = np.trace(central_second) * np.eye(3) - central_second
    unit_inertia = .5 * (unit_inertia + unit_inertia.T)
    return volume, reference + center, unit_inertia


def _estimated(value, unit, frame, evidence, assumptions, bounds=None):
    row = property_record(value, unit=unit, frame=frame, source_kind='geometry_derived',
                          status='estimated', evidence=evidence)
    row['assumptions'] = list(assumptions)
    row['uncertainty'] = {'state': 'conditional_on_geometry_and_homogeneity',
                          'geometry_error': 'not_quantified', 'self_intersections': 'not_evaluated'}
    if bounds is not None:
        row['uncertainty'].update({'state': 'declared_density_interval', 'minimum': bounds[0],
                                   'maximum': bounds[1], 'nominal_rule': 'arithmetic_midpoint',
                                   'interval_interpretation': 'parameter range, not a confidence interval'})
    return row


def _density_record(density):
    nominal = .5 * (density.minimum + density.maximum)
    row = property_record(nominal, unit='kg/m^3', source_kind=density.source_kind,
                          status='assumed' if density.source_kind == 'class_prior' else 'declared',
                          evidence=density.evidence)
    row['uncertainty'] = {'state': 'declared_interval', 'minimum': density.minimum, 'maximum': density.maximum,
                           'nominal_rule': 'arithmetic_midpoint',
                           'interval_interpretation': 'parameter range, not a confidence interval'}
    return row


def estimate_prior(mesh_path: str | Path, *, length_unit: str, frame: str,
                   density: DensityInterval | None = None) -> dict:
    path = Path(mesh_path).resolve()
    if length_unit not in UNIT_SCALE or frame not in FRAMES:
        raise ValueError('Declare a supported length unit and asset/glTF frame')
    if path.suffix.lower() not in ('.obj', '.ply', '.stl'):
        raise ValueError('Input must be a baked OBJ/PLY/STL triangle mesh')
    if density is not None:
        density.validate()
    source_sha = _sha(path)
    source = {'path': str(path), 'sha256': source_sha, 'bytes': path.stat().st_size,
              'length_unit': length_unit, 'scale_to_m': UNIT_SCALE[length_unit], 'frame': frame}
    evidence = [f'sha256:{source_sha}', 'method:uniform_solid_signed_tetrahedra_v1']
    properties = {'mass': property_record(unit='kg'), 'density': property_record(unit='kg/m^3'),
                  'center_of_mass': property_record(unit='m', frame=frame),
                  'inertia': property_record(unit='kg*m^2', frame=frame)}
    if density is not None:
        properties['density'] = _density_record(density)
        if density.material:
            properties['contact_material'] = property_record(density.material, source_kind=density.source_kind,
                status=properties['density']['status'], evidence=density.evidence)
    report = {'schema': 'gen2sim_geometric_physics_prior_v1', 'status': 'GEOMETRY_UNAVAILABLE',
              'source': source, 'physical_properties': properties, 'scene_physics_properties': {},
              'nominal_selection': 'arithmetic_midpoint_of_explicit_density_interval',
              'original_mesh_modified': False}
    loaded = trimesh.load(path, process=False, force='mesh')
    vertices = np.asarray(loaded.vertices, dtype=np.float64) * UNIT_SCALE[length_unit]
    faces = np.asarray(loaded.faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        report['reason'] = 'finite_triangle_mesh_required'
        return report
    if not np.isfinite(vertices).all():
        report['reason'] = 'nonfinite_mesh_coordinates'
        return report
    unique, inverse = np.unique(vertices, axis=0, return_inverse=True)
    indexed = inverse[faces]
    diagnostic = trimesh.Trimesh(vertices=unique, faces=indexed, process=False)
    report['geometry'] = {'source_vertices': len(vertices), 'triangles': len(faces),
                          'position_vertices': len(unique), 'bounds_m': diagnostic.bounds.tolist(),
                          'topology_view': 'exact_position_index_deduplication',
                          'edge_closed': bool(diagnostic.is_watertight),
                          'winding_consistent': bool(diagnostic.is_winding_consistent)}
    if not diagnostic.is_watertight or not diagnostic.is_winding_consistent:
        report['reason'] = 'closed_consistently_oriented_boundary_required'
        validate_overrides({'physical_properties': properties})
        return report
    volume, center, inertia_unit = _solid_integrals(unique, indexed)
    report['geometry']['signed_volume_m3'] = float(volume)
    if volume <= 0 or not np.isfinite(inertia_unit).all():
        report['reason'] = 'positive_oriented_volume_required'
        return report
    principal = np.linalg.eigvalsh(inertia_unit)
    if principal[0] <= 0 or principal[2] > principal[0] + principal[1] + np.finfo(float).eps * principal[2] * 128:
        report['reason'] = 'physical_central_second_moment_required'
        return report
    assumptions = ['Given boundary interpreted as a uniform solid in the declared metric frame',
                   'Mass distribution is spatially uniform; cavities exist only where represented by the boundary']
    report['geometry'].update(volume_m3=float(volume), uniform_center_m=center.tolist(),
                              inertia_per_density_m5=inertia_unit.tolist())
    properties['center_of_mass'] = _estimated(center.tolist(), 'm', frame, evidence, assumptions)
    report['status'] = 'GEOMETRY_ONLY'
    if density is not None:
        low, high = density.minimum, density.maximum
        nominal = .5 * (low + high)
        all_evidence = evidence + list(density.evidence)
        properties['mass'] = _estimated(volume * nominal, 'kg', None, all_evidence, assumptions,
                                         [volume * low, volume * high])
        properties['inertia'] = _estimated((inertia_unit * nominal).tolist(), 'kg*m^2', frame,
                                            all_evidence, assumptions,
                                            [np.minimum(inertia_unit * low, inertia_unit * high).tolist(),
                                             np.maximum(inertia_unit * low, inertia_unit * high).tolist()])
        properties['center_of_mass']['evidence'] = all_evidence
        report['scene_physics_properties'] = {k: properties[k] for k in ('mass', 'center_of_mass', 'inertia')}
        report['status'] = 'PRIOR_AVAILABLE'
    validate_overrides({'physical_properties': properties})
    if _sha(path) != source_sha:
        raise RuntimeError('Input mesh changed during geometric-prior calculation')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mesh', type=Path)
    parser.add_argument('--units', choices=UNIT_SCALE, required=True)
    parser.add_argument('--frame', choices=FRAMES, required=True)
    parser.add_argument('--density-min', type=float)
    parser.add_argument('--density-max', type=float)
    parser.add_argument('--density-source', choices=['user_declared','manufacturer_declared','task_declared','class_prior'])
    parser.add_argument('--density-evidence', action='append', default=[])
    parser.add_argument('--material')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    present = [args.density_min is not None, args.density_max is not None, args.density_source is not None, bool(args.density_evidence)]
    if any(present) and not all(present):
        parser.error('Density requires minimum, maximum, source and evidence together')
    if args.material is not None and not all(present):
        parser.error('Material declaration accompanies an explicit density prior')
    density = DensityInterval(args.density_min, args.density_max, args.density_source,
                               tuple(args.density_evidence), args.material) if all(present) else None
    value = estimate_prior(args.mesh, length_unit=args.units, frame=args.frame, density=density)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': value['status'], 'output': str(args.output), 'reason': value.get('reason')}, ensure_ascii=False))
    return 2 if value['status'] == 'GEOMETRY_UNAVAILABLE' else 0


if __name__ == '__main__':
    raise SystemExit(main())
