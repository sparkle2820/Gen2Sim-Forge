from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import trimesh

from workflow.geometry_prior import DensityInterval, estimate_prior


FRAME = 'asset local, +Z up'
DENSITY = DensityInterval(400., 1200., 'task_declared', ('Synthetic uniform-solid density scenario',))


def export(tmp_path, mesh, name='shape.obj'):
    path = tmp_path / name
    mesh.export(path, digits=17)
    return path


def test_rotated_translated_box_matches_closed_form(tmp_path):
    extents = np.array([.08,.12,.2])
    rotation = Rotation.from_euler('zyx',[.31,-.47,.19]).as_matrix()
    center = np.array([.24,-.18,.37])
    mesh = trimesh.creation.box(extents=extents)
    mesh.vertices = mesh.vertices @ rotation.T + center
    path = export(tmp_path,mesh)
    original = path.read_bytes()
    result = estimate_prior(path, length_unit='m', frame=FRAME, density=DENSITY)
    assert result['status']=='PRIOR_AVAILABLE'
    volume = np.prod(extents); mass = volume * 800
    oracle = mass/12 * np.diag([extents[1]**2+extents[2]**2,extents[0]**2+extents[2]**2,extents[0]**2+extents[1]**2])
    np.testing.assert_allclose(result['geometry']['volume_m3'],volume,rtol=1e-13)
    np.testing.assert_allclose(result['physical_properties']['center_of_mass']['value'],center,atol=1e-15)
    np.testing.assert_allclose(result['physical_properties']['inertia']['value'],rotation@oracle@rotation.T,atol=1e-16,rtol=1e-12)
    np.testing.assert_allclose(result['physical_properties']['mass']['value'],mass,rtol=1e-13)
    assert path.read_bytes()==original


def test_declared_length_units_produce_same_metric_prior(tmp_path):
    path = export(tmp_path,trimesh.creation.box(extents=[80,120,200]))
    result = estimate_prior(path,length_unit='mm',frame=FRAME,density=DENSITY)
    assert result['physical_properties']['mass']['value']==pytest.approx(.08*.12*.2*800)
    np.testing.assert_allclose(result['geometry']['bounds_m'],[[-.04,-.06,-.1],[.04,.06,.1]])


def test_uniform_scale_changes_mass_cubically_inertia_quintically(tmp_path):
    mesh = trimesh.creation.box(extents=[.08,.12,.2])
    first = estimate_prior(export(tmp_path,mesh,'one.obj'),length_unit='m',frame=FRAME,density=DENSITY)
    mesh.apply_scale(2)
    second = estimate_prior(export(tmp_path,mesh,'two.obj'),length_unit='m',frame=FRAME,density=DENSITY)
    assert second['physical_properties']['mass']['value']==pytest.approx(first['physical_properties']['mass']['value']*8)
    np.testing.assert_allclose(second['physical_properties']['inertia']['value'],np.array(first['physical_properties']['inertia']['value'])*32)


def test_missing_density_preserves_unknown_mass_and_inertia(tmp_path):
    result = estimate_prior(export(tmp_path,trimesh.creation.box()),length_unit='m',frame=FRAME)
    assert result['status']=='GEOMETRY_ONLY'
    for name in ['density','mass','inertia']:
        assert result['physical_properties'][name]['status']=='unknown'
    assert result['physical_properties']['center_of_mass']['status']=='estimated'
    assert result['scene_physics_properties']=={}


@pytest.mark.parametrize('case',['open','negative'])
def test_invalid_volume_returns_parseable_unavailable(tmp_path,case):
    mesh = trimesh.creation.box()
    if case=='open':mesh.update_faces(np.arange(len(mesh.faces)-1))
    else:mesh.faces = mesh.faces[:,::-1]
    result=estimate_prior(export(tmp_path,mesh),length_unit='m',frame=FRAME,density=DENSITY)
    assert result['status']=='GEOMETRY_UNAVAILABLE'
    assert result['physical_properties']['mass']['status']=='unknown'
    assert result['physical_properties']['density']['status']=='declared'


def test_exact_position_index_seams_preserve_geometry(tmp_path):
    mesh = trimesh.creation.box(extents=[.1,.2,.3])
    triangles=mesh.triangles
    duplicate=trimesh.Trimesh(vertices=triangles.reshape(-1,3),faces=np.arange(len(triangles)*3).reshape(-1,3),process=False)
    result=estimate_prior(export(tmp_path,duplicate),length_unit='m',frame=FRAME,density=DENSITY)
    assert result['status']=='PRIOR_AVAILABLE'
    assert result['geometry']['position_vertices']==8
    assert result['geometry']['source_vertices']==36


@pytest.mark.parametrize('minimum,maximum',[(0,1000),(1000,400),(float('nan'),1000)])
def test_density_bounds_have_physical_order(tmp_path,minimum,maximum):
    with pytest.raises(ValueError,match='Density interval'):
        estimate_prior(export(tmp_path,trimesh.creation.box()),length_unit='m',frame=FRAME,
                       density=DensityInterval(minimum,maximum,'task_declared',('Synthetic',)))
