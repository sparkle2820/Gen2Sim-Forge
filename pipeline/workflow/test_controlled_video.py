"""Real lossless video decoding retains pixels, camera correspondence and properties."""
import os
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
from workflow.engine import Artifact,Context,read_json,sha256,write_json
from workflow.controlled_video import materialize
from workflow.test_gaussian_metadata import source_observations


def test_lossless_controlled_video_keeps_camera_pixels_and_properties(tmp_path):
    ffmpeg=os.environ.get('GEN2SIM_TEST_FFMPEG')
    if not ffmpeg:pytest.skip('Set GEN2SIM_TEST_FFMPEG to installed real FFmpeg')
    source=tmp_path/'source';d=source_observations(source)
    rng=np.random.default_rng(7)
    for row in d['train']:
        path=source/row['rgb'];Image.fromarray(rng.integers(0,256,(256,256,3),dtype=np.uint8)).save(path)
        d['files'][row['rgb']]={'bytes':path.stat().st_size,'sha256':sha256(path)}
    write_json(source/'observations.json',d);out=tmp_path/'out';out.mkdir()
    artifact=materialize({'ffmpeg':ffmpeg,'fps':8},{'observations':Artifact('CalibratedObservations',source,('physics_diagnostic',))},Context(tmp_path,out,'physics_diagnostic'))
    decoded=read_json(artifact.root/'observations.json');receipt=read_json(out/'controlled-video.json')
    assert receipt['frames']==2 and receipt['lossless_RGB_max_abs']==0
    assert decoded['decoded_pts_s']==[0,.125]
    assert decoded['mesh_sha256']==d['mesh_sha256']
    for original,current in zip(d['heldout'],decoded['heldout']):
        for key,value in original.items():assert current[key]==value
    for a,b in zip(d['train'],decoded['train']):
        np.testing.assert_allclose(a['T_world_camera'],b['T_world_camera'],atol=1e-14)
        np.testing.assert_array_equal(np.asarray(Image.open(source/a['rgb'])),np.asarray(Image.open(out/b['rgb'])))
    assert (out/'preview.mp4').is_file() and (out/'controlled.mp4').is_file()
    assert not list(out.glob('encode-*'))
