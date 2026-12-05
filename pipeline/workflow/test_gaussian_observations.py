import numpy as np
import pytest
from workflow.gaussian_observations import composite_linear
from workflow.consumer_nodes import _scene_eval_parameters
from workflow.engine import WorkflowError


def arrays():
    return (np.full((256,256,3),255,np.uint8),np.ones((256,256),np.float32),
            np.zeros((256,256,3),np.uint8),np.full((256,256),.5,np.float32),np.full((256,256),.5,np.float32))


def test_linear_premultiplied_rgb_and_depth_occlusion():
    native,depth,rgb,z,alpha=arrays();rgb[:,:,0]=128
    image,visible=composite_linear(native,depth,rgb,z,alpha)
    assert visible.all()
    np.testing.assert_allclose(image[0,0],[255,188,188],atol=1)
    depth[:]=.2;blocked,visible=composite_linear(native,depth,rgb,z,alpha)
    assert not visible.any();np.testing.assert_array_equal(blocked,native)
    depth[:]=0;assert composite_linear(native,depth,rgb,z,alpha)[1].all()


def test_alpha_and_raster_contract():
    native,depth,rgb,z,alpha=arrays();alpha[:]=0
    np.testing.assert_array_equal(composite_linear(native,depth,rgb,z,alpha)[0],native)
    with pytest.raises(ValueError,match='RGB'):composite_linear(native.astype(float),depth,rgb,z,alpha)
    alpha[:]=np.nan
    with pytest.raises(ValueError,match='Finite'):composite_linear(native,depth,rgb,z,alpha)


def test_observation_backend_is_explicit_and_bounded():
    case={'id':'probe','arm':'base','suite':'libero_object','task_index':7,'initial_state':0,'seed':7,'env_seed':0}
    _scene_eval_parameters({'runtime':'r.json','cases':[dict(case,observation_backend='gaussian_mixed')]})
    with pytest.raises(WorkflowError,match='backend'):
        _scene_eval_parameters({'runtime':'r.json','cases':[dict(case,observation_backend='unknown')]})
