"""W5 step 6: swap a LIBERO hope object's XML for another one, process-wide.

LIBERO resolves every stable_hope_object from
``assets/stable_hope_objects/<obj>/<obj>.xml`` inside ``HopeBaseObject.__init__``
(hope_objects.py:15-27).  Installing the mapping there means EVERY env this
process builds -- the MJWarp rollout env, the CPU judge, the throwaway model
env -- gets the same object, and the scene still compiles through robosuite's
own path, so ``compiled_model_copy`` (the only sanctioned route into MJWarp)
is untouched.  Nothing is round-tripped through XML after compilation.
"""
from __future__ import annotations

import re

import numpy as np

_installed: dict = {}


def install(mapping: dict) -> None:
    import libero.libero.envs.objects.hope_objects as ho
    from robosuite.models.objects import MujocoXMLObject

    if getattr(ho.HopeBaseObject, "_x2_swapped", False):
        _installed.update(mapping)
        return
    orig = ho.HopeBaseObject.__init__

    def __init__(self, name, obj_name):
        if obj_name in _installed:
            MujocoXMLObject.__init__(
                self, _installed[obj_name], name=name,
                joints=[dict(type="free", damping="0.0005")], obj_type="all",
                duplicate_collision_geoms=False)
            self.category_name = "_".join(
                re.sub(r"([A-Z])", r" \1", self.__class__.__name__).split()).lower()
            self.rotation = (np.pi / 2, np.pi / 2)
            self.rotation_axis = "x"
            self.object_properties = {"vis_site_names": {}}
            self.x2_swapped_xml = _installed[obj_name]
        else:
            orig(self, name, obj_name)

    _installed.update(mapping)
    ho.HopeBaseObject.__init__ = __init__
    ho.HopeBaseObject._x2_swapped = True


def parse(spec: str) -> dict:
    """'tomato_sauce=/path/a.xml,other=/path/b.xml' -> dict"""
    out = {}
    for item in (spec or "").split(","):
        if item.strip():
            k, v = item.split("=", 1)
            out[k.strip()] = v.strip()
    return out
