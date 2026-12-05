# Third-Party Notices, Upstream Dependencies, and Redistribution Boundaries

`Gen2Sim-Forge` ships original orchestration, asset-admission, metadata, rendering-adapter,
and evaluation code under the [MIT License](LICENSE). No upstream third-party source trees,
pretrained model weights, or copyrighted benchmark meshes are bundled in this repository.

## 1. Upstream Software Dependencies

| Dependency | Upstream License | Tested Version | Integration Mode |
| --- | --- | --- | --- |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | Apache-2.0 | `3.13.0` (policy/physics), `3.9.0` (appearance) | External Python package |
| [MuJoCo-Warp](https://github.com/google-deepmind/mujoco_warp) | Apache-2.0 | `3.13.0` | External Python package |
| [CoACD](https://github.com/SarahWeiii/CoACD) | MIT | `1.0.11` | External Python package (`coacd`) |
| [gsplat](https://github.com/nerfstudio-project/gsplat) | Apache-2.0 | `1.5.3` | External Python package (CUDA) |
| [robosuite](https://github.com/ARISE-Initiative/robosuite) | MIT | `1.4.1` | External Python package |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | See upstream | `0.1.0` | Read-only external task/predicate reference |
| [OpenVLA-OFT](https://github.com/moojink/openvla-oft) | MIT | Upstream `main` | External checkout; local diffs shipped as `pipeline/upstream_patches/*.patch` |
| [manifold3d](https://github.com/elalish/manifold) | Apache-2.0 | `3.4.1` | External Python package |

## 2. Asset and Dataset Redistribution Boundaries

To keep this public release cleanly licensed:

- **No benchmark visual/collision meshes** (`.obj`, `.stl`, `.glb`, `.msh`) or textures from
  LIBERO, YCB, Google Scanned Objects, or commercial 3D generators are included in this repository.
- **No model checkpoints or datasets** are distributed here. Users obtain pretrained weights
  and benchmark datasets directly from their respective upstream sources under each source's
  applicable license terms (note that some community datasets, such as `robbyant/libero-long-lerobot`,
  carry non-commercial `CC BY-NC-SA` terms).
- All benchmark figures in `assets/figures/` depict original experimental measurements and
  simulation renders generated during research evaluation.
