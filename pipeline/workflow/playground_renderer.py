"""Static room adapter for the released GS-Playground BatchSplat interface."""
import numpy as np


def layers(rgb, accumulated_depth):
    """The public API exposes RGB+D over a chosen background, not alpha or ED."""
    black, white = rgb[0], rgb[1]
    alpha = (1 - (white-black).mean(dim=-1)).clamp(0,1)
    depth = (accumulated_depth[0,...,0]/alpha.clamp_min(1e-7)).masked_fill(alpha <= 1e-5,0)
    return black, depth, alpha


class PlaygroundRoomRenderer:
    def __init__(self, path, digest):
        import torch
        from gaussian_renderer import GaussianData, __version__, batch_render
        from appearance_gsplat_artifact import COLOR_DIRECT_RGB, load_gsplat_npz

        if __version__ != '0.2.0':
            raise ValueError('The BatchSplat room adapter expects gaussian_renderer 0.2.0')
        raw=load_gsplat_npz(path,expected_sha256=digest)
        if raw.color_encoding != COLOR_DIRECT_RGB or raw.sh_degree != 0:
            raise ValueError('BatchSplat room adapter requires linear RGB')
        to_gpu=lambda a: torch.tensor(a,dtype=torch.float32,device='cuda')
        self.xyz=to_gpu(raw.means_splat_m)
        # Degree-0 GS convention: linear RGB = 0.5 + Y00 * coefficient.
        self.data=GaussianData(self.xyz,to_gpu(raw.quats_wxyz),to_gpu(raw.scales_m),
                               to_gpu(raw.opacities),to_gpu((raw.sh_coefficients-.5)/.28209479177387814))
        self.cls,self.batch=GaussianData,batch_render
        self.version=__version__

    def render(self, snapshot, camera, manifest):
        import torch
        from appearance_renderer import RenderedAppearance

        if camera.frame != snapshot.frame:
            raise ValueError('Room camera and simulator frame differ')
        mat=np.asarray(camera.T_world_camera)
        pos, rot=mat[:3,3], mat[:3,:3]
        pos_t=torch.tensor(pos,dtype=torch.float32,device='cuda')
        axis=torch.tensor(-rot[:,2],dtype=torch.float32,device='cuda')
        z=(self.xyz-pos_t)@axis
        use=(z>=max(camera.near_m,.01)) & (z<=camera.far_m)
        if use.any():
            data=self.cls(*(getattr(self.data,n)[use] for n in ('xyz','rot','scale','opacity','sh')))
            bg=torch.stack([torch.zeros((camera.height,camera.width,3),device='cuda'),
                            torch.ones((camera.height,camera.width,3),device='cuda')])
            color,d=self.batch(data,np.repeat(pos[None],2,axis=0),
                               np.repeat(rot.reshape(1,9),2,axis=0),
                               camera.height,camera.width,np.repeat(camera.vertical_fov_degrees,2),bg_imgs=bg)
            rgb,depth,alpha=layers(color,d)
            rgb=(rgb.clamp(0,1)*255+.5).to(torch.uint8).cpu().numpy()
            depth,alpha=depth.cpu().numpy(),alpha.cpu().numpy()
        else:
            rgb=np.zeros((camera.height,camera.width,3),dtype=np.uint8)
            depth=np.zeros((camera.height,camera.width),dtype=np.float32)
            alpha=depth.copy()
        return RenderedAppearance(frame=snapshot.frame,camera=camera,
            renderer_backend='gs_playground_batch_splat',manifest_sha256=manifest.content_sha256(),
            rgb=rgb,depth_m=depth,alpha=alpha)
