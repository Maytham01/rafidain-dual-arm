"""Offscreen rendering.

Two back-ends behind one small class:

    filament  physically-based renderer shipped with MuJoCo 4 (image-based lighting,
              soft shadows, metals) — used for every picture and video of the project
    classic   the legacy OpenGL renderer — automatic fallback

    with Renderer(model, 1920, 1080) as r:
        img = r.render(data, camera="overview")
"""
from __future__ import annotations

import collections.abc as _abc

import mujoco
import numpy as np

if not hasattr(_abc, "Buffer"):          # Python 3.11: the Filament helper expects 3.12's Buffer ABC
    _abc.Buffer = object

_FILAMENT_OK: bool | None = None


def _filament_modules():
    import mujoco.studio  # noqa: F401  (registers the resource providers for the Filament materials)
    from mujoco.studio import window  # noqa: F401
    from mujoco import mjrf
    from mujoco.rendering.filament import model_scene, renderer
    return mjrf, model_scene, renderer


def free_camera(lookat=(0.3, 0.0, 0.95), distance=2.4, azimuth=140.0, elevation=-18.0) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    return cam


class Renderer:
    def __init__(self, model: mujoco.MjModel, width: int = 1280, height: int = 720, backend: str = "auto"):
        global _FILAMENT_OK
        self.model, self.width, self.height = model, width, height
        self.backend = None
        self._scratch = mujoco.MjData(model)
        if backend in ("auto", "filament") and _FILAMENT_OK is not False:
            try:
                mjrf, model_scene, renderer = _filament_modules()
                cfg = mjrf.ContextConfig()
                cfg.graphics_api = mjrf.GraphicsApi.GRAPHICS_API_OPENGL
                self._ctx = mjrf.Context(cfg)
                self._r = renderer.Renderer(self._ctx)
                self._ms = model_scene.ModelScene(self._ctx, model, self._r.scene("scn"))
                self._px = np.empty((height, width, 3), dtype=np.uint8)
                self._r.target("out", self._px)
                self._view_cls = renderer.View
                self.backend = "filament"
                _FILAMENT_OK = True
            except Exception as exc:  # pragma: no cover - depends on the GPU / driver
                if backend == "filament":
                    raise
                _FILAMENT_OK = False
                print(f"[render] Filament unavailable ({exc!r}); using the classic renderer")
        if self.backend is None:
            self._classic = mujoco.Renderer(model, height=height, width=width)
            self.backend = "classic"

    def _camera(self, data, camera) -> mujoco.MjvCamera:
        if isinstance(camera, mujoco.MjvCamera):
            return camera
        cam = mujoco.MjvCamera()
        if camera is None:
            mujoco.mjv_defaultFreeCamera(self.model, cam)
            return cam
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = self.model.camera(camera).id if isinstance(camera, str) else int(camera)
        return cam

    def render(self, data: mujoco.MjData, camera=None, scene_option: mujoco.MjvOption | None = None) -> np.ndarray:
        """RGB image (H, W, 3) uint8 of the given state."""
        cam = self._camera(data, camera)
        if self.backend == "filament":
            self._ms.update(data)
            view = self._view_cls(scene="scn", target="out", camera=mujoco.mjv_camera2GLCamera(self.model, data, cam))
            self._r.render([view])
            return self._px.copy()
        if scene_option is not None:
            self._classic.update_scene(data, camera=cam, scene_option=scene_option)
        else:
            self._classic.update_scene(data, camera=cam)
        return self._classic.render().copy()

    def render_qpos(self, qpos: np.ndarray, camera=None, mocap_pos=None, mocap_quat=None) -> np.ndarray:
        """Render a configuration given only as qpos (uses an internal scratch MjData)."""
        d = self._scratch
        d.qpos[:] = qpos
        if mocap_pos is not None:
            d.mocap_pos[:] = mocap_pos
        if mocap_quat is not None:
            d.mocap_quat[:] = mocap_quat
        mujoco.mj_forward(self.model, d)
        return self.render(d, camera)

    def close(self):
        if self.backend == "classic":
            self._classic.close()
        else:
            for name in ("_ms", "_r", "_ctx"):
                if hasattr(self, name):
                    delattr(self, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def save_png(path, img: np.ndarray):
    import imageio.v3 as iio
    iio.imwrite(str(path), img)


def write_video(path, frames, fps: int = 50, quality: int = 8):
    import imageio
    with imageio.get_writer(str(path), fps=fps, quality=quality, macro_block_size=1) as w:
        for f in frames:
            w.append_data(f)
