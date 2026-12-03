"""Local frame sources with shared ROI, masking and resizing."""

import sys
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from .config import CaptureSettings, PrivacySettings


def prepare_rgb(bgr: np.ndarray, capture: CaptureSettings, privacy: PrivacySettings) -> np.ndarray:
    height, width = bgr.shape[:2]
    roi = capture.roi
    if roi and (roi.x + roi.width > width or roi.y + roi.height > height):
        raise ValueError("ROI is outside the input frame")
    if privacy.masks:
        bgr = bgr.copy()
        for mask in privacy.masks:
            bgr[mask.y:mask.y + mask.height, mask.x:mask.x + mask.width] = 0
    if roi:
        bgr = bgr[roi.y:roi.y + roi.height, roi.x:roi.x + roi.width]
    height, width = bgr.shape[:2]
    scale = min(capture.width / width, capture.height / height, 1.)
    if scale < 1:
        bgr = cv2.resize(bgr, (max(1, round(width * scale)), max(1, round(height * scale))),
                         interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@contextmanager
def open_source(settings: CaptureSettings):
    """Yield a read function, effective backend, and optional media source FPS."""
    if settings.kind == "desktop":
        camera = None
        can_try_dxgi = sys.platform == "win32" and settings.monitor >= 0
        if settings.desktop_backend == "dxgi" and not can_try_dxgi:
            raise ValueError("DXGI needs Windows and an individual monitor")
        if can_try_dxgi and settings.desktop_backend != "mss":
            try:
                import dxcam

                camera = dxcam.create(output_idx=settings.monitor, output_color="BGR")
            except Exception:
                if settings.desktop_backend == "dxgi":
                    raise
        if camera is not None:
            try:
                yield lambda: camera.grab(new_frame_only=False), "dxgi", None
            finally:
                camera.release()
            return

        import mss

        with mss.MSS() as screen:
            index = settings.monitor + 1
            if index >= len(screen.monitors):
                raise ValueError("Monitor index is out of range")
            monitor = screen.monitors[index]
            yield lambda: cv2.cvtColor(np.asarray(screen.grab(monitor)), cv2.COLOR_BGRA2BGR), "mss", None
        return

    if settings.kind == "video":
        path = Path(settings.video_path).expanduser()
        if sys.platform == "win32" and path.drive.startswith("\\\\"):
            raise ValueError("Video path must be on a local filesystem")
        if not path.is_file():
            raise ValueError("Video path must identify an existing local file")
        target = str(path.resolve())
    else:
        target = settings.camera
    cap = cv2.VideoCapture(target)
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open {settings.kind} input")
        media_fps = cap.get(cv2.CAP_PROP_FPS) if settings.kind == "video" else None

        def read_video():
            success, frame = cap.read()
            if not success and settings.kind == "video":
                raise EOFError
            return frame if success else None

        yield read_video, "opencv", media_fps if media_fps and media_fps > 0 else None
    finally:
        cap.release()
