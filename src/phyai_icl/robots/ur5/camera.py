"""Optional RealSense wrist camera: lazily imported, gracefully absent.

If `pyrealsense2` is not installed, `UR5Robot` simply runs without images —
import of this module never fails; only `open()` raises, and only when a
camera is actually configured and used.
"""

from __future__ import annotations

import io
from typing import Any


class RealsenseCamera:
    def __init__(
        self,
        *,
        serial: str | None = None,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        jpeg_quality: int = 85,
    ) -> None:
        self._serial = serial
        self._width = width
        self._height = height
        self._fps = fps
        self._jpeg_quality = jpeg_quality
        self._pipeline: Any = None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> RealsenseCamera:
        return cls(
            serial=config.get("serial"),
            width=config.get("width", 640),
            height=config.get("height", 480),
            fps=config.get("fps", 30),
            jpeg_quality=config.get("jpeg_quality", 85),
        )

    def open(self) -> None:
        import pyrealsense2 as rs  # lazy: optional dependency

        self._pipeline = rs.pipeline()
        config = rs.config()
        if self._serial:
            config.enable_device(self._serial)
        config.enable_stream(rs.stream.color, self._width, self._height, rs.format.bgr8, self._fps)
        self._pipeline.start(config)

    def close(self) -> None:
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None

    def capture_jpeg(self) -> bytes | None:
        if self._pipeline is None:
            return None
        frames = self._pipeline.wait_for_frames()
        color = frames.get_color_frame()
        if not color:
            return None
        import numpy as np
        from PIL import Image

        array = np.asanyarray(color.get_data())[:, :, ::-1]  # BGR -> RGB
        buffer = io.BytesIO()
        Image.fromarray(array).save(buffer, format="JPEG", quality=self._jpeg_quality)
        return buffer.getvalue()
