"""Small wrapper around PySpin for a fixed rig of FLIR Blackfly S cameras.

Settings live in settings.json and use the same feature names as SpinView's
Features panel, so anything you find there can be copied straight into the file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import PySpin

SETTINGS_PATH = Path(__file__).with_name("settings.json")


def load_settings(path: Path = SETTINGS_PATH) -> dict:
    return json.loads(Path(path).read_text())


def save_settings(settings: dict, path: Path = SETTINGS_PATH) -> None:
    Path(path).write_text(json.dumps(settings, indent=2) + "\n")


def _node(nodemap, name: str):
    node = nodemap.GetNode(name)
    if node is None or not PySpin.IsAvailable(node):
        raise KeyError(f"feature {name!r} is not available on this camera")
    return node


def set_feature(nodemap, name: str, value) -> None:
    """Set any feature (enum, float, int, bool) by its SpinView name."""
    node = _node(nodemap, name)
    if not PySpin.IsWritable(node):
        raise PermissionError(f"feature {name!r} is not writable right now")
    if isinstance(value, bool):
        value = "true" if value else "false"
    PySpin.CValuePtr(node).FromString(str(value))


def get_feature(nodemap, name: str) -> str:
    node = _node(nodemap, name)
    if not PySpin.IsReadable(node):
        raise PermissionError(f"feature {name!r} is not readable right now")
    return PySpin.CValuePtr(node).ToString()


@dataclass
class Camera:
    index: int
    serial: str
    cam: object  # PySpin.CameraPtr

    def set(self, name: str, value) -> None:
        try:
            set_feature(self.cam.GetNodeMap(), name, value)
        except Exception as e:
            raise RuntimeError(f"cam{self.index} (SN {self.serial}): setting {name}={value!r} failed: {e}") from e

    def get(self, name: str) -> str:
        return get_feature(self.cam.GetNodeMap(), name)

    def get_float(self, name: str) -> float:
        return float(self.get(name))

    def set_float(self, name: str, value: float) -> float:
        """Set a float feature, clamped to the camera's allowed range. Returns the value used."""
        node = PySpin.CFloatPtr(_node(self.cam.GetNodeMap(), name))
        value = min(max(value, node.GetMin()), node.GetMax())
        node.SetValue(value)
        return value

    def balance_ratio(self, channel: str) -> float:
        self.set("BalanceRatioSelector", channel)
        return self.get_float("BalanceRatio")

    def set_balance_ratio(self, channel: str, value: float) -> float:
        self.set("BalanceRatioSelector", channel)
        return self.set_float("BalanceRatio", value)


class Rig:
    """All connected cameras, opened, ordered by cam index and configured from settings.

    Use as a context manager so the cameras are always released; otherwise they stay
    locked until the process exits and SpinView can't open them.
    """

    def __init__(self, settings: dict):
        self.settings = settings
        self.cameras: list[Camera] = []
        self.system = PySpin.System.GetInstance()
        self._cam_list = self.system.GetCameras()
        self._processor = PySpin.ImageProcessor()
        self._processor.SetColorProcessing(PySpin.SPINNAKER_COLOR_PROCESSING_ALGORITHM_HQ_LINEAR)
        try:
            self._open()
        except BaseException:
            self.close()
            raise

    def _open(self) -> None:
        found = {}
        for i in range(self._cam_list.GetSize()):
            cam = self._cam_list.GetByIndex(i)
            found[get_feature(cam.GetTLDeviceNodeMap(), "DeviceSerialNumber")] = cam
        if not found:
            raise RuntimeError("no cameras found (is SpinView still open, or a cable on a USB 2 port?)")

        mapping = self.settings.get("cameras") or {}
        if mapping:
            missing = sorted(set(mapping) - set(found))
            if missing:
                raise RuntimeError(f"cameras in settings.json not connected: {missing} (connected: {sorted(found)})")
            order = sorted(mapping, key=mapping.get)
            indices = [mapping[s] for s in order]
        else:
            order = sorted(found)
            indices = list(range(len(order)))
        for serial in sorted(set(found) - set(order)):
            print(f"warning: camera SN {serial} is connected but not in settings.json 'cameras'; ignoring it")

        for index, serial in zip(indices, order):
            cam = found[serial]
            cam.Init()
            camera = Camera(index, serial, cam)
            self.cameras.append(camera)
            self.apply_settings(camera)

    def apply_settings(self, camera: Camera) -> None:
        for name, value in self.settings["features"].items():
            camera.set(name, value)
        wb = self.settings.get("white_balance", {})
        for channel, value in wb.get(camera.serial, wb.get("default", {})).items():
            camera.set_balance_ratio(channel, value)

    def start(self, newest_only: bool) -> None:
        """Start streaming. newest_only=True for live preview (drops old frames),
        False for recording (keeps every frame in order)."""
        mode = "NewestOnly" if newest_only else "OldestFirst"
        for c in self.cameras:
            set_feature(c.cam.GetTLStreamNodeMap(), "StreamBufferHandlingMode", mode)
            c.set("AcquisitionMode", "Continuous")
            c.cam.BeginAcquisition()

    def grab_bgr(self, camera: Camera, timeout_ms: int = 1000) -> np.ndarray | None:
        """Next frame from one camera, debayered to an HxWx3 BGR uint8 array (None if lost)."""
        try:
            image = camera.cam.GetNextImage(timeout_ms)
        except PySpin.SpinnakerException:
            return None
        try:
            if image.IsIncomplete():
                return None
            return self._processor.Convert(image, PySpin.PixelFormat_BGR8).GetNDArray().copy()
        finally:
            image.Release()

    def close(self) -> None:
        for c in self.cameras:
            try:
                if c.cam.IsStreaming():
                    c.cam.EndAcquisition()
                c.cam.DeInit()
            except PySpin.SpinnakerException as e:
                print(f"warning: closing cam{c.index} failed: {e}")
            # Spinnaker refuses to shut down while any Python object still points at a camera,
            # and callers may keep Camera objects around (e.g. a leftover loop variable).
            c.cam = None
        self.cameras.clear()
        self._cam_list.Clear()
        try:
            self.system.ReleaseInstance()
        except PySpin.SpinnakerException as e:
            print(f"warning: releasing Spinnaker failed: {e}")

    def __enter__(self) -> Rig:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
