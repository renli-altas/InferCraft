"""

设备层

- CUDA：``torch.cuda``，通信走 NCCL。
- NPU：``torch_npu``，通信走 HCCL，图模式走 ACL Graph。

"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch

from .config import DeviceType


def _try_import_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return True


def npu_available() -> bool:
    if not _try_import_npu():
        return False
    try:
        return bool(torch.npu.is_available())
    except Exception:
        return False


@dataclass(frozen=True)
class Device:
    type: DeviceType
    index: int = 0

    @property
    def torch_device(self) -> torch.device:
        if self.type is DeviceType.NPU:
            return torch.device(f"npu:{self.index}")
        if self.type is DeviceType.CUDA:
            return torch.device(f"cuda:{self.index}")
        return torch.device("cpu")

    @property
    def name(self) -> str:
        if self.type is DeviceType.CPU:
            return "cpu"
        return f"{self.type.value}:{self.index}"

    def synchronize(self) -> None:
        if self.type is DeviceType.CUDA:
            torch.cuda.synchronize(self.index)
        elif self.type is DeviceType.NPU:
            torch.npu.synchronize(self.index)

    def memory_info(self) -> tuple[int, int]:
        """返回 (空闲字节, 总字节)；CPU 返回 (0, 0)。"""
        if self.type is DeviceType.CUDA:
            free, total = torch.cuda.mem_get_info(self.index)
            return int(free), int(total)
        if self.type is DeviceType.NPU:
            try:
                free, total = torch.npu.mem_get_info(self.index)
                return int(free), int(total)
            except Exception:
                return 0, 0
        return 0, 0

    @contextlib.contextmanager
    def stream(self):
        if self.type is DeviceType.CUDA:
            with torch.cuda.stream(torch.cuda.Stream(device=self.index)):
                yield
        else:
            yield

    def graph_context(self):
        if self.type is DeviceType.CUDA:
            return torch.cuda.graphs.graph_ctx if False else contextlib.nullcontext()
        return contextlib.nullcontext()


def default_device() -> Device:
    """自动选择：CUDA > NPU > CPU。"""
    if torch.cuda.is_available():
        return Device(DeviceType.CUDA, 0)
    if npu_available():
        return Device(DeviceType.NPU, 0)
    return Device(DeviceType.CPU, 0)


def resolve_device(pref: DeviceType | None, index: int = 0) -> Device:
    if pref is not None:
        return Device(pref, index)
    return Device(default_device().type, index)
