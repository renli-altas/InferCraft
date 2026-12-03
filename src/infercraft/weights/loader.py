"""权重加载：从 safetensors 流式读取，逐张量搬到目标设备并转 dtype。

"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import torch
from safetensors import safe_open


class SafetensorsWeightLoader:
    def __init__(
            self,
            model_dir: str | Path,
            device: torch.device,
            dtype: torch.dtype,
            *,
            include_prefix: tuple[str, ...] | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = device
        self.dtype = dtype
        self.include_prefix = include_prefix
        self.shard_paths = self._resolve_shards()

    def _resolve_shards(self) -> list[Path]:
        index = self.model_dir / "model.safetensors.index.json"
        if index.exists():
            with index.open("r", encoding="utf-8") as f:
                weight_map = json.load(f)["weight_map"]
            return [self.model_dir / name for name in sorted(set(weight_map.values()))]
        shards = sorted(self.model_dir.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(
                f"{self.model_dir} 下没有 safetensors 权重；若是 GGUF 见 models/gguf.py（阶段 6）"
            )
        return shards

    def names(self) -> list[str]:
        out: list[str] = []
        for path in self.shard_paths:
            with safe_open(path, framework="pt", device="cpu") as f:
                out.extend(f.keys())
        return out

    def items(self) -> Iterator[tuple[str,torch.Tensor]]:
        """逐张量产出 ``(name, tensor)``，峰值内存只多一份张量。"""
        for path in self.shard_paths:
            with safe_open(path, framework="pt", device="cpu") as f:
                for name in f.keys():
                    if self.include_prefix and not name.startswith(self.include_prefix):
                        continue
                    yield name, f.get_tensor(name).to(device=self.device, dtype=self.dtype)
