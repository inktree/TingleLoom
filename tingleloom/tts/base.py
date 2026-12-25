# -*- coding: utf-8 -*-
"""TTS 引擎抽象：结果结构、合成参数、引擎协议。

不同引擎（本地 ONNX 部署包、未来的其他）都实现 TTSEngine 协议，
批处理层只依赖这个协议，方便替换。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Protocol

from .. import config


@dataclass
class TTSResult:
    path: Path
    sample_rate: int
    duration_seconds: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SynthOptions:
    """一次合成的可选采样 / 切分 / 语速覆盖参数。

    所有字段默认为 None：未显式指定时，优先使用所选模型部署包自身的默认推理参数；
    只有显式设置（非 None）的字段才会透传覆盖并进入缓存键。
    """

    top_k: Optional[int] = None
    top_p: Optional[float] = None
    temperature: Optional[float] = None
    repetition_penalty: Optional[float] = None
    noise_scale: Optional[float] = None
    fragment_interval: Optional[float] = None
    fragment_strategy: Optional[str] = None
    max_fragment_characters: Optional[int] = None
    rng_strategy: Optional[str] = None
    whisper_sampling: Optional[str] = None
    speed: Optional[float] = None

    def engine_kwargs(self) -> Dict[str, Any]:
        """仅返回显式设置（非 None）的关键字参数，未指定项由引擎自身默认值决定。"""
        all_fields = {
            "top_k": self.top_k,
            "top_p": self.top_p,
            "temperature": self.temperature,
            "repetition_penalty": self.repetition_penalty,
            "noise_scale": self.noise_scale,
            "fragment_interval": self.fragment_interval,
            "fragment_strategy": self.fragment_strategy,
            "max_fragment_characters": self.max_fragment_characters,
            "rng_strategy": self.rng_strategy,
            "whisper_sampling": self.whisper_sampling,
            "speed": self.speed,
        }
        return {k: v for k, v in all_fields.items() if v is not None}


class TTSEngine(Protocol):
    engine_id: str
    sample_rate: int

    def synthesize(self, text: str, language: str, preset: str,
                   seed: int = 1234, **options) -> TTSResult:
        ...
