"""Unified real-time EEG streaming spine and stateful causal DSP for Neuromap."""

from .base import ChannelMapper, EEGChunk, EEGStreamSource, StreamMetrics
from .brainflow_source import BrainFlowStreamSource, is_brainflow_available
from .causal_dsp import CausalFilterBank, CausalSOSFilter, resample_chunk
from .lsl_source import LSLStreamSource, is_pylsl_available
from .replay_source import ReplayStreamSource

__all__ = [
    "BrainFlowStreamSource",
    "CausalFilterBank",
    "CausalSOSFilter",
    "ChannelMapper",
    "EEGChunk",
    "EEGStreamSource",
    "LSLStreamSource",
    "ReplayStreamSource",
    "StreamMetrics",
    "is_brainflow_available",
    "is_pylsl_available",
    "resample_chunk",
]
