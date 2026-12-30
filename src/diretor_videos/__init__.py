"""Robô Diretor de Vídeos — edição, legendas e enquadramento 9:16 com Gemini."""

from .config import DirectorConfig
from .models import (
    EditPlan,
    PipelineResult,
    QCReport,
    StyleId,
    Transcript,
    TrendRadar,
    WordTimestamp,
)
from .pipeline import VideoDirectorPipeline
from .styles import STYLE_CATALOG, get_style_spec

__all__ = [
    "DirectorConfig",
    "EditPlan",
    "PipelineResult",
    "QCReport",
    "STYLE_CATALOG",
    "StyleId",
    "Transcript",
    "TrendRadar",
    "VideoDirectorPipeline",
    "WordTimestamp",
    "get_style_spec",
]
__version__ = "0.1.0"
