"""Configurações centrais do Robô Diretor de Vídeos."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

# Resolução padrão vertical 9:16 para Instagram Reels e TikTok
OUTPUT_WIDTH = 1080
OUTPUT_HEIGHT = 1920
OUTPUT_FPS = 30

# Zonas seguras (em pixels para canvas 1080x1920) garantindo que nenhum texto
# fique escondido atrás da interface do Instagram Reels ou TikTok.
SAFE_ZONE_TOP = 220
SAFE_ZONE_BOTTOM = 420  # margem a partir da borda inferior (y <= 1500)
SAFE_ZONE_LEFT = 70
SAFE_ZONE_RIGHT = 160  # margem para botões de curtir/comentar/compartilhar

# Modelos atuais da Gemini API (google-genai >= 3.8.0)
DEFAULT_DIRECTOR_MODEL = "gemini-helium"
DEFAULT_TRANSCRIBE_MODEL = "gemini-transcribe-1"

# Extensões de vídeo aceitas na pasta de entrada
SUPPORTED_VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi")


@dataclass
class DirectorConfig:
    """Configuração de execução do pipeline de edição."""

    gemini_api_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("GEMINI_API_KEY")
    )
    director_model: str = DEFAULT_DIRECTOR_MODEL
    transcribe_model: str = DEFAULT_TRANSCRIBE_MODEL
    transcribe_backend: Literal["gemini", "faster-whisper", "auto"] = "auto"
    language: str = "pt-BR"
    custom_vocabulary: list[str] = field(default_factory=list)

    # Radar de tendências (atualiza automaticamente via Google Search grounding)
    enable_live_trends: bool = True
    trends_cache_path: Optional[Path] = None
    trends_cache_ttl_days: int = 7

    # Forçar um estilo específico ou deixar o Diretor escolher ("auto")
    forced_style: Optional[str] = None
    editing_preference: Literal["produzido", "equilibrado", "organico"] = "produzido"
    motion_intensity: Literal["alto", "medio", "sutil"] = "alto"
    target_platform: Literal["both", "instagram_reels", "tiktok"] = "both"

    # Trilha sonora sem direitos autorais (04_Trilhas) e efeitos sonoros sutis (SFX)
    music_dir: Optional[Path] = None
    enable_music: bool = True
    auto_populate_music: bool = True
    music_volume_db: float = -24.0
    enable_sfx: bool = True

    # Correção de olhar para a câmera (reduz aparência de leitura de teleprompter)
    eye_contact_mode: Literal["off", "local_iris", "nvidia_nim"] = "local_iris"
    eye_contact_strength: float = 0.65  # 0.0 a 1.0 (0.65 = natural e firme na lente)
    nvidia_api_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("NVIDIA_API_KEY")
    )

    # Vídeo & Áudio
    output_width: int = OUTPUT_WIDTH
    output_height: int = OUTPUT_HEIGHT
    output_fps: int = OUTPUT_FPS
    target_lufs: float = -14.0
    prefer_nvenc: bool = True
    fonts_dir: Optional[Path] = None
    face_sample_fps: float = 2.0

    # Modo diagnóstico / testes sem chamada externa
    keep_temp_files: bool = False
    work_dir: Optional[Path] = None

    def resolve_api_key(self) -> Optional[str]:
        return self.gemini_api_key or os.environ.get("GEMINI_API_KEY")
