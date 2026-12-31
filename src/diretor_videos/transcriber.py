"""Transcrição palavra-por-palavra usando Gemini Transcribe 1 (v1beta) ou Faster-Whisper."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Optional

from .config import DirectorConfig
from .models import Transcript, WordTimestamp


def probe_media_info(media_path: Path) -> dict[str, Any]:
    """Lê metadados do vídeo/áudio via ffprobe (duração, largura, altura, fps)."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(media_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)

    video_stream = next(
        (s for s in data.get("streams", []) if s.get("codec_type") == "video"), None
    )
    audio_stream = next(
        (s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None
    )
    duration = float(data.get("format", {}).get("duration", 0.0) or 0.0)

    width = int(video_stream.get("width", 0)) if video_stream else 0
    height = int(video_stream.get("height", 0)) if video_stream else 0

    # Trata rotação em metadados de celular (iPhone/Android gravam 1920x1080 com rotate=90)
    rotation = 0
    if video_stream:
        tags = video_stream.get("tags", {}) or {}
        if "rotate" in tags:
            try:
                rotation = int(tags["rotate"])
            except ValueError:
                rotation = 0
        for sd in video_stream.get("side_data_list", []) or []:
            if "rotation" in sd:
                try:
                    rotation = int(sd["rotation"])
                except ValueError:
                    pass
    if abs(rotation) in (90, 270) and width and height:
        width, height = height, width

    fps = 30.0
    if video_stream:
        rate_str = video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "30/1"
        if "/" in rate_str:
            num, den = rate_str.split("/", 1)
            if float(den) > 0:
                fps = float(num) / float(den)
        else:
            fps = float(rate_str)

    video_duration = float(video_stream.get("duration", 0.0) or 0.0) if video_stream else 0.0
    audio_duration = float(audio_stream.get("duration", 0.0) or 0.0) if audio_stream else 0.0

    return {
        "duration": duration,
        "video_duration": video_duration or duration,
        "audio_duration": audio_duration or duration,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "has_audio": audio_stream is not None,
        "rotation": rotation,
    }


def extract_audio_mp3(video_path: Path, output_audio_path: Path) -> Path:
    """Extrai faixa de áudio mono 16 kHz em MP3 leve para transcrição rápida."""
    output_audio_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "64k",
        str(output_audio_path),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return output_audio_path


def parse_offset_seconds(value: Any) -> Optional[float]:
    """Converte offsets do Gemini Transcribe ('1.250s', '0s', float ou int) para float em segundos."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s:
        return None
    if s.endswith("s"):
        s = s[:-1]
    try:
        return float(s)
    except ValueError:
        return None


def extract_words_from_gemini_response(response: Any) -> tuple[str, list[WordTimestamp]]:
    """Extrai texto completo e lista de WordTimestamp de uma Interaction do gemini-transcribe-1."""
    full_text = (getattr(response, "output_text", None) or "").strip()
    words: list[WordTimestamp] = []

    for step in getattr(response, "steps", None) or []:
        for content in getattr(step, "content", None) or []:
            content_text = getattr(content, "text", None) or ""
            content_bytes = content_text.encode("utf-8") if content_text else b""
            for ann in getattr(content, "annotations", None) or []:
                ann_type = getattr(ann, "type", None)
                if ann_type != "word_info":
                    continue
                word_text = getattr(ann, "text", None)
                if not word_text and content_bytes:
                    start_idx = getattr(ann, "start_index", None)
                    end_idx = getattr(ann, "end_index", None)
                    if start_idx is not None and end_idx is not None:
                        word_text = content_bytes[int(start_idx):int(end_idx)].decode(
                            "utf-8", errors="ignore"
                        )
                word_text = (word_text or "").strip()
                if not word_text:
                    continue
                start_sec = parse_offset_seconds(getattr(ann, "start_offset", None))
                end_sec = parse_offset_seconds(getattr(ann, "end_offset", None))
                if start_sec is None:
                    continue
                if end_sec is None or end_sec <= start_sec:
                    end_sec = start_sec + 0.12
                words.append(WordTimestamp(word=word_text, start=start_sec, end=end_sec))

    if not full_text and words:
        full_text = " ".join(w.word for w in words)

    # Caso a resposta venha sem word_info (ex.: áudio muito curto), distribui linearmente
    if full_text and not words:
        tokens = re.findall(r"\S+", full_text)
        step_dur = 0.28
        for idx, tok in enumerate(tokens):
            t0 = round(idx * step_dur, 3)
            words.append(WordTimestamp(word=tok, start=t0, end=round(t0 + step_dur, 3)))

    return full_text, words


def transcribe_with_gemini(
    audio_path: Path,
    duration: float,
    config: DirectorConfig,
) -> Transcript:
    """Transcreve o áudio com timestamps palavra-a-palavra usando gemini-transcribe-1 (v1beta)."""
    from google import genai

    api_key = config.resolve_api_key()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY não encontrada. Configure a chave da API Gemini antes de transcrever."
        )

    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    uploaded = client.files.upload(file=str(audio_path))
    try:
        transcription_cfg: dict[str, Any] = {
            "mode": {
                "type": "verbatim",
                "timestamp_granularities": ["word"],
            }
        }
        if config.language:
            transcription_cfg["language_codes"] = [config.language]
        if config.custom_vocabulary:
            transcription_cfg["custom_vocabulary"] = config.custom_vocabulary[:1000]

        interaction = client.interactions.create(
            model=config.transcribe_model,
            input=[
                {
                    "type": "audio",
                    "uri": uploaded.uri,
                    "mime_type": uploaded.mime_type or "audio/mp3",
                }
            ],
            generation_config={"transcription_config": transcription_cfg},
        )
    finally:
        # Limpa arquivo temporário nos servidores da Files API
        try:
            if getattr(uploaded, "name", None):
                client.files.delete(name=uploaded.name)
        except Exception:
            pass

    full_text, words = extract_words_from_gemini_response(interaction)
    return Transcript(
        full_text=full_text,
        language=config.language,
        duration=duration,
        words=words,
        backend=config.transcribe_model,
    )


def transcribe_with_faster_whisper(
    audio_path: Path,
    duration: float,
    config: DirectorConfig,
    model_size: str = "medium",
) -> Transcript:
    """Fallback local (ideal para GPU T4 no Google Colab) usando faster-whisper."""
    from faster_whisper import WhisperModel

    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
    except Exception:
        device = "cpu"
        compute_type = "int8"

    lang_short = config.language.split("-")[0] if config.language else None
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, info = model.transcribe(
        str(audio_path),
        language=lang_short,
        word_timestamps=True,
        vad_filter=True,
    )

    words: list[WordTimestamp] = []
    texts: list[str] = []
    for seg in segments:
        texts.append(seg.text.strip())
        for w in seg.words or []:
            tok = (w.word or "").strip()
            if not tok:
                continue
            words.append(
                WordTimestamp(
                    word=tok,
                    start=max(0.0, float(w.start)),
                    end=max(float(w.start) + 0.03, float(w.end)),
                    confidence=float(getattr(w, "probability", 1.0) or 1.0),
                )
            )

    return Transcript(
        full_text=" ".join(texts).strip(),
        language=getattr(info, "language", config.language) or config.language,
        duration=duration,
        words=words,
        backend=f"faster-whisper-{model_size}-{device}",
    )


def transcribe_video(
    video_path: Path,
    work_dir: Path,
    config: DirectorConfig,
) -> Transcript:
    """Extrai o áudio do vídeo cru e gera a transcrição palavra-por-palavra."""
    info = probe_media_info(video_path)
    if not info["has_audio"]:
        raise ValueError(f"O vídeo {video_path.name} não possui faixa de áudio.")

    audio_path = extract_audio_mp3(video_path, work_dir / f"{video_path.stem}_audio.mp3")
    duration = float(info["duration"])

    if config.transcribe_backend == "faster-whisper":
        return transcribe_with_faster_whisper(audio_path, duration, config)

    if config.transcribe_backend == "gemini":
        return transcribe_with_gemini(audio_path, duration, config)

    # Modo "auto": tenta Gemini Transcribe 1 primeiro (ultra-rápido, sem download de pesos),
    # e faz fallback automático para faster-whisper se disponível.
    try:
        return transcribe_with_gemini(audio_path, duration, config)
    except Exception as exc:
        try:
            return transcribe_with_faster_whisper(audio_path, duration, config)
        except Exception:
            raise RuntimeError(
                f"Falha na transcrição com Gemini Transcribe 1 ({exc}) "
                "e faster-whisper não está instalado como fallback."
            ) from exc
