"""Gestão da pasta de trilhas sem direitos autorais (04_Trilhas), geração de pacote inicial CC0 e SFX sutis."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path
from typing import Optional

import numpy as np

from .models import StyleId

SUPPORTED_AUDIO_EXTENSIONS = (".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac")

# Mapeamento padrão entre estilo e trilha CC0 embutida
STYLE_DEFAULT_TRACK: dict[StyleId, str] = {
    "clean_editorial": "01_clean_editorial_pad.mp3",
    "caption_news": "02_caption_news_pulse.mp3",
    "dinamico_retencao": "03_dinamico_groove.mp3",
    "nativo_facetime": "04_nativo_ambiente_suave.mp3",
}


def _write_stereo_wav(path: Path, left: np.ndarray, right: np.ndarray, sr: int = 44100) -> Path:
    """Normaliza com folga (-3 dBFS) e grava WAV estéreo 16-bit PCM."""
    stereo = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stereo))) if stereo.size else 1.0
    if peak > 0:
        stereo = (stereo / peak) * 0.70
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _wav_to_mp3(wav_path: Path, mp3_path: Path, lowpass_hz: int = 2400) -> Path:
    """Converte WAV para MP3 com filtro lowpass quente para nunca brigar com a voz humana."""
    cmd = [
        "ffmpeg",
        "-y",
        "-nostats",
        "-loglevel",
        "error",
        "-i",
        str(wav_path),
        "-af",
        f"lowpass=f={lowpass_hz},acompressor=threshold=-16dB:ratio=2.5:attack=20:release=250",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "128k",
        str(mp3_path),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    wav_path.unlink(missing_ok=True)
    return mp3_path


def _chord_pad(
    freqs: list[float],
    dur: float,
    sr: int,
    detune_hz: float = 0.6,
    warmth: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Sintetiza um acorde quente estilo teclado elétrico/pad com abertura estéreo suave."""
    n = int(round(dur * sr))
    t = np.linspace(0.0, dur, n, endpoint=False)
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    for idx, f in enumerate(freqs):
        # Fundamental + 2º harmônico suave (timbre Rhodes/pad acolhedor)
        l_sig = np.sin(2.0 * np.pi * (f - detune_hz * 0.5) * t) + warmth * np.sin(
            2.0 * np.pi * (2.0 * f) * t
        )
        r_sig = np.sin(2.0 * np.pi * (f + detune_hz * 0.5) * t) + warmth * np.sin(
            2.0 * np.pi * (2.0 * f) * t + 0.25
        )
        # LFO muito lento para movimento orgânico
        lfo = 0.88 + 0.12 * np.sin(2.0 * np.pi * (0.22 + idx * 0.05) * t)
        left += l_sig * lfo
        right += r_sig * lfo

    # Envelope macio sem estalos nas trocas de acorde
    atk = min(int(0.18 * sr), n // 4)
    rel = min(int(0.35 * sr), n // 3)
    env = np.ones(n, dtype=np.float64)
    if atk > 0:
        env[:atk] = np.linspace(0.0, 1.0, atk) ** 1.5
    if rel > 0:
        env[-rel:] = np.linspace(1.0, 0.0, rel) ** 1.5

    return left * env, right * env


def _add_soft_pulse(
    left: np.ndarray,
    right: np.ndarray,
    bpm: float,
    sr: int,
    kick_gain: float = 0.22,
    tick_gain: float = 0.05,
) -> None:
    """Adiciona pulso percussivo bem discreto (bumbo macio + clique suave) para ritmo editorial/news."""
    beat_samples = int(round((60.0 / bpm) * sr))
    n = len(left)

    # Bumbo abafado (pitch drop 95Hz -> 42Hz)
    k_len = min(int(0.14 * sr), beat_samples)
    kt = np.linspace(0.0, k_len / sr, k_len, endpoint=False)
    k_freq = 42.0 + 53.0 * np.exp(-kt * 28.0)
    k_phase = 2.0 * np.pi * np.cumsum(k_freq) / sr
    kick = np.sin(k_phase) * np.exp(-kt * 20.0) * kick_gain

    # Pulso suave de contratempo (tom percussivo abafado)
    t_len = min(int(0.045 * sr), beat_samples // 2)
    tt = np.linspace(0.0, t_len / sr, t_len, endpoint=False)
    tick = np.sin(2.0 * np.pi * 620.0 * tt) * np.exp(-tt * 75.0) * tick_gain

    pos = 0
    beat_idx = 0
    while pos < n:
        end_k = min(n, pos + k_len)
        if beat_idx % 2 == 0 and kick_gain > 0:
            left[pos:end_k] += kick[: end_k - pos]
            right[pos:end_k] += kick[: end_k - pos]
        off = pos + beat_samples // 2
        if off < n and tick_gain > 0:
            end_t = min(n, off + t_len)
            left[off:end_t] += tick[: end_t - off] * 0.9
            right[off:end_t] += tick[: end_t - off] * 1.1
        pos += beat_samples
        beat_idx += 1


def generate_royalty_free_track(track_filename: str, output_mp3: Path, duration_sec: float = 16.0) -> Path:
    """Gera uma trilha instrumental 100% original/CC0 (loop perfeito) pronta para voz por cima."""
    sr = 44100

    # Progressões musicais agradáveis e neutras (em Hz)
    if "caption_news" in track_filename:
        # Pulso jornalístico focado (Ré menor -> Si bemol -> Fá -> Dó)
        progression = [
            [146.83, 220.00, 261.63, 349.23],  # Dm7
            [116.54, 174.61, 220.00, 293.66],  # BbMaj7
            [174.61, 220.00, 261.63, 329.63],  # FMaj7
            [130.81, 196.00, 246.94, 293.66],  # Csus/add9
        ]
        bpm, kick_gain, tick_gain, lowpass = 104.0, 0.24, 0.06, 2200
    elif "dinamico" in track_filename:
        # Groove moderno de alta retenção (Lá menor -> Fá -> Dó -> Sol)
        progression = [
            [110.00, 164.81, 196.00, 261.63],  # Am7
            [174.61, 220.00, 261.63, 329.63],  # FMaj7
            [130.81, 196.00, 246.94, 329.63],  # CMaj7
            [196.00, 246.94, 293.66, 392.00],  # G6
        ]
        bpm, kick_gain, tick_gain, lowpass = 116.0, 0.30, 0.08, 2600
    elif "nativo" in track_filename:
        # Ambiente ultra-sutil e acolhedor (sem percussão)
        progression = [
            [130.81, 196.00, 246.94, 329.63],  # CMaj7
            [110.00, 164.81, 196.00, 246.94],  # Am9
            [174.61, 220.00, 261.63, 329.63],  # FMaj7
            [146.83, 220.00, 261.63, 329.63],  # Dm9
        ]
        bpm, kick_gain, tick_gain, lowpass = 84.0, 0.0, 0.0, 1600
    else:
        # Clean Editorial (Apple / Ali Abdaal lo-fi corporativo limpo)
        progression = [
            [130.81, 196.00, 246.94, 329.63],  # CMaj7
            [164.81, 196.00, 246.94, 293.66],  # Em7
            [110.00, 164.81, 196.00, 261.63],  # Am7
            [174.61, 220.00, 261.63, 329.63],  # FMaj7
        ]
        bpm, kick_gain, tick_gain, lowpass = 96.0, 0.16, 0.04, 2000

    bar_dur = duration_sec / len(progression)
    l_parts: list[np.ndarray] = []
    r_parts: list[np.ndarray] = []
    for chord in progression:
        l_seg, r_seg = _chord_pad(chord, dur=bar_dur, sr=sr)
        l_parts.append(l_seg)
        r_parts.append(r_seg)

    left = np.concatenate(l_parts)
    right = np.concatenate(r_parts)
    if kick_gain > 0 or tick_gain > 0:
        _add_soft_pulse(left, right, bpm=bpm, sr=sr, kick_gain=kick_gain, tick_gain=tick_gain)

    # Crossfade curto nas pontas para loop suave sem clique
    fade_n = int(0.08 * sr)
    left[:fade_n] *= np.linspace(0.0, 1.0, fade_n)
    right[:fade_n] *= np.linspace(0.0, 1.0, fade_n)
    left[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)
    right[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

    tmp_wav = output_mp3.with_suffix(".tmp.wav")
    _write_stereo_wav(tmp_wav, left, right, sr=sr)
    return _wav_to_mp3(tmp_wav, output_mp3, lowpass_hz=lowpass)


def ensure_royalty_free_music_folder(music_dir: Path) -> list[Path]:
    """Garante que a pasta 04_Trilhas exista e cria 4 trilhas CC0 iniciais se estiver vazia."""
    music_dir.mkdir(parents=True, exist_ok=True)
    readme_path = music_dir / "LEIA-ME_TRILHAS.txt"
    if not readme_path.exists():
        readme_path.write_text(
            "PASTA DE TRILHAS SONORAS SEM DIREITOS AUTORAIS (04_Trilhas)\n"
            "===========================================================\n\n"
            "- As 4 trilhas iniciais (01_ a 04_) são 100% livres de direitos autorais (CC0).\n"
            "- Você pode adicionar aqui qualquer música instrumental livre de copyright\n"
            "  (.mp3, .wav ou .m4a) — por exemplo da Biblioteca de Áudio do YouTube ou Pixabay.\n"
            "- Dica: dê nomes descritivos aos arquivos (ex.: 'editorial_calmo.mp3',\n"
            "  'noticias_impacto.mp3', 'energetico_dica.mp3') para o Gemini Diretor escolher\n"
            "  automaticamente a música que mais combina com cada vídeo!\n",
            encoding="utf-8",
        )

    existing = list_music_tracks(music_dir)
    if existing:
        return existing

    created: list[Path] = []
    for filename in STYLE_DEFAULT_TRACK.values():
        target = music_dir / filename
        generate_royalty_free_track(filename, target, duration_sec=16.0)
        created.append(target)
    return sorted(created)


def list_music_tracks(music_dir: Optional[Path]) -> list[Path]:
    """Lista arquivos de áudio disponíveis na pasta de trilhas."""
    if not music_dir or not music_dir.exists():
        return []
    return sorted(
        p
        for p in music_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
    )


def resolve_music_track(
    music_dir: Optional[Path],
    requested_name: Optional[str],
    style_id: StyleId,
) -> Optional[Path]:
    """Resolve o caminho real da trilha escolhida pelo Diretor (ou fallback pelo estilo)."""
    if not music_dir:
        return None
    tracks = list_music_tracks(music_dir)
    if not tracks:
        return None

    if requested_name:
        req = requested_name.strip().lower()
        if req in ("none", "nenhuma", "silencio", "sem_trilha"):
            return None
        for t in tracks:
            if t.name.lower() == req or t.stem.lower() == req:
                return t
        for t in tracks:
            if req in t.name.lower():
                return t

    # Fallback inteligente pelo estilo escolhido
    preferred = STYLE_DEFAULT_TRACK.get(style_id, "")
    for t in tracks:
        if t.name.lower() == preferred.lower():
            return t
    style_keywords = {
        "clean_editorial": ("editorial", "clean", "calm", "lo-fi", "lofi", "pad"),
        "caption_news": ("news", "notic", "pulse", "tensa", "dossie"),
        "dinamico_retencao": ("dinam", "groove", "energ", "upbeat", "fast"),
        "nativo_facetime": ("nativo", "ambient", "suave", "soft"),
    }
    for kw in style_keywords.get(style_id, ()):
        for t in tracks:
            if kw in t.name.lower():
                return t
    return tracks[0]


def generate_sfx_assets(work_dir: Path) -> dict[str, Path]:
    """Gera micro-efeitos sonoros sutis e limpos (whoosh e pop) 100% livres de direitos autorais."""
    sr = 44100
    sfx_dir = work_dir / "sfx"
    sfx_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # 1. Whoosh suave (0.28s): ruído filtrado com envelope em sino (transições de zoom/manchete)
    whoosh_path = sfx_dir / "whoosh_soft.wav"
    if not whoosh_path.exists():
        dur = 0.28
        n = int(dur * sr)
        t = np.linspace(0.0, dur, n, endpoint=False)
        noise = rng.normal(0.0, 1.0, n)
        # Média móvel simples para deixar o ruído macio (sem chiado agudo)
        kernel = np.ones(45) / 45.0
        smooth_noise = np.convolve(noise, kernel, mode="same")
        env = np.sin(np.pi * (t / dur)) ** 2
        sig = smooth_noise * env * 0.45
        _write_stereo_wav(whoosh_path, sig, sig * 0.95, sr=sr)

    # 2. Pop editorial suave (0.12s): entrada limpa de callout card
    pop_path = sfx_dir / "pop_soft.wav"
    if not pop_path.exists():
        dur = 0.12
        n = int(dur * sr)
        t = np.linspace(0.0, dur, n, endpoint=False)
        freq = 320.0 + 360.0 * np.exp(-t * 32.0)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        sig = np.sin(phase) * np.exp(-t * 26.0) * 0.55
        _write_stereo_wav(pop_path, sig, sig, sr=sr)

    return {"whoosh": whoosh_path, "pop": pop_path}
