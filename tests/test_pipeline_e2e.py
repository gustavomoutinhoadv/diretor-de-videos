"""Teste ponta a ponta REAL com FFmpeg renderizando vídeo 9:16 nos 4 estilos + lote."""

import subprocess
from pathlib import Path

import pytest

from diretor_videos import DirectorConfig, Transcript, VideoDirectorPipeline, WordTimestamp
from diretor_videos.models import CalloutCard, EditPlan, KeepSegment, ZoomEvent
from diretor_videos.styles import STYLE_CATALOG
from diretor_videos.transcriber import probe_media_info
from diretor_videos.trends import get_baseline_trends


def _create_synthetic_talking_head_video(path: Path, duration: float = 6.0) -> Path:
    """Cria um vídeo 16:9 sintético (1280x720) com áudio audível via FFmpeg para teste real."""
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=1280x720:rate=30:duration={duration}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=48000:duration={duration}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(path),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return path


def _mock_transcript(duration: float = 6.0) -> Transcript:
    # Simula 1º trecho (0.4s-2.2s), pausa morta de 1.6s (2.2s-3.8s), 2º trecho (3.8s-5.4s)
    words = [
        WordTimestamp(word="Atenção:", start=0.45, end=0.85),
        WordTimestamp(word="essa", start=0.88, end=1.10),
        WordTimestamp(word="nova", start=1.12, end=1.40),
        WordTimestamp(word="regra", start=1.42, end=1.80),
        WordTimestamp(word="mudou.", start=1.82, end=2.15),
        # pausa de 1.65s -> deve ser removida
        WordTimestamp(word="Veja", start=3.80, end=4.10),
        WordTimestamp(word="o", start=4.12, end=4.22),
        WordTimestamp(word="impacto", start=4.24, end=4.75),
        WordTimestamp(word="agora.", start=4.77, end=5.30),
    ]
    return Transcript(
        full_text="Atenção: essa nova regra mudou. Veja o impacto agora.",
        language="pt-BR",
        duration=duration,
        words=words,
        backend="synthetic_test",
    )


@pytest.mark.parametrize("style_id", list(STYLE_CATALOG.keys()))
def test_end_to_end_render_each_style(tmp_path, style_id):
    raw_video = _create_synthetic_talking_head_video(tmp_path / "cru.mp4", duration=6.0)
    out_dir = tmp_path / f"out_{style_id}"
    transcript = _mock_transcript(6.0)

    cfg = DirectorConfig(
        gemini_api_key=None,
        enable_live_trends=False,
        forced_style=style_id,
        prefer_nvenc=False,
        face_sample_fps=1.0,
    )
    pipeline = VideoDirectorPipeline(cfg)

    # Injeta um plano com zoom + callout para exercitar todos os ramos do FFmpeg
    plan = EditPlan(
        chosen_style=style_id,
        style_rationale=f"Teste completo do estilo {style_id}.",
        content_category="noticia_analise",
        headline_hook="NOVA REGRA MUDOU TUDO",
        keep_segments=[
            KeepSegment(start=0.40, end=2.20, reason="gancho"),
            KeepSegment(start=3.75, end=5.35, reason="impacto"),
        ],
        zoom_events=[ZoomEvent(start=3.80, end=5.20, scale=1.12, reason="enfase")]
        if style_id != "nativo_facetime"
        else [],
        emphasis_words=["nova", "regra", "impacto"],
        callout_cards=[
            CalloutCard(start=3.80, end=5.20, text="Impacto imediato", badge="DADO")
        ],
    )

    res = pipeline.process_video(
        input_video=raw_video,
        output_dir=out_dir,
        trends=get_baseline_trends(),
        transcript=transcript,
        plan=plan,
    )

    out_mp4 = Path(res.output_video)
    assert out_mp4.exists()
    assert Path(res.subtitle_path).exists()
    assert Path(res.plan_path).exists()
    assert Path(res.report_path).exists()
    assert res.qc.passed is True

    info = probe_media_info(out_mp4)
    assert info["width"] == 1080
    assert info["height"] == 1920
    assert info["has_audio"] is True
    # Vídeo original tinha 6.0s; mantivemos 1.8s + 1.6s = ~3.4s (pausa morta removida!)
    assert 3.0 <= info["duration"] <= 3.8
    assert res.qc.time_saved_seconds >= 2.0


def test_end_to_end_many_cuts_and_rotated_phone_video(tmp_path):
    """Simula vídeo vertical de celular (rotacionado 90°) com 6 cortes seguidos."""
    raw_video = tmp_path / "android_rotated.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=1280x720:rate=30:duration=12",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=12",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-metadata:s:v:0",
        "rotate=90",
        str(raw_video),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)

    segs = [
        KeepSegment(start=0.2, end=1.4),
        KeepSegment(start=2.0, end=3.2),
        KeepSegment(start=4.0, end=5.1),
        KeepSegment(start=6.0, end=7.3),
        KeepSegment(start=8.2, end=9.4),
        KeepSegment(start=10.1, end=11.5),
    ]
    words = [
        WordTimestamp(word=f"Palavra{i}", start=s.start + 0.1, end=s.end - 0.1)
        for i, s in enumerate(segs, start=1)
    ]
    transcript = Transcript(
        full_text=" ".join(w.word for w in words),
        duration=12.0,
        words=words,
        backend="synthetic_test",
    )
    plan = EditPlan(
        chosen_style="nativo_facetime",
        style_rationale="Teste multi-cortes em vídeo vertical de celular.",
        content_category="opiniao",
        keep_segments=segs,
        emphasis_words=["palavra1"],
    )
    cfg = DirectorConfig(
        gemini_api_key=None,
        enable_live_trends=False,
        prefer_nvenc=False,
        face_sample_fps=1.0,
    )
    res = VideoDirectorPipeline(cfg).process_video(
        input_video=raw_video,
        output_dir=tmp_path / "out_phone",
        trends=get_baseline_trends(),
        transcript=transcript,
        plan=plan,
    )
    assert res.qc.passed is True
    assert res.qc.width == 1080
    assert res.qc.height == 1920
    assert 6.5 <= res.qc.final_duration <= 8.5


def test_end_to_end_clean_editorial_with_royalty_free_music_and_sfx(tmp_path):
    """Testa geração automática da pasta 04_Trilhas (CC0), auto-ducking, SFX e Clean Editorial."""
    raw_video = _create_synthetic_talking_head_video(tmp_path / "cru_editorial.mp4", duration=8.0)
    music_dir = tmp_path / "04_Trilhas"
    out_dir = tmp_path / "02_Prontos"

    words = [
        WordTimestamp(word=f"Ponto{i}", start=0.3 + i * 0.45, end=0.68 + i * 0.45)
        for i in range(15)
    ]
    transcript = Transcript(
        full_text="Primeiro ponto dessa estratégia editorial com movimentos frequentes.",
        language="pt-BR",
        duration=8.0,
        words=words,
        backend="synthetic_test",
    )

    cfg = DirectorConfig(
        gemini_api_key=None,
        enable_live_trends=False,
        editing_preference="produzido",
        motion_intensity="alto",
        music_dir=music_dir,
        enable_music=True,
        auto_populate_music=True,
        music_volume_db=-24.0,
        enable_sfx=True,
        prefer_nvenc=False,
        face_sample_fps=1.0,
    )

    res = VideoDirectorPipeline(cfg).process_video(
        input_video=raw_video,
        output_dir=out_dir,
        trends=get_baseline_trends(),
        transcript=transcript,
    )

    # Pasta 04_Trilhas foi populada automaticamente com as 4 trilhas CC0 + LEIA-ME
    assert (music_dir / "LEIA-ME_TRILHAS.txt").exists()
    mp3s = list(music_dir.glob("*.mp3"))
    assert len(mp3s) == 4

    assert res.chosen_style == "clean_editorial"
    assert res.music_track_used == "01_clean_editorial_pad.mp3"
    assert res.qc.passed is True
    sync_check = next(c for c in res.qc.checks if c.check == "Sincronia_Audio_Video")
    assert sync_check.passed is True
    assert Path(res.output_video).exists()
    report_text = Path(res.report_path).read_text(encoding="utf-8")
    assert "01_clean_editorial_pad.mp3" in report_text
    assert "Olhar na câmera" in report_text


def test_end_to_end_ten_cuts_zero_av_drift(tmp_path):
    """Garante sincronia áudio/vídeo (< 80ms) mesmo com 10 cortes seguidos."""
    raw_video = _create_synthetic_talking_head_video(tmp_path / "ten_cuts.mp4", duration=15.0)
    segs = [KeepSegment(start=i * 1.4 + 0.13, end=i * 1.4 + 1.07) for i in range(10)]
    words = [
        WordTimestamp(word=f"Fala{i}", start=s.start + 0.05, end=s.end - 0.05)
        for i, s in enumerate(segs, start=1)
    ]
    transcript = Transcript(
        full_text=" ".join(w.word for w in words),
        duration=15.0,
        words=words,
        backend="synthetic_test",
    )
    plan = EditPlan(
        chosen_style="clean_editorial",
        style_rationale="Teste de estresse de sincronia labial em 10 cortes.",
        content_category="teste",
        keep_segments=segs,
        zoom_events=[
            ZoomEvent(start=segs[2].start, end=segs[2].end, scale=1.10),
            ZoomEvent(start=segs[6].start, end=segs[6].end, scale=1.12),
        ],
    )
    cfg = DirectorConfig(
        gemini_api_key=None,
        enable_live_trends=False,
        enable_music=False,
        enable_sfx=True,
        eye_contact_mode="off",
        prefer_nvenc=False,
        face_sample_fps=1.0,
    )
    res = VideoDirectorPipeline(cfg).process_video(
        input_video=raw_video,
        output_dir=tmp_path / "out_10cuts",
        trends=get_baseline_trends(),
        transcript=transcript,
        plan=plan,
    )
    assert res.qc.passed is True
    info = probe_media_info(Path(res.output_video))
    av_diff = abs(info["video_duration"] - info["audio_duration"])
    assert av_diff <= 0.08, f"Deriva A/V excessiva após 10 cortes: {av_diff:.4f}s"



