"""Motor de renderização FFmpeg: cortes limpos, enquadramento 9:16, punch-in zoom, voz -14 LUFS e legendas."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .config import DirectorConfig
from .models import EditPlan, KeepSegment, ZoomEvent
from .reframer import CropBox, ReframePlan
from .styles import StyleSpec, get_style_spec


@dataclass(frozen=True)
class RenderSlice:
    """Sub-trecho do vídeo cru com seu próprio recorte 9:16 (normal 1.0x ou punch-in zoom)."""

    start: float
    end: float
    zoom_scale: float
    crop: CropBox

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def build_render_slices(
    keep_segments: list[KeepSegment],
    zoom_events: list[ZoomEvent],
    reframe: ReframePlan,
) -> list[RenderSlice]:
    """Divide segmentos mantidos onde entram/saem punch-in zooms, ancorando o crop no rosto."""
    slices: list[RenderSlice] = []
    sorted_zooms = sorted(zoom_events, key=lambda z: z.start)

    for seg in sorted(keep_segments, key=lambda s: s.start):
        boundaries = {round(seg.start, 3), round(seg.end, 3)}
        for z in sorted_zooms:
            if seg.start < z.start < seg.end:
                boundaries.add(round(z.start, 3))
            if seg.start < z.end < seg.end:
                boundaries.add(round(z.end, 3))

        pts = sorted(boundaries)
        for a, b in zip(pts, pts[1:]):
            if b - a < 0.04:
                continue
            mid = (a + b) / 2.0
            zoom_scale = 1.0
            for z in sorted_zooms:
                if z.start <= mid <= z.end:
                    zoom_scale = z.scale
                    break
            crop = reframe.base_crop if zoom_scale <= 1.001 else reframe.crop_for_zoom(zoom_scale)
            slices.append(RenderSlice(start=a, end=b, zoom_scale=zoom_scale, crop=crop))

    return slices


def has_nvenc_support() -> bool:
    """Detecta se a máquina (ex.: Google Colab GPU T4) suporta encoding rápido h264_nvenc."""
    try:
        res = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if "h264_nvenc" not in res.stdout:
            return False
        # Testa rapidamente se o driver NVIDIA realmente inicializa o NVENC
        probe = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=128x128:d=0.1",
                "-c:v",
                "h264_nvenc",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return probe.returncode == 0
    except Exception:
        return False


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escapa caminho de arquivo para o filtro `ass=` do FFmpeg."""
    s = str(path.resolve())
    return s.replace("\\", "/").replace(":", r"\:").replace("'", r"\'")


def render_edited_video(
    input_video: Path,
    subtitle_ass_path: Path,
    output_video: Path,
    plan: EditPlan,
    reframe: ReframePlan,
    config: DirectorConfig,
) -> Path:
    """Executa o render completo 1080x1920 via FFmpeg com todos os filtros do estilo escolhido."""
    style: StyleSpec = get_style_spec(plan.chosen_style)
    slices = build_render_slices(plan.keep_segments, plan.zoom_events, reframe)
    if not slices:
        raise ValueError("Nenhum segmento válido para renderizar no EditPlan.")

    output_video.parent.mkdir(parents=True, exist_ok=True)
    filter_parts: list[str] = []
    concat_inputs: list[str] = []

    out_w = config.output_width
    out_h = config.output_height
    out_fps = config.output_fps

    for i, sl in enumerate(slices):
        c = sl.crop
        v_chain = [
            f"trim=start={sl.start:.3f}:end={sl.end:.3f}",
            "setpts=PTS-STARTPTS",
            f"crop={c.w}:{c.h}:{c.x}:{c.y}",
            f"scale={out_w}:{out_h}:flags=lanczos",
            "setsar=1",
            f"fps={out_fps}",
        ]
        if style.color_filter:
            v_chain.append(style.color_filter)
        filter_parts.append(f"[0:v]{','.join(v_chain)}[v{i}]")

        # Micro-fade de 12ms nas emendas para evitar estalos/cliques nos jump-cuts
        fade_d = min(0.012, max(0.004, sl.duration / 6.0))
        fade_out_st = max(0.0, sl.duration - fade_d)
        a_chain = [
            f"atrim=start={sl.start:.3f}:end={sl.end:.3f}",
            "asetpts=PTS-STARTPTS",
            f"afade=t=in:st=0:d={fade_d:.3f}",
            f"afade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f}",
        ]
        filter_parts.append(f"[0:a]{','.join(a_chain)}[a{i}]")
        concat_inputs.append(f"[v{i}][a{i}]")

    n = len(slices)
    filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=1[vcat][acat]")

    # Queima legendas .ASS (com suporte opcional a fontsdir para Google Fonts no Colab)
    ass_escaped = _escape_ffmpeg_filter_path(subtitle_ass_path)
    ass_filter = f"ass='{ass_escaped}'"
    if config.fonts_dir and config.fonts_dir.exists():
        fonts_escaped = _escape_ffmpeg_filter_path(config.fonts_dir)
        ass_filter += f":fontsdir='{fonts_escaped}'"
    filter_parts.append(f"[vcat]{ass_filter},format=yuv420p[vout]")

    # Cadeia de voz limpa para redes sociais: filtro grave + denoise suave + loudnorm -14 LUFS
    audio_post = ["highpass=f=80"]
    if style.audio_denoise:
        audio_post.append("afftdn=nf=-25")
    audio_post.append(f"loudnorm=I={config.target_lufs:.1f}:TP=-1.5:LRA=11")
    filter_parts.append(f"[acat]{','.join(audio_post)}[aout]")

    filter_complex = ";\n".join(filter_parts)

    # Salva filter_complex em arquivo temporário (evita limite de tamanho de linha de comando em vídeos longos)
    filter_script_path = subtitle_ass_path.with_suffix(".ffmpeg_filter.txt")
    filter_script_path.write_text(filter_complex, encoding="utf-8")

    use_nvenc = config.prefer_nvenc and has_nvenc_support()
    if use_nvenc:
        video_codec_args = [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p4",
            "-cq",
            "20",
            "-b:v",
            "8M",
            "-maxrate",
            "12M",
            "-bufsize",
            "16M",
        ]
    else:
        video_codec_args = [
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-profile:v",
            "high",
            "-level",
            "4.2",
        ]

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_video),
        "-filter_complex_script",
        str(filter_script_path),
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        *video_codec_args,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        str(output_video),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Erro no FFmpeg ao renderizar {output_video.name}:\n{result.stderr[-2000:]}"
        )

    if not config.keep_temp_files:
        try:
            filter_script_path.unlink(missing_ok=True)
        except Exception:
            pass

    return output_video
