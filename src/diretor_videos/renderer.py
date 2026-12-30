"""Motor de renderização FFmpeg em 2 estágios (baixo uso de RAM, alta velocidade, NVENC e voz -14 LUFS)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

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


def _extract_ffmpeg_error(stderr: str, returncode: int) -> str:
    """Remove linhas de progresso (`frame=...`) para mostrar a causa real do erro do FFmpeg."""
    useful = [
        line.strip()
        for line in stderr.replace("\r", "\n").splitlines()
        if line.strip() and not line.strip().startswith(("frame=", "size="))
    ]
    tail = "\n".join(useful[-25:]) if useful else stderr[-1500:]
    if returncode == -9:
        tail = "Processo encerrado por falta de memória (SIGKILL / OOM).\n" + tail
    return f"exit={returncode}\n{tail}"


def _run_ffmpeg(cmd: list[str], step_label: str) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Erro no FFmpeg ({step_label}):\n{_extract_ffmpeg_error(res.stderr, res.returncode)}"
        )


def _codec_args(use_nvenc: bool, intermediate: bool = False) -> list[str]:
    if use_nvenc:
        if intermediate:
            return ["-c:v", "h264_nvenc", "-preset", "p1", "-rc", "vbr", "-cq", "18", "-b:v", "8M", "-maxrate", "12M"]
        return [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p4",
            "-rc",
            "vbr",
            "-cq",
            "21",
            "-b:v",
            "6M",
            "-maxrate",
            "9M",
            "-bufsize",
            "12M",
        ]
    if intermediate:
        return ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "16"]
    return [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-maxrate",
        "8M",
        "-bufsize",
        "12M",
        "-profile:v",
        "high",
        "-level",
        "4.2",
    ]


def _render_single_slice(
    local_input: Path,
    sl: RenderSlice,
    slice_output: Path,
    style: StyleSpec,
    config: DirectorConfig,
    use_nvenc: bool,
) -> Path:
    """Extrai e enquadra 1 trecho com seek rápido (-ss antes de -i), usando RAM constante."""
    c = sl.crop
    # Expressão segura de crop: nunca estoura limites mesmo em vídeos de celular com rotação incomum
    crop_expr = (
        f"crop=w='min(iw,{c.w})':h='min(ih,{c.h})'"
        f":x='min(max(0,{c.x}),iw-min(iw,{c.w}))'"
        f":y='min(max(0,{c.y}),ih-min(ih,{c.h}))'"
    )
    vf_chain = [
        crop_expr,
        f"scale={config.output_width}:{config.output_height}:flags=lanczos",
        "setsar=1",
        f"fps={config.output_fps}",
        "format=yuv420p",
    ]
    if style.color_filter:
        vf_chain.append(style.color_filter)

    fade_d = min(0.012, max(0.004, sl.duration / 6.0))
    fade_out_st = max(0.0, sl.duration - fade_d)
    af_chain = [
        f"afade=t=in:st=0:d={fade_d:.3f}",
        f"afade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f}",
    ]

    cmd = [
        "ffmpeg",
        "-y",
        "-nostats",
        "-loglevel",
        "error",
        "-ss",
        f"{sl.start:.3f}",
        "-t",
        f"{sl.duration:.3f}",
        "-i",
        str(local_input),
        "-vf",
        ",".join(vf_chain),
        "-af",
        ",".join(af_chain),
        *_codec_args(use_nvenc, intermediate=True),
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-ac",
        "2",
        str(slice_output),
    ]
    _run_ffmpeg(cmd, f"corte {slice_output.name}")
    return slice_output


def render_edited_video(
    input_video: Path,
    subtitle_ass_path: Path,
    output_video: Path,
    plan: EditPlan,
    reframe: ReframePlan,
    config: DirectorConfig,
) -> Path:
    """Executa o render 1080x1920 em 2 estágios (sem estouro de RAM e ~15x mais rápido no Colab)."""
    style: StyleSpec = get_style_spec(plan.chosen_style)
    slices = build_render_slices(plan.keep_segments, plan.zoom_events, reframe)
    if not slices:
        raise ValueError("Nenhum segmento válido para renderizar no EditPlan.")

    output_video.parent.mkdir(parents=True, exist_ok=True)
    use_nvenc = config.prefer_nvenc and has_nvenc_support()

    with tempfile.TemporaryDirectory(prefix="diretor_render_") as tmp_name:
        tmp_dir = Path(tmp_name)

        # Copia o vídeo cru para o SSD local se vier do Google Drive (seeks no Drive FUSE são lentos)
        local_input = input_video
        if "/drive/" in str(input_video).lower():
            local_input = tmp_dir / f"source{input_video.suffix}"
            shutil.copy2(input_video, local_input)

        # Estágio 1: renderiza cada corte separadamente (RAM constante ~200 MB, seek instantâneo)
        slice_files: list[Path] = []
        for idx, sl in enumerate(slices):
            clip_path = tmp_dir / f"slice_{idx:03d}.mp4"
            _render_single_slice(
                local_input=local_input,
                sl=sl,
                slice_output=clip_path,
                style=style,
                config=config,
                use_nvenc=use_nvenc,
            )
            slice_files.append(clip_path)

        # Lista de concatenação para o Estágio 2
        concat_list = tmp_dir / "concat_list.txt"
        concat_lines = [
            f"file '{str(p.resolve()).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
            for p in slice_files
        ]
        concat_list.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

        # Copia o .ass para o SSD local para evitar problemas de caminho/FUSE no filtro libass
        local_ass = tmp_dir / "captions.ass"
        shutil.copy2(subtitle_ass_path, local_ass)
        ass_escaped = _escape_ffmpeg_filter_path(local_ass)
        ass_filter = f"ass='{ass_escaped}'"
        if config.fonts_dir and config.fonts_dir.exists():
            fonts_escaped = _escape_ffmpeg_filter_path(config.fonts_dir)
            ass_filter += f":fontsdir='{fonts_escaped}'"

        audio_post = ["highpass=f=80"]
        if style.audio_denoise:
            audio_post.append("afftdn=nf=-25")
        audio_post.append(f"loudnorm=I={config.target_lufs:.1f}:TP=-1.5:LRA=11")

        # Estágio 2: concatena no SSD local + queima legendas .ASS + masteriza voz -14 LUFS
        local_output = tmp_dir / "final_output.mp4"
        final_cmd = [
            "ffmpeg",
            "-y",
            "-nostats",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-vf",
            f"{ass_filter},format=yuv420p",
            "-af",
            ",".join(audio_post),
            *_codec_args(use_nvenc, intermediate=False),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-movflags",
            "+faststart",
            str(local_output),
        ]
        _run_ffmpeg(final_cmd, f"finalização {output_video.name}")

        # Copia o arquivo finalizado de uma vez para a pasta de destino (Google Drive ou local)
        shutil.copy2(local_output, output_video)

    return output_video
