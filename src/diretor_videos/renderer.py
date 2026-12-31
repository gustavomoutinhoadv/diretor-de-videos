"""Motor de renderização FFmpeg com sincronia labial exata (CFR + PCM), correção de olhar, auto-ducking e SFX."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .config import DirectorConfig
from .director import TimelineMapper
from .eye_contact import EyeContactStats, apply_eye_contact
from .models import EditPlan, KeepSegment, ZoomEvent
from .music import generate_sfx_assets
from .reframer import CropBox, ReframePlan
from .styles import StyleSpec, get_style_spec


@dataclass(frozen=True)
class RenderSlice:
    """Sub-trecho alinhado a múltiplos exatos de frame com seu próprio recorte 9:16."""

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
    fps: int = 30,
) -> list[RenderSlice]:
    """Divide segmentos mantidos onde entram/saem punch-in zooms, travando tudo em frames exatos."""
    slices: list[RenderSlice] = []
    sorted_zooms = sorted(zoom_events, key=lambda z: z.start)

    for seg in sorted(keep_segments, key=lambda s: s.start):
        boundaries = {int(round(seg.start * fps)), int(round(seg.end * fps))}
        for z in sorted_zooms:
            z_sf = int(round(z.start * fps))
            z_ef = int(round(z.end * fps))
            seg_sf = int(round(seg.start * fps))
            seg_ef = int(round(seg.end * fps))
            if seg_sf < z_sf < seg_ef:
                boundaries.add(z_sf)
            if seg_sf < z_ef < seg_ef:
                boundaries.add(z_ef)

        frame_pts = sorted(boundaries)
        for fa, fb in zip(frame_pts, frame_pts[1:]):
            if fb - fa < 2:
                continue
            a = fa / float(fps)
            b = fb / float(fps)
            mid = (a + b) / 2.0
            zoom_scale = 1.0
            for z in sorted_zooms:
                if z.start <= mid <= z.end:
                    zoom_scale = z.scale
                    break
            crop = reframe.base_crop if zoom_scale <= 1.001 else reframe.crop_for_zoom(zoom_scale)
            slices.append(RenderSlice(start=a, end=b, zoom_scale=zoom_scale, crop=crop))

    return slices


def collect_sfx_cues(
    plan: EditPlan,
    mapper: TimelineMapper,
    style: StyleSpec,
    max_cues: int = 8,
) -> list[tuple[str, float]]:
    """Coleta instantes (no tempo editado) para micro-efeitos sonoros sutis (whoosh/pop)."""
    if not style.use_sfx:
        return []

    cues: list[tuple[str, float]] = []
    if style.use_headline_hook and plan.headline_hook and mapper.total_duration >= 1.5:
        cues.append(("whoosh", 0.06))

    for z in plan.zoom_events:
        mapped = mapper.map_time(z.start)
        if mapped is not None and 0.4 <= mapped <= max(0.4, mapper.total_duration - 0.5):
            cues.append(("whoosh", mapped))

    if style.use_callout_cards:
        for card in plan.callout_cards:
            intervals = mapper.map_interval(card.start, card.end)
            if not intervals:
                continue
            cs = intervals[0][0]
            if style.use_headline_hook and plan.headline_hook and cs < 3.5:
                cs = 3.5
            if cs < mapper.total_duration - 0.5:
                cues.append(("pop", cs))

    cues.sort(key=lambda item: item[1])
    filtered: list[tuple[str, float]] = []
    for kind, t in cues:
        if filtered and (t - filtered[-1][1]) < 1.4:
            continue
        filtered.append((kind, round(t, 3)))
        if len(filtered) >= max_cues:
            break
    return filtered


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
            return [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p1",
                "-rc",
                "vbr",
                "-cq",
                "17",
                "-b:v",
                "10M",
                "-maxrate",
                "14M",
                "-g",
                "30",
            ]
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
        return ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "15", "-g", "30"]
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


def _normalize_to_cfr_pcm(
    local_input: Path,
    cfr_output: Path,
    fps: int,
    use_nvenc: bool,
) -> Path:
    """Estágio 0: converte vídeo VFR de celular para CFR exato + áudio PCM sem atraso AAC."""
    cmd = [
        "ffmpeg",
        "-y",
        "-nostats",
        "-loglevel",
        "error",
        "-i",
        str(local_input),
        "-vf",
        f"fps={fps},format=yuv420p",
        "-fps_mode",
        "cfr",
        "-af",
        "aresample=async=1:first_pts=0",
        *_codec_args(use_nvenc, intermediate=True),
        "-c:a",
        "pcm_s16le",
        "-ar",
        "48000",
        "-ac",
        "2",
        str(cfr_output),
    ]
    _run_ffmpeg(cmd, "normalização CFR+PCM")
    return cfr_output


def _render_single_slice(
    cfr_source: Path,
    sl: RenderSlice,
    slice_output: Path,
    style: StyleSpec,
    config: DirectorConfig,
    use_nvenc: bool,
) -> Path:
    """Extrai 1 trecho com seek preciso em 2 passos e áudio PCM travado exatamente na duração do vídeo."""
    c = sl.crop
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

    exact_dur = sl.duration
    fade_d = min(0.010, max(0.003, exact_dur / 8.0))
    fade_out_st = max(0.0, exact_dur - fade_d)
    # Com -ss antes de -i na fonte CFR+PCM, o stream entra em 0.0s exato: travamos vídeo e áudio idênticos
    af_chain = [
        "asetpts=PTS-STARTPTS",
        f"apad=whole_dur={exact_dur:.6f}",
        f"atrim=0:{exact_dur:.6f}",
        "asetpts=PTS-STARTPTS",
        f"afade=t=in:st=0:d={fade_d:.4f}",
        f"afade=t=out:st={fade_out_st:.6f}:d={fade_d:.4f}",
    ]

    cmd = [
        "ffmpeg",
        "-y",
        "-nostats",
        "-loglevel",
        "error",
        "-ss",
        f"{sl.start:.6f}",
        "-i",
        str(cfr_source),
        "-t",
        f"{exact_dur:.6f}",
        "-vf",
        ",".join(vf_chain),
        "-fps_mode",
        "cfr",
        "-af",
        ",".join(af_chain),
        *_codec_args(use_nvenc, intermediate=True),
        "-c:a",
        "pcm_s16le",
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
    music_track: Optional[Path] = None,
) -> tuple[Path, EyeContactStats]:
    """Renderiza em CFR+PCM (0ms deriva labial), aplica correção de olhar, trilha auto-ducking e SFX."""
    style: StyleSpec = get_style_spec(plan.chosen_style)
    slices = build_render_slices(
        plan.keep_segments,
        plan.zoom_events,
        reframe,
        fps=config.output_fps,
    )
    if not slices:
        raise ValueError("Nenhum segmento válido para renderizar no EditPlan.")

    output_video.parent.mkdir(parents=True, exist_ok=True)
    use_nvenc = config.prefer_nvenc and has_nvenc_support()
    mapper = TimelineMapper(plan.keep_segments)
    total_dur = max(0.5, sum(sl.duration for sl in slices))

    with tempfile.TemporaryDirectory(prefix="diretor_render_") as tmp_name:
        tmp_dir = Path(tmp_name)

        # Copia o vídeo cru para o SSD local se vier do Google Drive
        local_input = input_video
        if "/drive/" in str(input_video).lower():
            local_input = tmp_dir / f"source{input_video.suffix}"
            shutil.copy2(input_video, local_input)

        # Estágio 0: normaliza VFR de celular -> CFR exato + áudio PCM (elimina dessincronia labial!)
        cfr_source = _normalize_to_cfr_pcm(
            local_input=local_input,
            cfr_output=tmp_dir / "cfr_source.mkv",
            fps=config.output_fps,
            use_nvenc=use_nvenc,
        )

        # Estágio 1: corta cada trecho alinhado a frames exatos em .mkv com áudio PCM (zero atraso AAC)
        slice_files: list[Path] = []
        for idx, sl in enumerate(slices):
            clip_path = tmp_dir / f"slice_{idx:03d}.mkv"
            _render_single_slice(
                cfr_source=cfr_source,
                sl=sl,
                slice_output=clip_path,
                style=style,
                config=config,
                use_nvenc=use_nvenc,
            )
            slice_files.append(clip_path)

        concat_list = tmp_dir / "concat_list.txt"
        concat_lines = [
            f"file '{str(p.resolve()).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
            for p in slice_files
        ]
        concat_list.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

        # Junta os trechos PCM em um único arquivo intermediário (stream copy instantâneo, 0 deriva)
        joined_mkv = tmp_dir / "joined_pcm.mkv"
        _run_ffmpeg(
            [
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
                "-c",
                "copy",
                str(joined_mkv),
            ],
            "concatenação PCM",
        )

        # Estágio 1.5: correção opcional de olhar para a câmera (antes das legendas, preservando áudio PCM)
        stage2_input = joined_mkv
        cache_dir = config.trends_cache_path.parent if config.trends_cache_path else None
        eye_stats = EyeContactStats(
            applied=False,
            backend="off",
            frames_processed=0,
            frames_corrected=0,
            avg_shift_px=0.0,
            note="Correção de olhar desativada.",
        )
        if config.eye_contact_mode != "off" and config.eye_contact_strength > 0.01:
            gaze_mkv = tmp_dir / "gaze_corrected.mkv"
            eye_stats = apply_eye_contact(
                input_video=joined_mkv,
                output_video=gaze_mkv,
                mode=config.eye_contact_mode,
                strength=config.eye_contact_strength,
                nvidia_api_key=config.nvidia_api_key,
                cache_dir=cache_dir,
                use_nvenc=use_nvenc,
            )
            if eye_stats.applied and gaze_mkv.exists():
                stage2_input = gaze_mkv

        # Copia .ass para o SSD local
        local_ass = tmp_dir / "captions.ass"
        shutil.copy2(subtitle_ass_path, local_ass)
        ass_escaped = _escape_ffmpeg_filter_path(local_ass)
        ass_filter = f"ass='{ass_escaped}'"
        if config.fonts_dir and config.fonts_dir.exists():
            fonts_escaped = _escape_ffmpeg_filter_path(config.fonts_dir)
            ass_filter += f":fontsdir='{fonts_escaped}'"

        # Estágio 2: queima legendas + mixa trilha (sidechain auto-ducking) + SFX + 1 único encode AAC
        extra_inputs: list[str] = []
        filter_parts: list[str] = [f"[0:v]{ass_filter},format=yuv420p[vout]"]

        voice_chain = ["highpass=f=80"]
        if style.audio_denoise:
            voice_chain.append("afftdn=nf=-25")
        voice_chain.append("aformat=sample_rates=48000:channel_layouts=stereo")

        has_music = bool(config.enable_music and music_track and music_track.exists())
        sfx_cues = (
            collect_sfx_cues(plan, mapper, style)
            if (config.enable_sfx and style.use_sfx)
            else []
        )

        input_idx = 1
        mix_labels: list[str] = []

        if has_music:
            local_music = tmp_dir / f"music{music_track.suffix}"
            shutil.copy2(music_track, local_music)
            music_idx = input_idx
            input_idx += 1
            extra_inputs.extend(["-stream_loop", "-1", "-i", str(local_music)])

            filter_parts.append(f"[0:a]{','.join(voice_chain)},asplit=2[voice_mix][voice_sc]")

            music_db = min(-16.0, max(-34.0, float(config.music_volume_db)))
            fade_out_d = min(1.2, total_dur * 0.25)
            fade_out_st = max(0.0, total_dur - fade_out_d)
            filter_parts.append(
                f"[{music_idx}:a]atrim=0:{total_dur:.6f},asetpts=PTS-STARTPTS,"
                f"aformat=sample_rates=48000:channel_layouts=stereo,"
                f"volume={music_db:.1f}dB,"
                f"afade=t=in:st=0:d=0.5,"
                f"afade=t=out:st={fade_out_st:.6f}:d={fade_out_d:.4f}[music_pre]"
            )
            filter_parts.append(
                "[music_pre][voice_sc]sidechaincompress="
                "threshold=0.02:ratio=6:attack=35:release=350[music_ducked]"
            )
            mix_labels.extend(["[voice_mix]", "[music_ducked]"])
        else:
            filter_parts.append(f"[0:a]{','.join(voice_chain)}[voice_mix]")
            mix_labels.append("[voice_mix]")

        if sfx_cues:
            sfx_files = generate_sfx_assets(tmp_dir)
            for cue_i, (kind, t_sec) in enumerate(sfx_cues):
                sfx_path = sfx_files[kind]
                sfx_in = input_idx
                input_idx += 1
                extra_inputs.extend(["-i", str(sfx_path)])
                delay_ms = max(0, int(round(t_sec * 1000)))
                sfx_vol = "-19dB" if kind == "whoosh" else "-17dB"
                lbl = f"[sfx_{cue_i}]"
                filter_parts.append(
                    f"[{sfx_in}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                    f"volume={sfx_vol},adelay={delay_ms}|{delay_ms},apad=whole_dur={total_dur:.6f},"
                    f"atrim=0:{total_dur:.6f}{lbl}"
                )
                mix_labels.append(lbl)

        if len(mix_labels) > 1:
            filter_parts.append(
                f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0,"
                f"loudnorm=I={config.target_lufs:.1f}:TP=-1.5:LRA=11[aout]"
            )
        else:
            filter_parts.append(
                f"[voice_mix]loudnorm=I={config.target_lufs:.1f}:TP=-1.5:LRA=11[aout]"
            )

        filter_script = tmp_dir / "stage2_filter.txt"
        filter_script.write_text(";\n".join(filter_parts), encoding="utf-8")

        local_output = tmp_dir / "final_output.mp4"
        final_cmd = [
            "ffmpeg",
            "-y",
            "-nostats",
            "-loglevel",
            "error",
            "-i",
            str(stage2_input),
            *extra_inputs,
            "-filter_complex_script",
            str(filter_script),
            "-map",
            "[vout]",
            "-map",
            "[aout]",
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

        shutil.copy2(local_output, output_video)

    return output_video, eye_stats
