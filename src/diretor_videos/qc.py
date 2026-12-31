"""Auto-auditoria de qualidade (QC) e geração de relatório do Diretor em Markdown."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Optional

from .config import OUTPUT_HEIGHT, OUTPUT_WIDTH
from .models import EditPlan, QCItem, QCReport, TrendRadar
from .reframer import ReframePlan
from .styles import get_style_spec
from .subtitles import inspect_ass_safe_zones
from .transcriber import probe_media_info


def measure_integrated_lufs(video_path: Path) -> Optional[float]:
    """Mede o volume integrado (LUFS) do vídeo final via filtro loudnorm do FFmpeg."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(video_path),
        "-af",
        "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json",
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    match = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", res.stderr, flags=re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        val = float(data["input_i"])
        if val <= -90.0:  # silêncio puro
            return None
        return round(val, 2)
    except Exception:
        return None


def run_quality_audit(
    output_video: Path,
    subtitle_ass_path: Path,
    original_duration: float,
    target_lufs: float = -14.0,
) -> QCReport:
    """Executa verificações automáticas de qualidade antes da entrega final."""
    info = probe_media_info(output_video)
    width = int(info["width"])
    height = int(info["height"])
    fps = float(info["fps"])
    final_duration = float(info["duration"])
    time_saved = round(max(0.0, original_duration - final_duration), 2)
    measured_lufs = measure_integrated_lufs(output_video) if info["has_audio"] else None

    checks: list[QCItem] = []

    # 1. Resolução vertical 9:16
    checks.append(
        QCItem(
            check="Resolucao_9x16",
            passed=(width == OUTPUT_WIDTH and height == OUTPUT_HEIGHT),
            detail=f"{width}x{height} (esperado {OUTPUT_WIDTH}x{OUTPUT_HEIGHT})",
        )
    )

    # 2. Duração válida
    checks.append(
        QCItem(
            check="Duracao_Valida",
            passed=(final_duration > 0.5),
            detail=f"{final_duration:.2f}s (economizou {time_saved:.2f}s do vídeo cru de {original_duration:.2f}s)",
        )
    )

    # 3. Áudio presente e nivelado
    audio_ok = bool(info["has_audio"])
    lufs_detail = (
        f"{measured_lufs:.1f} LUFS (alvo {target_lufs:.1f} LUFS)"
        if measured_lufs is not None
        else "áudio presente (LUFS indisponível/silêncio)"
    )
    if measured_lufs is not None and abs(measured_lufs - target_lufs) > 6.0:
        audio_ok = False
    checks.append(QCItem(check="Audio_e_Loudness", passed=audio_ok, detail=lufs_detail))

    # 4. Sincronia Áudio/Vídeo (diferença entre duração do vídeo e da faixa de áudio)
    v_dur = float(info.get("video_duration", final_duration))
    a_dur = float(info.get("audio_duration", final_duration))
    av_diff = abs(v_dur - a_dur)
    checks.append(
        QCItem(
            check="Sincronia_Audio_Video",
            passed=(av_diff <= 0.12),
            detail=f"vídeo={v_dur:.3f}s vs áudio={a_dur:.3f}s (diferença {av_diff * 1000:.0f}ms)",
        )
    )

    # 5. Safe zones das legendas (Instagram Reels + TikTok)
    safe_ok, safe_detail = inspect_ass_safe_zones(subtitle_ass_path)
    checks.append(QCItem(check="Safe_Zones_IG_TikTok", passed=safe_ok, detail=safe_detail))

    all_passed = all(c.passed for c in checks)
    return QCReport(
        passed=all_passed,
        output_path=str(output_video),
        width=width,
        height=height,
        fps=fps,
        original_duration=round(original_duration, 2),
        final_duration=round(final_duration, 2),
        time_saved_seconds=time_saved,
        measured_lufs=measured_lufs,
        checks=checks,
    )


def write_director_report(
    report_path: Path,
    input_video: Path,
    output_video: Path,
    plan: EditPlan,
    trends: TrendRadar,
    reframe: ReframePlan,
    qc: QCReport,
    music_track_name: Optional[str] = None,
    eye_contact_note: Optional[str] = None,
) -> Path:
    """Escreve relatório legível explicando todas as decisões do Diretor de Vídeos."""
    style = get_style_spec(plan.chosen_style)
    status_emoji = "APROVADO" if qc.passed else "ATENÇÃO"

    mistakes_md = (
        "\n".join(f"- {m}" for m in plan.detected_mistakes_removed)
        if plan.detected_mistakes_removed
        else "- Apenas remoção automática de pausas mortas."
    )
    checks_md = "\n".join(
        f"- [{'x' if c.passed else ' '}] **{c.check}**: {c.detail}" for c in qc.checks
    )

    md = f"""# Relatório do Diretor de Vídeos — {input_video.name}

- **Status QC:** `{status_emoji}`
- **Estilo escolhido:** **{style.display_name}** (`{plan.chosen_style}`)
- **Categoria identificada:** `{plan.content_category}`
- **Vídeo final:** `{output_video.name}` ({qc.width}x{qc.height} @ {qc.fps:.0f}fps)
- **Duração:** `{qc.original_duration:.1f}s` (cru) → **`{qc.final_duration:.1f}s`** (editado · economizou `{qc.time_saved_seconds:.1f}s`)
- **Trilha sonora (auto-ducking):** {f'`{music_track_name}` ({plan.music_mood})' if music_track_name else 'Sem trilha de fundo'}
- **Olhar na câmera (Eye Contact):** {eye_contact_note or 'Desativado'}

---

## Por que o Diretor escolheu este estilo?
{plan.style_rationale}

### Tendências consideradas ({trends.updated_at} · `{trends.source}`)
- **Instagram Reels:** {trends.summary_instagram}
- **TikTok:** {trends.summary_tiktok}

---

## Decisões de Edição Aplicadas
- **Manchete inicial (Hook):** {f'`{plan.headline_hook}`' if plan.headline_hook else 'Desativada (estilo orgânico)'}
- **Segmentos mantidos:** `{len(plan.keep_segments)}` cortes limpos
- **Punch-in zooms:** `{len(plan.zoom_events)}` momentos
- **Cartões editoriais:** `{len(plan.callout_cards)}` cartões
- **Palavras em destaque:** {', '.join(plan.emphasis_words[:12]) if plan.emphasis_words else 'Nenhum'}
- **Enquadramento 9:16:** detector `{reframe.detector_used}` (rosto detectado em `{reframe.face_detected_ratio * 100:.0f}%` dos frames, centro `{reframe.face_center_x:.2f}, {reframe.face_center_y:.2f}`)

### Erros e pausas removidos
{mistakes_md}

### Dica de publicação (Reels & TikTok)
{plan.target_platform_notes or 'Publique dentro das safe zones respeitadas automaticamente.'}

---

## Auto-Auditoria de Qualidade (QC)
{checks_md}
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(md, encoding="utf-8")
    return report_path
