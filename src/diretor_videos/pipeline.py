"""Orquestrador principal do Robô Diretor de Vídeos (vídeo único ou lote no Google Drive)."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Callable, Optional

from .config import SUPPORTED_VIDEO_EXTENSIONS, DirectorConfig
from .director import TimelineMapper, direct_edit_plan
from .models import EditPlan, PipelineResult, Transcript, TrendRadar
from .music import ensure_royalty_free_music_folder, list_music_tracks, resolve_music_track
from .qc import run_quality_audit, write_director_report
from .reframer import analyze_reframe
from .renderer import render_edited_video
from .styles import get_style_spec
from .subtitles import generate_ass_subtitles
from .transcriber import transcribe_video
from .trends import fetch_live_trends

ProgressCallback = Callable[[str], None]


class VideoDirectorPipeline:
    """Executa o fluxo completo: Transcrição -> Tendências -> Direção -> 9:16 -> Trilha/SFX -> Render -> QC."""

    def __init__(self, config: Optional[DirectorConfig] = None) -> None:
        self.config = config or DirectorConfig()

    def _prepare_music_tracks(self, log: ProgressCallback) -> list[Path]:
        if not self.config.enable_music or not self.config.music_dir:
            return []
        music_dir = Path(self.config.music_dir)
        if self.config.auto_populate_music:
            tracks = ensure_royalty_free_music_folder(music_dir)
        else:
            tracks = list_music_tracks(music_dir)
        if tracks:
            log(f"      Trilhas sem direitos autorais disponíveis ({len(tracks)}): {', '.join(t.name for t in tracks[:5])}")
        return tracks

    def process_video(
        self,
        input_video: Path | str,
        output_dir: Path | str,
        *,
        trends: Optional[TrendRadar] = None,
        transcript: Optional[Transcript] = None,
        plan: Optional[EditPlan] = None,
        progress: Optional[ProgressCallback] = None,
    ) -> PipelineResult:
        """Processa um vídeo cru falando para a câmera e gera o 9:16 pronto + relatório."""
        log = progress or (lambda msg: None)
        input_path = Path(input_video).resolve()
        out_dir = Path(output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        if not input_path.exists():
            raise FileNotFoundError(f"Vídeo não encontrado: {input_path}")

        temp_ctx = None
        if self.config.work_dir:
            work_dir = Path(self.config.work_dir)
            work_dir.mkdir(parents=True, exist_ok=True)
        else:
            temp_ctx = tempfile.TemporaryDirectory(prefix="diretor_videos_")
            work_dir = Path(temp_ctx.name)

        try:
            # 1. Radar de Tendências + Pasta de Trilhas sem direitos autorais
            if trends is None:
                log("[1/6] Consultando Radar de Tendências (Instagram Reels + TikTok)...")
                trends = fetch_live_trends(self.config)
            log(f"      Tendências prontas ({trends.updated_at} · {trends.source}).")
            available_tracks = self._prepare_music_tracks(log)

            # 2. Transcrição palavra-por-palavra
            if transcript is None:
                log("[2/6] Transcrevendo fala palavra por palavra...")
                transcript = transcribe_video(input_path, work_dir=work_dir, config=self.config)
            log(
                f"      Transcrição concluída: {len(transcript.words)} palavras "
                f"({transcript.words_per_minute} ppm, {transcript.duration:.1f}s)."
            )

            # 3. Cérebro Diretor (Gemini escolhe estilo + trilha + limpa erros + planeja zooms/cards)
            if plan is None:
                log("[3/6] Gemini Diretor analisando fala e escolhendo melhor estilo...")
                plan = direct_edit_plan(
                    transcript,
                    trends,
                    self.config,
                    available_tracks=[t.name for t in available_tracks] if available_tracks else None,
                )
            style = get_style_spec(plan.chosen_style)
            chosen_music = (
                resolve_music_track(
                    self.config.music_dir,
                    requested_name=plan.selected_music_track,
                    style_id=plan.chosen_style,
                )
                if self.config.enable_music
                else None
            )
            log(
                f"      Estilo escolhido: {style.display_name} ({plan.chosen_style}) | "
                f"Zooms: {len(plan.zoom_events)} | Cards: {len(plan.callout_cards)} | "
                f"Trilha: {chosen_music.name if chosen_music else 'sem trilha'}."
            )

            # 4. Enquadramento inteligente 9:16 (rastreamento facial)
            log("[4/6] Analisando enquadramento 9:16 (detecção facial)...")
            reframe = analyze_reframe(
                input_path,
                style=style,
                sample_fps=self.config.face_sample_fps,
            )
            log(
                f"      Enquadramento pronto ({reframe.detector_used}, "
                f"rosto em {reframe.face_detected_ratio * 100:.0f}% dos frames)."
            )

            # 5. Mapeamento da linha do tempo (travado nos mesmos frames do FFmpeg) + legendas .ASS
            log("[5/6] Gerando legendas sincronizadas e cartões dentro das safe zones...")
            from .director import snap_keep_segments_to_fps

            snapped_segs = snap_keep_segments_to_fps(
                plan.keep_segments,
                fps=self.config.output_fps,
                max_duration=transcript.duration,
            )
            if snapped_segs:
                plan = plan.model_copy(update={"keep_segments": snapped_segs})
            mapper = TimelineMapper(plan.keep_segments)
            stem = input_path.stem
            style_tag = plan.chosen_style
            subtitle_path = out_dir / f"{stem}_{style_tag}.ass"
            plan_path = out_dir / f"{stem}_{style_tag}_plano.json"
            output_video = out_dir / f"{stem}_{style_tag}_pronto.mp4"
            report_path = out_dir / f"{stem}_{style_tag}_relatorio.md"

            generate_ass_subtitles(
                plan=plan,
                words=transcript.words,
                mapper=mapper,
                output_path=subtitle_path,
                width=self.config.output_width,
                height=self.config.output_height,
            )
            plan_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")

            # 6. Renderização CFR+PCM + Correção de Olhar + Trilha (auto-ducking) + SFX + QC
            log("[6/6] Renderizando (CFR+PCM sincronizado, olhar na câmera, trilha -14 LUFS) e QC...")
            _, eye_stats = render_edited_video(
                input_video=input_path,
                subtitle_ass_path=subtitle_path,
                output_video=output_video,
                plan=plan,
                reframe=reframe,
                config=self.config,
                music_track=chosen_music,
            )
            log(f"      Olhar na câmera: {eye_stats.note}")
            qc = run_quality_audit(
                output_video=output_video,
                subtitle_ass_path=subtitle_path,
                original_duration=transcript.duration,
                target_lufs=self.config.target_lufs,
            )
            write_director_report(
                report_path=report_path,
                input_video=input_path,
                output_video=output_video,
                plan=plan,
                trends=trends,
                reframe=reframe,
                qc=qc,
                music_track_name=chosen_music.name if chosen_music else None,
                eye_contact_note=eye_stats.note,
            )
            log(
                f"      Concluído! {output_video.name} "
                f"({qc.final_duration:.1f}s · QC={'APROVADO' if qc.passed else 'ATENÇÃO'})."
            )

            return PipelineResult(
                input_video=str(input_path),
                output_video=str(output_video),
                subtitle_path=str(subtitle_path),
                plan_path=str(plan_path),
                report_path=str(report_path),
                chosen_style=plan.chosen_style,
                style_rationale=plan.style_rationale,
                music_track_used=chosen_music.name if chosen_music else None,
                eye_contact_note=eye_stats.note,
                qc=qc,
            )
        finally:
            if temp_ctx is not None and not self.config.keep_temp_files:
                temp_ctx.cleanup()

    def process_folder(
        self,
        input_dir: Path | str,
        output_dir: Path | str,
        processed_dir: Optional[Path | str] = None,
        *,
        force_refresh_trends: bool = False,
        progress: Optional[ProgressCallback] = None,
    ) -> list[PipelineResult]:
        """Processa em lote todos os vídeos crus de uma pasta (ideal para Google Drive)."""
        log = progress or print
        in_path = Path(input_dir).resolve()
        out_path = Path(output_dir).resolve()
        out_path.mkdir(parents=True, exist_ok=True)
        proc_path = Path(processed_dir).resolve() if processed_dir else None
        if proc_path:
            proc_path.mkdir(parents=True, exist_ok=True)

        videos = sorted(
            p
            for p in in_path.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
        )
        if not videos:
            log(f"Nenhum vídeo encontrado em {in_path}.")
            return []

        log(f"Encontrados {len(videos)} vídeo(s) para editar. Atualizando Radar de Tendências...")
        shared_trends = fetch_live_trends(self.config, force_refresh=force_refresh_trends)

        results: list[PipelineResult] = []
        for idx, video_file in enumerate(videos, start=1):
            log(f"\n=== [{idx}/{len(videos)}] Processando: {video_file.name} ===")
            res = self.process_video(
                input_video=video_file,
                output_dir=out_path,
                trends=shared_trends,
                progress=log,
            )
            results.append(res)
            if proc_path and res.qc.passed:
                dest = proc_path / video_file.name
                shutil.move(str(video_file), str(dest))
                log(f"      Original movido para: {dest}")

        return results
