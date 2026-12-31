"""Cérebro Diretor com Gemini (gemini-helium) + mapeamento preciso de linha do tempo e cadência de movimento."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Optional

from .config import DirectorConfig
from .models import (
    CalloutCard,
    EditPlan,
    KeepSegment,
    StyleId,
    Transcript,
    TrendRadar,
    WordTimestamp,
    ZoomEvent,
)
from .styles import STYLE_CATALOG, StyleSpec, format_catalog_for_prompt, get_style_spec


@dataclass(frozen=True)
class MappedSegment:
    """Segmento do vídeo cru já mapeado para o tempo exato no vídeo final editado."""

    raw_start: float
    raw_end: float
    edit_start: float
    edit_end: float
    reason: str = "fala_limpa"

    @property
    def duration(self) -> float:
        return max(0.0, self.raw_end - self.raw_start)


class TimelineMapper:
    """Mapeia com precisão de milissegundos tempos do vídeo cru -> vídeo final cortado."""

    def __init__(self, keep_segments: list[KeepSegment]) -> None:
        self.segments: list[MappedSegment] = []
        cursor = 0.0
        for seg in sorted(keep_segments, key=lambda s: s.start):
            dur = max(0.0, seg.end - seg.start)
            if dur <= 0.02:
                continue
            self.segments.append(
                MappedSegment(
                    raw_start=round(seg.start, 3),
                    raw_end=round(seg.end, 3),
                    edit_start=round(cursor, 3),
                    edit_end=round(cursor + dur, 3),
                    reason=seg.reason,
                )
            )
            cursor += dur
        self.total_duration = round(cursor, 3)

    def map_time(self, raw_time: float) -> Optional[float]:
        """Converte um instante no vídeo cru para o tempo correspondente no vídeo editado."""
        for seg in self.segments:
            if seg.raw_start - 0.03 <= raw_time <= seg.raw_end + 0.03:
                clamped = min(max(raw_time, seg.raw_start), seg.raw_end)
                return round(seg.edit_start + (clamped - seg.raw_start), 3)
        return None

    def unmap_time(self, edit_time: float) -> Optional[float]:
        """Converte um instante no vídeo editado de volta para o timestamp no vídeo cru."""
        for seg in self.segments:
            if seg.edit_start - 0.02 <= edit_time <= seg.edit_end + 0.02:
                clamped = min(max(edit_time, seg.edit_start), seg.edit_end)
                return round(seg.raw_start + (clamped - seg.edit_start), 3)
        return None

    def map_interval(self, raw_start: float, raw_end: float) -> list[tuple[float, float]]:
        """Mapeia um intervalo [raw_start, raw_end] para um ou mais intervalos no vídeo final."""
        out: list[tuple[float, float]] = []
        for seg in self.segments:
            ov_start = max(raw_start, seg.raw_start)
            ov_end = min(raw_end, seg.raw_end)
            if ov_end - ov_start >= 0.04:
                es = round(seg.edit_start + (ov_start - seg.raw_start), 3)
                ee = round(seg.edit_start + (ov_end - seg.raw_start), 3)
                out.append((es, ee))
        return out

    def remap_words(self, words: list[WordTimestamp]) -> list[WordTimestamp]:
        """Mantém apenas palavras dentro dos trechos aprovados, com timestamps remapeados."""
        remapped: list[WordTimestamp] = []
        for w in words:
            mid = (w.start + w.end) / 2.0
            for seg in self.segments:
                if seg.raw_start - 0.02 <= mid <= seg.raw_end + 0.02:
                    s = max(w.start, seg.raw_start)
                    e = min(w.end, seg.raw_end)
                    if e <= s:
                        e = min(seg.raw_end, s + 0.05)
                    new_s = round(seg.edit_start + (s - seg.raw_start), 3)
                    new_e = round(seg.edit_start + (e - seg.raw_start), 3)
                    remapped.append(
                        WordTimestamp(
                            word=w.word,
                            start=new_s,
                            end=max(new_s + 0.03, new_e),
                            confidence=w.confidence,
                        )
                    )
                    break
        return remapped


def format_transcript_with_pauses(transcript: Transcript) -> str:
    """Formata a transcrição com timestamps e marcadores de pausa para o Gemini decupar."""
    if not transcript.words:
        return transcript.full_text

    parts: list[str] = []
    prev_end = 0.0
    for idx, w in enumerate(transcript.words):
        gap = w.start - prev_end
        if idx == 0 and w.start >= 0.4:
            parts.append(f"[SILÊNCIO INICIAL {w.start:.2f}s]")
        elif idx > 0 and gap >= 0.40:
            parts.append(f"[PAUSA {gap:.2f}s]")
        if idx == 0 or idx % 8 == 0 or (idx > 0 and gap >= 0.40):
            parts.append(f"[{w.start:.2f}s]{w.word}")
        else:
            parts.append(w.word)
        prev_end = w.end

    tail_gap = max(0.0, transcript.duration - prev_end)
    if tail_gap >= 0.4:
        parts.append(f"[SILÊNCIO FINAL {tail_gap:.2f}s | FIM {transcript.duration:.2f}s]")
    else:
        parts.append(f"[FIM {transcript.duration:.2f}s]")

    return " ".join(parts)


def build_speech_segments_from_words(
    words: list[WordTimestamp],
    duration: float,
    style: StyleSpec,
) -> list[KeepSegment]:
    """Constrói segmentos limpos cortando silêncios maiores que `style.min_pause_to_cut`."""
    if not words:
        if duration <= 0.1:
            return []
        return [KeepSegment(start=0.0, end=round(duration, 3), reason="video_inteiro")]

    raw_ranges: list[tuple[float, float]] = []
    seg_start = max(0.0, words[0].start - style.segment_pad_before)
    seg_end = min(duration, words[0].end + style.segment_pad_after)

    for prev, curr in zip(words, words[1:]):
        pause = curr.start - prev.end
        if pause >= style.min_pause_to_cut:
            raw_ranges.append((seg_start, seg_end))
            seg_start = max(0.0, curr.start - style.segment_pad_before)
            seg_end = min(duration, curr.end + style.segment_pad_after)
        else:
            seg_end = min(duration, curr.end + style.segment_pad_after)
    raw_ranges.append((seg_start, seg_end))

    return _merge_and_clamp_segments(
        [KeepSegment(start=s, end=e, reason="fala_limpa") for s, e in raw_ranges],
        duration=duration,
        merge_gap=style.merge_gap,
    )


def _merge_and_clamp_segments(
    segments: list[KeepSegment],
    duration: float,
    merge_gap: float,
) -> list[KeepSegment]:
    cleaned: list[KeepSegment] = []
    for seg in sorted(segments, key=lambda s: s.start):
        s = max(0.0, min(duration, float(seg.start)))
        e = max(0.0, min(duration, float(seg.end)))
        if e - s < 0.12:
            continue
        if cleaned and (s - cleaned[-1].end) <= merge_gap:
            cleaned[-1] = KeepSegment(
                start=cleaned[-1].start,
                end=max(cleaned[-1].end, e),
                reason=cleaned[-1].reason,
            )
        else:
            cleaned.append(KeepSegment(start=round(s, 3), end=round(e, 3), reason=seg.reason))
    return cleaned


def _snap_segments_to_words(
    segments: list[KeepSegment],
    words: list[WordTimestamp],
    duration: float,
    style: StyleSpec,
) -> list[KeepSegment]:
    """Garante que nenhum corte decepe o início ou o fim de uma palavra (audio-aware snapping)."""
    if not words:
        return _merge_and_clamp_segments(segments, duration=duration, merge_gap=style.merge_gap)

    snapped: list[KeepSegment] = []
    for seg in segments:
        inside = [
            w for w in words if ((w.start + w.end) / 2.0) >= seg.start and ((w.start + w.end) / 2.0) <= seg.end
        ]
        if not inside:
            if seg.end - seg.start >= 0.35:
                snapped.append(seg)
            continue

        sub_start = max(0.0, inside[0].start - style.segment_pad_before)
        sub_end = min(duration, inside[0].end + style.segment_pad_after)
        for prev, curr in zip(inside, inside[1:]):
            if (curr.start - prev.end) >= style.min_pause_to_cut:
                snapped.append(
                    KeepSegment(
                        start=round(sub_start, 3),
                        end=round(sub_end, 3),
                        reason=seg.reason,
                    )
                )
                sub_start = max(0.0, curr.start - style.segment_pad_before)
                sub_end = min(duration, curr.end + style.segment_pad_after)
            else:
                sub_end = min(duration, curr.end + style.segment_pad_after)
        snapped.append(
            KeepSegment(start=round(sub_start, 3), end=round(sub_end, 3), reason=seg.reason)
        )

    return _merge_and_clamp_segments(snapped, duration=duration, merge_gap=style.merge_gap)


def _fill_motion_cadence(
    existing_zooms: list[ZoomEvent],
    keep_segments: list[KeepSegment],
    style: StyleSpec,
    motion_intensity: Literal["alto", "medio", "sutil"] = "alto",
) -> list[ZoomEvent]:
    """Garante cadência visual frequente sem trechos estáticos longos nos estilos produzidos."""
    if not style.allow_punch_zoom or style.max_zoom_events <= 0 or not keep_segments:
        return []

    mapper = TimelineMapper(keep_segments)
    total_edit = mapper.total_duration
    if total_edit < 3.5:
        return existing_zooms

    mult = {"alto": 1.0, "medio": 1.4, "sutil": 1.9}.get(motion_intensity, 1.0)
    cadence = max(2.6, style.zoom_cadence_seconds * mult)
    zoom_dur = min(3.2, max(2.0, cadence * 0.62))

    # Mapeia zooms já propostos pelo Gemini para a linha do tempo editada
    occupied_edit: list[tuple[float, float]] = []
    for z in existing_zooms:
        for es, ee in mapper.map_interval(z.start, z.end):
            occupied_edit.append((es, ee))

    combined = list(existing_zooms)
    cursor = 2.2  # deixa o gancho inicial respirar em plano médio nos primeiros ~2s
    toggle = 0

    while cursor + 1.4 < total_edit and len(combined) < style.max_zoom_events:
        cand_end = min(total_edit - 0.3, cursor + zoom_dur)
        # Verifica se já existe zoom próximo dessa janela
        has_nearby = any(
            not (cand_end + 1.2 < os or cursor - 1.2 > oe)
            for os, oe in occupied_edit
        )
        if not has_nearby:
            raw_s = mapper.unmap_time(cursor)
            raw_e = mapper.unmap_time(cand_end)
            if raw_s is not None and raw_e is not None and raw_e - raw_s >= 1.2:
                # Alterna levemente a intensidade (ex.: 1.09x / 1.13x) para ritmo orgânico
                scale_bump = 0.02 if (toggle % 2 == 1) else 0.0
                scale = min(1.16, round(style.default_zoom_scale + scale_bump, 3))
                combined.append(
                    ZoomEvent(
                        start=round(raw_s, 3),
                        end=round(raw_e, 3),
                        scale=scale,
                        reason="cadencia_dinamica",
                    )
                )
                occupied_edit.append((cursor, cand_end))
                toggle += 1
        cursor += cadence + 1.6

    # Reordena e remove eventuais sobreposições no tempo cru
    cleaned: list[ZoomEvent] = []
    for z in sorted(combined, key=lambda item: item.start):
        if cleaned and z.start < cleaned[-1].end + 0.35:
            continue
        cleaned.append(z)
        if len(cleaned) >= style.max_zoom_events:
            break
    return cleaned


def snap_keep_segments_to_fps(
    segments: list[KeepSegment],
    fps: int = 30,
    max_duration: Optional[float] = None,
) -> list[KeepSegment]:
    """Alinha início e fim de cada corte a múltiplos exatos de frame (elimina deriva A/V)."""
    out: list[KeepSegment] = []
    for seg in sorted(segments, key=lambda s: s.start):
        f_start = max(0, int(round(seg.start * fps)))
        f_end = int(round(seg.end * fps))
        if max_duration is not None:
            f_max = int(max_duration * fps)
            f_end = min(f_end, f_max)
        if f_end - f_start < max(3, int(round(0.12 * fps))):
            continue
        s = round(f_start / fps, 6)
        e = round(f_end / fps, 6)
        if out and s < out[-1].end:
            s = out[-1].end
        if e - s < 0.10:
            continue
        out.append(KeepSegment(start=s, end=e, reason=seg.reason))
    return out


def sanitize_edit_plan(
    plan: EditPlan,
    transcript: Transcript,
    forced_style: Optional[str] = None,
    editing_preference: Literal["produzido", "equilibrado", "organico"] = "produzido",
    motion_intensity: Literal["alto", "medio", "sutil"] = "alto",
    fps: int = 30,
) -> EditPlan:
    """Valida e higieniza o plano do Gemini contra a duração real, palavras e regras do estilo."""
    chosen: StyleId = plan.chosen_style
    rationale = plan.style_rationale.strip()

    if forced_style and forced_style in STYLE_CATALOG:
        chosen = forced_style  # type: ignore[assignment]
    elif editing_preference == "produzido" and chosen == "nativo_facetime":
        # Honra a preferência do usuário por estilos produzidos (promove para Clean Editorial)
        chosen = "clean_editorial"
        rationale = (
            "Promovido para Clean Editorial conforme sua preferência por estilos mais produzidos "
            f"(com movimentos de câmera, trilha suave e cartões). {rationale}"
        )

    style = get_style_spec(chosen)
    duration = max(0.1, transcript.duration)

    # 1. Segmentos de corte (com audio-aware snapping + alinhamento exato a frames CFR)
    keep_segments = _snap_segments_to_words(
        plan.keep_segments, transcript.words, duration=duration, style=style
    )
    if not keep_segments:
        keep_segments = build_speech_segments_from_words(
            transcript.words, duration=duration, style=style
        )
    keep_segments = snap_keep_segments_to_fps(keep_segments, fps=fps, max_duration=duration)

    # 2. Zoom events (valida os do Gemini + completa cadência frequente se necessário)
    zoom_events: list[ZoomEvent] = []
    if style.allow_punch_zoom and style.max_zoom_events > 0:
        for z in sorted(plan.zoom_events, key=lambda item: item.start):
            s = max(0.0, min(duration, z.start))
            e = max(0.0, min(duration, z.end))
            if e - s < 0.8:
                continue
            if zoom_events and s < zoom_events[-1].end + 0.4:
                continue
            scale = min(max(z.scale, 1.06), 1.18)
            zoom_events.append(
                ZoomEvent(start=round(s, 3), end=round(e, 3), scale=round(scale, 3), reason=z.reason)
            )
            if len(zoom_events) >= style.max_zoom_events:
                break

        zoom_events = _fill_motion_cadence(
            existing_zooms=zoom_events,
            keep_segments=keep_segments,
            style=style,
            motion_intensity=motion_intensity,
        )

    # 3. Headline hook
    headline_hook = (plan.headline_hook or "").strip() or None
    if not style.use_headline_hook:
        headline_hook = None
    elif headline_hook:
        headline_words = headline_hook.split()
        headline_hook = " ".join(headline_words[:8])

    # 4. Callout cards
    callout_cards: list[CalloutCard] = []
    if style.use_callout_cards and style.max_callout_cards > 0:
        for card in sorted(plan.callout_cards, key=lambda c: c.start)[: style.max_callout_cards]:
            s = max(0.0, min(duration, card.start))
            e = max(0.0, min(duration, card.end))
            text = " ".join(card.text.strip().split()[:7])
            if not text or e - s < 0.8:
                continue
            callout_cards.append(
                CalloutCard(start=round(s, 3), end=round(e, 3), text=text, badge=card.badge)
            )

    # 5. Emphasis words normalizadas
    emphasis_words = [
        re.sub(r"[^\wÀ-ÿ]", "", w).lower()
        for w in plan.emphasis_words
        if re.sub(r"[^\wÀ-ÿ]", "", w)
    ]
    emphasis_words = list(dict.fromkeys(emphasis_words))[:25]

    return EditPlan(
        chosen_style=chosen,
        style_rationale=rationale,
        content_category=plan.content_category.strip() or "geral",
        detected_mistakes_removed=plan.detected_mistakes_removed,
        headline_hook=headline_hook,
        keep_segments=keep_segments,
        zoom_events=zoom_events,
        emphasis_words=emphasis_words,
        callout_cards=callout_cards,
        selected_music_track=(plan.selected_music_track or "").strip() or None,
        music_mood=(plan.music_mood or "editorial_suave").strip(),
        target_platform_notes=plan.target_platform_notes.strip(),
    )


def heuristic_edit_plan(
    transcript: Transcript,
    trends: TrendRadar,
    forced_style: Optional[str] = None,
    editing_preference: Literal["produzido", "equilibrado", "organico"] = "produzido",
    motion_intensity: Literal["alto", "medio", "sutil"] = "alto",
) -> EditPlan:
    """Plano heurístico determinístico (fallback sem API ou para testes offline)."""
    text_lower = transcript.full_text.lower()
    chosen: StyleId
    if forced_style and forced_style in STYLE_CATALOG:
        chosen = forced_style  # type: ignore[assignment]
        rationale = f"Estilo `{chosen}` selecionado manualmente pelo usuário."
        category = "manual"
    elif editing_preference == "organico":
        chosen = "nativo_facetime"
        rationale = "Modo orgânico selecionado: acabamento estilo FaceTime limpo e natural."
        category = "opiniao"
    elif any(k in text_lower for k in ("lei", "notícia", "aprovou", "governo", "bilhões", "milhões", "%", "mudou", "urgente")):
        chosen = "caption_news"
        rationale = (
            "O vídeo traz fatos, números ou mudanças relevantes; pelas tendências atuais, "
            "o estilo Caption News com manchete no topo, trilha sutil e zooms de autoridade maximiza retenção."
        )
        category = "noticia_analise"
    elif transcript.duration <= 35.0 and transcript.words_per_minute >= 140:
        chosen = "dinamico_retencao"
        rationale = (
            "Vídeo curto com ritmo acelerado; o estilo Dinâmico Alta Retenção com jump-cuts, "
            "zooms frequentes e legenda palavra-por-palavra potencializa retenção em público frio."
        )
        category = "dica_rapida"
    elif editing_preference == "produzido" or any(
        k in text_lower for k in ("primeiro", "segundo", "passo", "erro", "dica", "como ", "estratégia")
    ):
        chosen = "clean_editorial"
        rationale = (
            "Selecionado Clean Editorial (preferência por acabamento produzido): tipografia elegante, "
            "movimentos frequentes de câmera, cartões editoriais e trilha sonora com auto-ducking."
        )
        category = "editorial_autoridade"
    else:
        chosen = "nativo_facetime"
        rationale = (
            "Fala conversacional direta para a câmera; no modo equilibrado, o estilo Nativo/Hyper-Personal "
            "maximiza autenticidade."
        )
        category = "opiniao"

    style = get_style_spec(chosen)
    keep_segments = build_speech_segments_from_words(
        transcript.words, duration=transcript.duration, style=style
    )

    first_words = [w.word for w in transcript.words[:6]]
    headline = " ".join(first_words).strip(".,;:") if style.use_headline_hook and first_words else None

    candidate_words = [
        re.sub(r"[^\wÀ-ÿ]", "", w.word)
        for w in transcript.words
        if len(re.sub(r"[^\wÀ-ÿ]", "", w.word)) >= 6
    ]
    emphasis = list(dict.fromkeys(w.lower() for w in candidate_words))[:10]

    raw_plan = EditPlan(
        chosen_style=chosen,
        style_rationale=rationale,
        content_category=category,
        detected_mistakes_removed=[
            f"Pausas acima de {style.min_pause_to_cut:.2f}s removidas automaticamente."
        ],
        headline_hook=headline,
        keep_segments=keep_segments,
        zoom_events=[],
        emphasis_words=emphasis,
        callout_cards=[],
        selected_music_track=None,
        music_mood=f"{chosen}_suave",
        target_platform_notes=(
            f"Tendências aplicadas ({trends.updated_at}): gancho imediato no primeiro segundo, "
            "movimentos frequentes de câmera e legendas dentro das safe zones."
        ),
    )
    return sanitize_edit_plan(
        raw_plan,
        transcript=transcript,
        forced_style=forced_style,
        editing_preference=editing_preference,
        motion_intensity=motion_intensity,
    )


def direct_edit_plan(
    transcript: Transcript,
    trends: TrendRadar,
    config: DirectorConfig,
    available_tracks: Optional[list[str]] = None,
) -> EditPlan:
    """Usa Gemini (gemini-helium) como Diretor de Vídeos para gerar o plano completo de edição."""
    api_key = config.resolve_api_key()
    if not api_key:
        return heuristic_edit_plan(
            transcript,
            trends,
            forced_style=config.forced_style,
            editing_preference=config.editing_preference,
            motion_intensity=config.motion_intensity,
        )

    from google import genai

    client = genai.Client(api_key=api_key)
    annotated_transcript = format_transcript_with_pauses(transcript)

    forced_clause = ""
    if config.forced_style and config.forced_style in STYLE_CATALOG:
        forced_clause = (
            f"\nREGRA OBRIGATÓRIA DO USUÁRIO: use exatamente `chosen_style = \"{config.forced_style}\"`, "
            "adaptando todo o plano (cortes, zooms, headline, cards e trilha) para esse estilo.\n"
        )
    elif config.editing_preference == "produzido":
        forced_clause = (
            "\nPREFERÊNCIA DO CRIADOR (IMPORTANTE): o criador prefere **estilos mais produzidos** "
            "com movimentos frequentes, manchete, cartões editoriais e trilha sonora de fundo. "
            "Priorize **`clean_editorial`**, **`caption_news`** (quando houver fatos/leis/dados/notícias) "
            "ou **`dinamico_retencao`** (para vídeos curtos e enérgicos). "
            "NÃO escolha `nativo_facetime` neste modo — para falas opinativas ou explicativas gerais, "
            "prefira **`clean_editorial`**.\n"
        )
    elif config.editing_preference == "organico":
        forced_clause = (
            "\nPREFERÊNCIA DO CRIADOR: priorize acabamento orgânico/intimista (`nativo_facetime`).\n"
        )

    tracks_clause = (
        "\n## TRILHAS SEM DIREITOS AUTORAIS DISPONÍVEIS EM `04_Trilhas`\n"
        + "\n".join(f"- `{name}`" for name in available_tracks)
        + "\nEscolha em `selected_music_track` o nome EXATO da trilha que melhor combina com o estilo e tom do vídeo.\n"
        if available_tracks
        else "\n(Nenhuma trilha customizada listada; preencha `music_mood` conforme o clima do vídeo.)\n"
    )

    platform_map = {
        "both": "Instagram Reels e TikTok simultaneamente",
        "instagram_reels": "Instagram Reels (foco principal)",
        "tiktok": "TikTok (foco principal)",
    }

    system_instruction = (
        "Você é um Diretor de Vídeos sênior especializado em edição de vídeos talking-head "
        "(pessoa falando direto para a câmera) para Instagram Reels e TikTok no Brasil. "
        "Seu trabalho é APENAS a direção de edição: analisar o vídeo cru transcrito, limpar erros "
        "de gravação/takes repetidos/pausas mortas, escolher o melhor estilo de acabamento baseado "
        "nas tendências atuais das duas redes e nas preferências do criador, e devolver um EditPlan JSON preciso."
    )

    prompt = f"""
## CONTEXTO DO VÍDEO CRU
- Duração total bruta: {transcript.duration:.2f} segundos
- Velocidade média de fala: {transcript.words_per_minute} palavras/minuto
- Pausas longas detectadas: {transcript.long_pauses_count}
- Plataforma alvo: {platform_map.get(config.target_platform, "Instagram Reels e TikTok")}
- Intensidade de movimento desejada: `{config.motion_intensity}`

## RADAR DE TENDÊNCIAS RECENTES ({trends.updated_at} · fonte: {trends.source})
- Instagram Reels: {trends.summary_instagram}
- TikTok: {trends.summary_tiktok}
- Regras que estão funcionando agora:
{chr(10).join(f"  * {r}" for r in trends.key_editing_rules)}
- Padrões saturados para evitar:
{chr(10).join(f"  * {a}" for a in trends.avoid_patterns)}

## ESTILOS DE ACABAMENTO DISPONÍVEIS NO ROBÔ
{format_catalog_for_prompt()}
{forced_clause}{tracks_clause}
## TRANSCRIÇÃO COM TIMESTAMPS E PAUSAS
{annotated_transcript}

## SUAS TAREFAS COMO DIRETOR
1. **Escolher o melhor estilo (`chosen_style`)** entre os 4 acima cruzando o conteúdo/tom do vídeo com o Radar de Tendências e a preferência do criador. Justifique claramente em `style_rationale` (em português do Brasil).
2. **Limpar erros de gravação (`keep_segments`)**:
   - Se o apresentador errou uma frase, parou e recomeçou a mesma ideia, DESCARTE a tentativa errada e mantenha apenas o take limpo!
   - Remova silêncio inicial antes da primeira palavra, silêncio final e pausas mortas longas.
   - Mantenha a ordem cronológica e timestamps exatos dentro de `[0.0, {transcript.duration:.2f}]`.
   - Liste em `detected_mistakes_removed` o que foi removido.
3. **Movimento e ritmo visual frequente (`zoom_events`)**:
   - Para `clean_editorial`, `caption_news` ou `dinamico_retencao`, crie **movimentos frequentes de câmera** (um *punch-in zoom* de 2s a 3.5s a cada ~4 segundos de vídeo, escala `1.09` a `1.15`, marcando viradas de frase, argumentos fortes, números e fechamento).
4. **Legenda, Manchete, Cartões e Trilha**:
   - Escolha `emphasis_words`: 8 a 18 palavras-chave impactantes faladas no vídeo para ganhar cor de destaque.
   - Crie `headline_hook` (máximo 6 palavras, forte e chamativo) nos primeiros 3s para estilos produzidos.
   - Crie de **2 a 5 `callout_cards`** curtos (máx. 5 palavras + etiqueta curta como `PONTO 1`, `DADO`, `ATENÇÃO`, `RESUMO`) distribuídos ao longo do vídeo (após os 3.5s iniciais) para reforçar visualmente cada ideia principal em `clean_editorial` ou `caption_news`.
   - Escolha `selected_music_track` (dentre as trilhas listadas acima) e `music_mood`.
""".strip()

    interaction = client.interactions.create(
        model=config.director_model,
        system_instruction=system_instruction,
        input=prompt,
        generation_config={"thinking_level": "medium"},
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": EditPlan.model_json_schema(),
        },
    )
    raw_plan = EditPlan.model_validate_json(interaction.output_text)
    return sanitize_edit_plan(
        raw_plan,
        transcript=transcript,
        forced_style=config.forced_style,
        editing_preference=config.editing_preference,
        motion_intensity=config.motion_intensity,
    )
