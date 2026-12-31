"""Gerador de legendas .ASS profissionais e overlays editoriais dentro das safe zones 9:16."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from .config import (
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    SAFE_ZONE_BOTTOM,
    SAFE_ZONE_LEFT,
    SAFE_ZONE_RIGHT,
    SAFE_ZONE_TOP,
)
from .director import TimelineMapper
from .models import EditPlan, WordTimestamp
from .styles import StyleSpec, get_style_spec


def format_ass_time(seconds: float) -> str:
    """Converte segundos em timestamp ASS (H:MM:SS.cc)."""
    total_cs = max(0, int(round(seconds * 100)))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def escape_ass_text(text: str) -> str:
    """Escapa caracteres especiais da sintaxe ASS."""
    return (
        text.replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\n", r"\N")
    )


def _normalize_word_key(word: str) -> str:
    return re.sub(r"[^\wÀ-ÿ]", "", word).lower()


def chunk_words(
    words: list[WordTimestamp],
    max_words: int,
    max_chars: int,
    pause_break: float = 0.35,
) -> list[list[WordTimestamp]]:
    """Agrupa palavras em blocos curtos respeitando pontuação, pausas e limite de leitura."""
    if not words:
        return []

    chunks: list[list[WordTimestamp]] = []
    current: list[WordTimestamp] = []
    current_chars = 0

    for w in words:
        token = w.word.strip()
        if not token:
            continue

        should_break = False
        if current:
            gap = w.start - current[-1].end
            prev_ends_sentence = current[-1].word.rstrip().endswith((".", "?", "!", ";", ":"))
            prev_has_comma = current[-1].word.rstrip().endswith(",") and len(current) >= max(2, max_words - 1)
            if (
                gap >= pause_break
                or prev_ends_sentence
                or prev_has_comma
                or len(current) >= max_words
                or (current_chars + 1 + len(token)) > max_chars
            ):
                should_break = True

        if should_break:
            chunks.append(current)
            current = [w]
            current_chars = len(token)
        else:
            current.append(w)
            current_chars = len(token) if len(current) == 1 else current_chars + 1 + len(token)

    if current:
        chunks.append(current)
    return chunks


def _build_ass_header(
    style: StyleSpec,
    width: int = OUTPUT_WIDTH,
    height: int = OUTPUT_HEIGHT,
) -> str:
    # Garante respeito absoluto às safe zones do Instagram Reels e TikTok
    safe_margin_v = max(style.margin_v, SAFE_ZONE_BOTTOM)
    safe_margin_l = max(80, SAFE_ZONE_LEFT)
    safe_margin_r = max(160, SAFE_ZONE_RIGHT)
    bold_flag = -1 if style.bold else 0

    return "\n".join(
        [
            "[Script Info]",
            "Title: Diretor de Videos - Legendas Automaticas",
            "ScriptType: v4.00+",
            f"PlayResX: {width}",
            f"PlayResY: {height}",
            "ScaledBorderAndShadow: yes",
            "WrapStyle: 2",
            "",
            "[V4+ Styles]",
            (
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
                "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
                "Alignment, MarginL, MarginR, MarginV, Encoding"
            ),
            # Estilo principal da legenda
            (
                f"Style: Caption,{style.font_name},{style.font_size},"
                f"{style.primary_color},{style.highlight_color},"
                f"{style.outline_color},{style.back_color},"
                f"{bold_flag},0,0,0,100,100,0,0,"
                f"{style.border_style},{style.outline_width},{style.shadow_depth},"
                f"2,{safe_margin_l},{safe_margin_r},{safe_margin_v},1"
            ),
            # Banner de manchete inicial (topo, dentro da safe zone >= 220px)
            (
                f"Style: Headline,{style.font_name},54,"
                f"{style.headline_text_color},{style.headline_accent_color},"
                f"{style.headline_bg_color},{style.headline_bg_color},"
                f"-1,0,0,0,100,100,1,0,3,18,0,"
                f"8,{safe_margin_l},{safe_margin_r},{SAFE_ZONE_TOP + 35},1"
            ),
            # Etiqueta pequena acima da manchete / callout card
            (
                f"Style: Badge,{style.font_name},30,"
                f"&H00111111,{style.headline_accent_color},"
                f"{style.headline_accent_color},{style.headline_accent_color},"
                f"-1,0,0,0,100,100,2,0,3,10,0,"
                f"8,{safe_margin_l},{safe_margin_r},{SAFE_ZONE_TOP - 5},1"
            ),
            # Callout card editorial no terço superior
            (
                f"Style: Callout,{style.font_name},44,"
                f"{style.headline_text_color},{style.headline_accent_color},"
                f"{style.headline_bg_color},{style.headline_bg_color},"
                f"-1,0,0,0,100,100,0,0,3,16,0,"
                f"8,{safe_margin_l},{safe_margin_r},{SAFE_ZONE_TOP + 60},1"
            ),
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )


def _format_chunk_dialogue_events(
    chunk: list[WordTimestamp],
    style: StyleSpec,
    emphasis_set: set[str],
) -> list[str]:
    """Gera linhas Dialogue ASS para um bloco de palavras (estático ou karaokê palavra-por-palavra)."""
    if not chunk:
        return []

    chunk_start = chunk[0].start
    chunk_end = chunk[-1].end

    def fmt_token(w: WordTimestamp) -> str:
        txt = w.word.upper() if style.uppercase else w.word
        return escape_ass_text(txt)

    if not style.karaoke_highlight:
        # Estilo limpo (ex.: Nativo/FaceTime): um único evento suave para o bloco todo
        rendered_words = []
        for w in chunk:
            tok = fmt_token(w)
            if _normalize_word_key(w.word) in emphasis_set:
                rendered_words.append(f"{{\\c{style.emphasis_color}}}{tok}{{\\c{style.primary_color}}}")
            else:
                rendered_words.append(tok)
        body = "{\\fad(60,60)}" + " ".join(rendered_words)
        return [
            f"Dialogue: 1,{format_ass_time(chunk_start)},{format_ass_time(chunk_end)},Caption,,0,0,0,,{body}"
        ]

    # Estilo animado palavra-por-palavra: gera um frame de evento por palavra ativa
    events: list[str] = []
    for active_idx, active_w in enumerate(chunk):
        ev_start = active_w.start
        ev_end = chunk[active_idx + 1].start if active_idx + 1 < len(chunk) else chunk_end
        if ev_end <= ev_start:
            ev_end = ev_start + 0.04

        pieces: list[str] = []
        for idx, w in enumerate(chunk):
            tok = fmt_token(w)
            is_emphasis = _normalize_word_key(w.word) in emphasis_set
            if idx == active_idx:
                color = style.emphasis_color if is_emphasis else style.highlight_color
                if style.word_pop_animation:
                    pieces.append(
                        f"{{\\c{color}\\fscx114\\fscy114\\t(0,110,\\fscx100\\fscy100)}}{tok}{{\\c{style.primary_color}\\fscx100\\fscy100}}"
                    )
                else:
                    pieces.append(f"{{\\c{color}}}{tok}{{\\c{style.primary_color}}}")
            else:
                pieces.append(f"{{\\c{style.primary_color}}}{tok}")

        fade = "{\\fad(50,0)}" if active_idx == 0 else ""
        events.append(
            f"Dialogue: 1,{format_ass_time(ev_start)},{format_ass_time(ev_end)},Caption,,0,0,0,,{fade}{' '.join(pieces)}"
        )
    return events


def generate_ass_subtitles(
    plan: EditPlan,
    words: list[WordTimestamp],
    mapper: TimelineMapper,
    output_path: Path,
    width: int = OUTPUT_WIDTH,
    height: int = OUTPUT_HEIGHT,
) -> Path:
    """Gera arquivo .ASS completo com legendas sincronizadas, headline hook e callout cards."""
    style = get_style_spec(plan.chosen_style)
    remapped_words = mapper.remap_words(words)
    emphasis_set = {_normalize_word_key(w) for w in plan.emphasis_words if w}

    lines: list[str] = [_build_ass_header(style, width=width, height=height)]

    # 1. Headline Hook inicial (primeiros 3.2s do vídeo editado)
    if style.use_headline_hook and plan.headline_hook and mapper.total_duration >= 1.5:
        hook_end = min(3.4, mapper.total_duration)
        hook_text = escape_ass_text(
            plan.headline_hook.upper() if style.uppercase else plan.headline_hook
        )
        badge_label = "DESTAQUE" if style.id == "caption_news" else ("INSIGHT" if style.id == "clean_editorial" else None)
        if badge_label:
            lines.append(
                f"Dialogue: 3,{format_ass_time(0.05)},{format_ass_time(hook_end)},"
                f"Badge,,0,0,0,,{{\\fad(120,180)\\fscx90\\fscy90\\t(0,140,\\fscx100\\fscy100)}}{badge_label}"
            )
        lines.append(
            f"Dialogue: 2,{format_ass_time(0.05)},{format_ass_time(hook_end)},"
            f"Headline,,0,0,0,,{{\\fad(120,200)\\fscx92\\fscy92\\t(0,160,\\fscx100\\fscy100)}}{hook_text}"
        )

    # 2. Callout Cards editoriais (Clean Editorial / Caption News / Dinâmico)
    if style.use_callout_cards and plan.callout_cards:
        for card in plan.callout_cards:
            mapped_intervals = mapper.map_interval(card.start, card.end)
            if not mapped_intervals:
                continue
            cs, ce = mapped_intervals[0][0], mapped_intervals[-1][1]
            # Evita sobrepor o Headline Hook nos 3.4s iniciais
            if style.use_headline_hook and plan.headline_hook and cs < 3.5:
                cs = 3.5
            if ce - cs < 0.8:
                continue
            card_txt = escape_ass_text(card.text.upper() if style.uppercase else card.text)
            if card.badge:
                badge_txt = escape_ass_text(card.badge.upper())
                lines.append(
                    f"Dialogue: 3,{format_ass_time(cs)},{format_ass_time(ce)},"
                    f"Badge,,0,0,0,,{{\\fad(100,150)\\fscx90\\fscy90\\t(0,130,\\fscx100\\fscy100)}}{badge_txt}"
                )
            lines.append(
                f"Dialogue: 2,{format_ass_time(cs)},{format_ass_time(ce)},"
                f"Callout,,0,0,0,,{{\\fad(100,160)\\fscx94\\fscy94\\t(0,140,\\fscx100\\fscy100)}}{card_txt}"
            )

    # 3. Legendas sincronizadas palavra-por-palavra
    chunks = chunk_words(
        remapped_words,
        max_words=style.max_words_per_chunk,
        max_chars=style.max_chars_per_line,
    )
    for chunk in chunks:
        lines.extend(_format_chunk_dialogue_events(chunk, style=style, emphasis_set=emphasis_set))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def inspect_ass_safe_zones(ass_path: Path) -> tuple[bool, str]:
    """Verifica se todos os estilos no arquivo .ASS respeitam as safe zones IG/TikTok."""
    content = ass_path.read_text(encoding="utf-8")
    caption_margin_v = None
    headline_margin_v = None
    for line in content.splitlines():
        if line.startswith("Style: Caption,"):
            parts = line.split(",")
            if len(parts) >= 22:
                caption_margin_v = int(parts[21])
        elif line.startswith("Style: Headline,"):
            parts = line.split(",")
            if len(parts) >= 22:
                headline_margin_v = int(parts[21])

    issues: list[str] = []
    if caption_margin_v is None or caption_margin_v < SAFE_ZONE_BOTTOM:
        issues.append(f"Caption MarginV={caption_margin_v} < {SAFE_ZONE_BOTTOM}px")
    if headline_margin_v is not None and headline_margin_v < SAFE_ZONE_TOP:
        issues.append(f"Headline MarginV={headline_margin_v} < {SAFE_ZONE_TOP}px")

    if issues:
        return False, "; ".join(issues)
    return True, f"Caption MarginV={caption_margin_v}px (>= {SAFE_ZONE_BOTTOM}px), Headline={headline_margin_v}px (>= {SAFE_ZONE_TOP}px)"
