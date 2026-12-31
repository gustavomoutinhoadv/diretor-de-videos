"""Catálogo dos 4 estilos de acabamento 2026 para talking-head (Reels e TikTok)."""

from __future__ import annotations

from dataclasses import dataclass

from .models import StyleId


@dataclass(frozen=True)
class StyleSpec:
    """Especificação visual, rítmica e técnica de um estilo de edição."""

    id: StyleId
    display_name: str
    short_description: str
    best_when: str

    # Ritmo de cortes (decupagem)
    min_pause_to_cut: float      # pausas acima disso (s) são cortadas
    segment_pad_before: float    # respiro antes da palavra (s)
    segment_pad_after: float     # respiro depois da palavra (s)
    merge_gap: float             # une segmentos separados por menos que isso (s)

    # Câmera / Enquadramento / Zoom
    allow_punch_zoom: bool
    default_zoom_scale: float
    max_zoom_events: int
    zoom_cadence_seconds: float  # intervalo alvo entre movimentos de câmera
    eye_line_ratio: float        # posição vertical alvo dos olhos (0.30-0.36)

    # Cor e Áudio (filtros FFmpeg + trilha/SFX)
    color_filter: str            # filtro eq/unsharp leve (ou "" para natural)
    audio_denoise: bool
    default_music_db: float      # volume base da trilha antes do sidechain auto-ducking
    use_sfx: bool                # efeitos sonoros sutis (whoosh/pop) nas viradas

    # Legendas (estilo ASS para canvas 1080x1920)
    font_name: str
    font_size: int
    bold: bool
    uppercase: bool
    max_words_per_chunk: int
    max_chars_per_line: int
    margin_v: int                # distância da borda inferior (respeitando safe zone >= 420)
    border_style: int            # 1 = outline+sombra, 3 = caixa opaca/translúcida atrás do texto
    outline_width: float
    shadow_depth: float
    # Cores em formato ASS (&HAABBGGRR)
    primary_color: str
    highlight_color: str
    emphasis_color: str
    outline_color: str
    back_color: str
    word_pop_animation: bool
    karaoke_highlight: bool

    # Overlays editoriais (Headline Hook e Callout Cards)
    use_headline_hook: bool
    headline_bg_color: str
    headline_accent_color: str
    headline_text_color: str
    use_callout_cards: bool
    max_callout_cards: int


STYLE_CATALOG: dict[StyleId, StyleSpec] = {
    "nativo_facetime": StyleSpec(
        id="nativo_facetime",
        display_name="Nativo / Hyper-Personal (FaceTime)",
        short_description=(
            "Acabamento orgânico e intimista — parece gravado direto no app, "
            "com cortes limpos que preservam a respiração, zero poluição visual "
            "e legenda limpa estilo nativo."
        ),
        best_when=(
            "Apenas quando o usuário escolher modo orgânico/FaceTime ou desabafo muito íntimo."
        ),
        min_pause_to_cut=0.60,
        segment_pad_before=0.07,
        segment_pad_after=0.09,
        merge_gap=0.38,
        allow_punch_zoom=False,
        default_zoom_scale=1.0,
        max_zoom_events=0,
        zoom_cadence_seconds=99.0,
        eye_line_ratio=0.35,
        color_filter="",
        audio_denoise=True,
        default_music_db=-28.0,
        use_sfx=False,
        font_name="DejaVu Sans",
        font_size=50,
        bold=True,
        uppercase=False,
        max_words_per_chunk=5,
        max_chars_per_line=26,
        margin_v=450,
        border_style=3,
        outline_width=12.0,
        shadow_depth=0.0,
        primary_color="&H00FFFFFF",
        highlight_color="&H00FFFFFF",
        emphasis_color="&H00A5F3FC",
        outline_color="&H66000000",
        back_color="&H66000000",
        word_pop_animation=False,
        karaoke_highlight=False,
        use_headline_hook=False,
        headline_bg_color="&H33000000",
        headline_accent_color="&H00FFFFFF",
        headline_text_color="&H00FFFFFF",
        use_callout_cards=False,
        max_callout_cards=0,
    ),
    "clean_editorial": StyleSpec(
        id="clean_editorial",
        display_name="Clean Editorial (Clean OS / Minimalista Produzido)",
        short_description=(
            "Visual sofisticado estilo Apple/Ali Abdaal: cortes precisos, "
            "punch-in zooms frequentes (1.10x) a cada virada de ideia, cor polida, "
            "legenda moderna com pop-in suave na palavra ativa, manchete de abertura, "
            "cartões editoriais minimalistas, trilha com auto-ducking e SFX sutis."
        ),
        best_when=(
            "Conteúdo educativo, opinião qualificada, autoridade profissional, "
            "explicações estruturadas, direito, política, estratégias e negócios."
        ),
        min_pause_to_cut=0.36,
        segment_pad_before=0.05,
        segment_pad_after=0.06,
        merge_gap=0.22,
        allow_punch_zoom=True,
        default_zoom_scale=1.10,
        max_zoom_events=12,
        zoom_cadence_seconds=4.2,
        eye_line_ratio=0.34,
        color_filter="eq=contrast=1.05:saturation=1.05:brightness=0.01",
        audio_denoise=True,
        default_music_db=-24.0,
        use_sfx=True,
        font_name="DejaVu Sans",
        font_size=56,
        bold=True,
        uppercase=False,
        max_words_per_chunk=4,
        max_chars_per_line=22,
        margin_v=480,
        border_style=1,
        outline_width=3.5,
        shadow_depth=2.8,
        primary_color="&H00F8FAFC",      # branco elegante
        highlight_color="&H0047C1FF",    # âmbar dourado (BGR)
        emphasis_color="&H00FAF089",     # destaque editorial azul/dourado claro
        outline_color="&H18111111",      # contorno escuro limpo
        back_color="&H80000000",
        word_pop_animation=True,
        karaoke_highlight=True,
        use_headline_hook=True,
        headline_bg_color="&H2018181B",  # vidro escuro minimalista
        headline_accent_color="&H0047C1FF",
        headline_text_color="&H00FFFFFF",
        use_callout_cards=True,
        max_callout_cards=5,
    ),
    "caption_news": StyleSpec(
        id="caption_news",
        display_name="Caption News / Jornalístico (Dossiê)",
        short_description=(
            "Cara de reportagem investigativa e manchete: banner forte no topo "
            "nos 3 primeiros segundos, legendas grandes em bloco com palavras-chave "
            "em amarelo/vermelho, cartões de fonte/dado, zooms frequentes de autoridade, "
            "trilha com pulso sutil e SFX jornalísticos."
        ),
        best_when=(
            "Notícias recentes, mudanças em leis/regras, análises de dados, "
            "números, política, economia ou vídeos de 'entenda o que aconteceu'."
        ),
        min_pause_to_cut=0.32,
        segment_pad_before=0.05,
        segment_pad_after=0.06,
        merge_gap=0.20,
        allow_punch_zoom=True,
        default_zoom_scale=1.12,
        max_zoom_events=14,
        zoom_cadence_seconds=3.8,
        eye_line_ratio=0.36,
        color_filter="eq=contrast=1.06:saturation=1.03",
        audio_denoise=True,
        default_music_db=-24.0,
        use_sfx=True,
        font_name="DejaVu Sans",
        font_size=60,
        bold=True,
        uppercase=True,
        max_words_per_chunk=3,
        max_chars_per_line=18,
        margin_v=470,
        border_style=1,
        outline_width=4.5,
        shadow_depth=3.0,
        primary_color="&H00FFFFFF",
        highlight_color="&H0015CCFA",    # amarelo manchete (#FACC15 em BGR)
        emphasis_color="&H004444EF",     # vermelho alerta (#EF4444 em BGR)
        outline_color="&H00000000",
        back_color="&H99000000",
        word_pop_animation=True,
        karaoke_highlight=True,
        use_headline_hook=True,
        headline_bg_color="&H1509090B",
        headline_accent_color="&H0015CCFA",
        headline_text_color="&H00FFFFFF",
        use_callout_cards=True,
        max_callout_cards=5,
    ),
    "dinamico_retencao": StyleSpec(
        id="dinamico_retencao",
        display_name="Dinâmico Alta Retenção (Tipografia Cinética)",
        short_description=(
            "Ritmo acelerado para público frio: jump-cuts secos sem pausas mortas, "
            "punch-in zooms muito frequentes (1.14x), legendas grandes palavra-por-palavra "
            "com efeito pop-in elástico, trilha energética e SFX."
        ),
        best_when=(
            "Vídeos curtos (15–40s), listas rápidas, ganchos provocativos, "
            "público frio no TikTok e máxima leitura no mudo."
        ),
        min_pause_to_cut=0.22,
        segment_pad_before=0.04,
        segment_pad_after=0.05,
        merge_gap=0.14,
        allow_punch_zoom=True,
        default_zoom_scale=1.14,
        max_zoom_events=16,
        zoom_cadence_seconds=3.0,
        eye_line_ratio=0.33,
        color_filter="eq=contrast=1.07:saturation=1.08",
        audio_denoise=True,
        default_music_db=-22.0,
        use_sfx=True,
        font_name="DejaVu Sans",
        font_size=68,
        bold=True,
        uppercase=True,
        max_words_per_chunk=3,
        max_chars_per_line=15,
        margin_v=520,
        border_style=1,
        outline_width=5.5,
        shadow_depth=3.5,
        primary_color="&H00FFFFFF",
        highlight_color="&H0045F9C0",    # verde-limão / neon vibrante (BGR)
        emphasis_color="&H0015CCFA",     # amarelo forte (BGR)
        outline_color="&H00000000",
        back_color="&HAA000000",
        word_pop_animation=True,
        karaoke_highlight=True,
        use_headline_hook=True,
        headline_bg_color="&H20000000",
        headline_accent_color="&H0045F9C0",
        headline_text_color="&H00FFFFFF",
        use_callout_cards=True,
        max_callout_cards=3,
    ),
}


def get_style_spec(style_id: StyleId) -> StyleSpec:
    """Retorna a especificação completa de um estilo pelo ID."""
    if style_id not in STYLE_CATALOG:
        raise ValueError(
            f"Estilo desconhecido: {style_id!r}. Opções válidas: {list(STYLE_CATALOG)}"
        )
    return STYLE_CATALOG[style_id]


def format_catalog_for_prompt() -> str:
    """Formata o catálogo de estilos em texto estruturado para o prompt do Gemini."""
    lines = []
    for spec in STYLE_CATALOG.values():
        lines.append(
            f"- `{spec.id}` ({spec.display_name}): {spec.short_description} "
            f"Ideal para: {spec.best_when} "
            f"(corta pausas > {spec.min_pause_to_cut}s, zoom={spec.default_zoom_scale}x a cada ~{spec.zoom_cadence_seconds:.0f}s, "
            f"headline={'sim' if spec.use_headline_hook else 'não'}, "
            f"cards=até {spec.max_callout_cards}, sfx={'sim' if spec.use_sfx else 'não'})."
        )
    return "\n".join(lines)
