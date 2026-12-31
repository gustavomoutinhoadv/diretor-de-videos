"""Modelos Pydantic usados em todo o pipeline e nos Structured Outputs do Gemini."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

StyleId = Literal[
    "nativo_facetime",
    "clean_editorial",
    "caption_news",
    "dinamico_retencao",
]


class WordTimestamp(BaseModel):
    """Uma palavra transcrita com marcação exata de início e fim (em segundos)."""

    word: str = Field(description="Texto da palavra falada.")
    start: float = Field(ge=0.0, description="Início da palavra em segundos.")
    end: float = Field(ge=0.0, description="Fim da palavra em segundos.")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("end")
    @classmethod
    def _ensure_end_ge_start(cls, v: float, info) -> float:
        start = info.data.get("start", 0.0)
        return max(v, start + 0.02)


class Transcript(BaseModel):
    """Transcrição completa do vídeo cru com palavras e métricas de ritmo."""

    full_text: str = Field(description="Texto completo transcrito.")
    language: str = Field(default="pt-BR")
    duration: float = Field(ge=0.0, description="Duração total do áudio original em segundos.")
    words: list[WordTimestamp] = Field(default_factory=list)
    backend: str = Field(default="gemini-transcribe-1")

    @property
    def words_per_minute(self) -> float:
        if self.duration <= 0 or not self.words:
            return 0.0
        active_duration = max(1.0, self.words[-1].end - self.words[0].start)
        return round((len(self.words) / active_duration) * 60.0, 1)

    @property
    def long_pauses_count(self) -> int:
        count = 0
        for prev, curr in zip(self.words, self.words[1:]):
            if (curr.start - prev.end) >= 0.55:
                count += 1
        return count


class StyleTrendSignal(BaseModel):
    """Sinal de performance atual de um estilo de edição nas redes sociais."""

    style_id: StyleId = Field(description="Identificador do estilo de acabamento.")
    instagram_reels_score: int = Field(
        ge=1, le=10, description="Força da tendência no Instagram Reels (1 a 10)."
    )
    tiktok_score: int = Field(
        ge=1, le=10, description="Força da tendência no TikTok (1 a 10)."
    )
    best_for: str = Field(
        description="Tipos de assunto/tom em que este estilo performa melhor hoje."
    )
    visual_notes: str = Field(
        description="Boas práticas visuais recentes para este estilo."
    )


class TrendRadar(BaseModel):
    """Resumo estruturado das tendências recentes de edição no Instagram Reels e TikTok."""

    updated_at: str = Field(description="Data ISO (YYYY-MM-DD) da coleta.")
    source: str = Field(
        default="gemini_google_search",
        description="Origem dos dados (pesquisa ao vivo ou baseline curado).",
    )
    summary_instagram: str = Field(
        description="Resumo direto do que está performando melhor no Instagram Reels agora."
    )
    summary_tiktok: str = Field(
        description="Resumo direto do que está performando melhor no TikTok agora."
    )
    key_editing_rules: list[str] = Field(
        default_factory=list,
        description="Regras práticas de edição que aumentam retenção nas duas redes hoje.",
    )
    avoid_patterns: list[str] = Field(
        default_factory=list,
        description="Padrões saturados que derrubam retenção ou parecem artificiais.",
    )
    style_signals: list[StyleTrendSignal] = Field(
        default_factory=list,
        description="Avaliação atual de cada um dos 4 estilos disponíveis.",
    )


class KeepSegment(BaseModel):
    """Trecho do vídeo cru que deve ser mantido na edição final (descartando erros/pausas)."""

    start: float = Field(ge=0.0, description="Início do trecho no vídeo cru (segundos).")
    end: float = Field(gt=0.0, description="Fim do trecho no vídeo cru (segundos).")
    reason: str = Field(
        default="fala_limpa",
        description="Motivo curto (ex.: gancho, desenvolvimento, take_final_limpo).",
    )


class ZoomEvent(BaseModel):
    """Momento de punch-in zoom (aproximação suave ou corte de escala) para retenção."""

    start: float = Field(
        ge=0.0,
        description="Início no vídeo cru (segundos) onde o zoom deve entrar.",
    )
    end: float = Field(
        gt=0.0,
        description="Fim no vídeo cru (segundos) onde o zoom volta ao normal.",
    )
    scale: float = Field(
        default=1.10,
        ge=1.02,
        le=1.22,
        description="Fator de aproximação (ex.: 1.08 a 1.15).",
    )
    reason: str = Field(default="enfase", description="Por que dar zoom neste trecho.")


class CalloutCard(BaseModel):
    """Cartão de texto editorial ou selo de dado/fonte exibido no topo da tela."""

    start: float = Field(ge=0.0, description="Início no vídeo cru (segundos).")
    end: float = Field(gt=0.0, description="Fim no vídeo cru (segundos).")
    text: str = Field(description="Texto curto (máx. 6 palavras) para reforço visual.")
    badge: Optional[str] = Field(
        default=None,
        description="Etiqueta opcional curta (ex.: 'DADO', 'PONTO 1', 'FONTE').",
    )


class EditPlan(BaseModel):
    """Plano completo de direção e edição gerado pelo Gemini (EDL estruturado)."""

    chosen_style: StyleId = Field(
        description="Estilo de acabamento escolhido entre os 4 disponíveis."
    )
    style_rationale: str = Field(
        description="Explicação objetiva (2-3 frases) ligando o conteúdo falado às tendências atuais de Instagram e TikTok."
    )
    content_category: str = Field(
        description="Categoria do vídeo (ex.: opiniao, noticia_analise, tutorial_lista, bastidores, dica_rapida)."
    )
    detected_mistakes_removed: list[str] = Field(
        default_factory=list,
        description="Lista curta dos erros de fala, repetições ou pausas mortas que o Diretor removeu.",
    )
    headline_hook: Optional[str] = Field(
        default=None,
        description="Manchete curta de abertura (máx. 7 palavras) para os primeiros 3s, se o estilo escolhido usar.",
    )
    keep_segments: list[KeepSegment] = Field(
        description="Trechos do vídeo cru a manter em ordem cronológica (já sem erros de gravação nem silêncios longos)."
    )
    zoom_events: list[ZoomEvent] = Field(
        default_factory=list,
        description="Momentos estratégicos de punch-in zoom para quebrar padrão visual.",
    )
    emphasis_words: list[str] = Field(
        default_factory=list,
        description="Palavras-chave faladas que devem ganhar cor de destaque na legenda.",
    )
    callout_cards: list[CalloutCard] = Field(
        default_factory=list,
        description="Até 5 cartões rápidos de destaque (usados em Clean Editorial ou Caption News).",
    )
    selected_music_track: Optional[str] = Field(
        default=None,
        description="Nome exato do arquivo de trilha escolhido da pasta 04_Trilhas (ou 'none' se sem música).",
    )
    music_mood: str = Field(
        default="editorial_suave",
        description="Clima musical recomendado para o fundo (ex.: editorial_suave, jornalistico_pulso, dinamico_leve).",
    )
    target_platform_notes: str = Field(
        default="",
        description="Dica rápida de publicação/gancho para Instagram Reels e TikTok.",
    )


class QCItem(BaseModel):
    """Um item verificado pela auto-auditoria de qualidade."""

    check: str
    passed: bool
    detail: str


class QCReport(BaseModel):
    """Relatório final de auto-auditoria (Quality Control) do vídeo renderizado."""

    passed: bool
    output_path: str
    width: int
    height: int
    fps: float
    original_duration: float
    final_duration: float
    time_saved_seconds: float
    measured_lufs: Optional[float] = None
    checks: list[QCItem] = Field(default_factory=list)


class PipelineResult(BaseModel):
    """Resultado completo do processamento de um vídeo pelo robô."""

    input_video: str
    output_video: str
    subtitle_path: str
    plan_path: str
    report_path: str
    chosen_style: StyleId
    style_rationale: str
    music_track_used: Optional[str] = None
    eye_contact_note: Optional[str] = None
    qc: QCReport
