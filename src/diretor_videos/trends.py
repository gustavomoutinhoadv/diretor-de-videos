"""Radar de Tendências ao vivo (Instagram Reels + TikTok) via Gemini + Google Search."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Optional

from .config import DirectorConfig
from .models import StyleTrendSignal, TrendRadar
from .styles import format_catalog_for_prompt


def get_baseline_trends() -> TrendRadar:
    """Baseline curado de tendências atuais (usado como fallback offline)."""
    return TrendRadar(
        updated_at=date.today().isoformat(),
        source="baseline_curado_2026",
        summary_instagram=(
            "Instagram Reels premia autenticidade de alta confiança (estilo FaceTime/Hyper-Personal "
            "para opiniões e bastidores) e estética limpa (Clean Editorial / Caption News) para conteúdo "
            "educativo e informativo. Ganchos visuais nos primeiros 1,5s e legibilidade no mudo são decisivos."
        ),
        summary_tiktok=(
            "TikTok favorece retenção imediata no primeiro segundo, cortes enxutos sem pausas mortas, "
            "títulos claros que contextualizam o assunto na hora e linguagem direta. Excesso de efeitos "
            "genéricos e emojis poluídos reduzem a credibilidade."
        ),
        key_editing_rules=[
            "Entrar direto na frase mais forte nos primeiros 1,5s (cortar saudações como 'oi pessoal, tudo bem').",
            "Projetar para assistir no mudo: legenda legível e gancho visual claro dentro das safe zones.",
            "Usar cortes de ritmo (jump-cuts) e punch-in zooms sutis (1.08x-1.14x) apenas para enfatizar viradas de raciocínio.",
            "Adequar o nível de edição ao tom da fala: opinião íntima pede estilo Nativo; fatos/notícias pedem Caption News; ensino estruturado pede Clean Editorial; dica curta de impacto pede Dinâmico Alta Retenção.",
            "Evitar músicas altas disputando com a voz; priorizar voz limpa e nivelada em -14 LUFS.",
        ],
        avoid_patterns=[
            "Over-editing artificial com transições exageradas e excesso de emojis piscando a cada palavra.",
            "Legendas posicionadas muito embaixo ou à direita (cobertas pelos botões do Reels/TikTok).",
            "Aberturas lentas com pausa silenciosa antes da primeira palavra.",
            "Cortes bruscos no meio de sílabas sem respiro mínimo de áudio.",
        ],
        style_signals=[
            StyleTrendSignal(
                style_id="nativo_facetime",
                instagram_reels_score=10,
                tiktok_score=9,
                best_for="Opinião direta, desabafo, bastidores, conselhos pessoais, visão de bastidor.",
                visual_notes="Cortes leves mantendo naturalidade, zero zoom agressivo, legenda limpa estilo app.",
            ),
            StyleTrendSignal(
                style_id="clean_editorial",
                instagram_reels_score=9,
                tiktok_score=8,
                best_for="Conteúdo educativo, autoridade profissional, explicações passo a passo, dicas estratégicas.",
                visual_notes="Tipografia limpa, zooms discretos (1.08x) em ideias-chave e cartões minimalistas.",
            ),
            StyleTrendSignal(
                style_id="caption_news",
                instagram_reels_score=9,
                tiktok_score=9,
                best_for="Notícias recentes, leis/mudanças, dados, números, análises de atualidades e alertas.",
                visual_notes="Manchete curta no topo nos 3s iniciais, destaque amarelo/vermelho em palavras-chave e selos de dado/fonte.",
            ),
            StyleTrendSignal(
                style_id="dinamico_retencao",
                instagram_reels_score=8,
                tiktok_score=10,
                best_for="Vídeos curtos (15-40s), listas rápidas, quebra de mitos, ganchos fortes para público frio.",
                visual_notes="Jump-cuts secos, punch-in zoom 1.14x em cada virada e legenda grande palavra-por-palavra.",
            ),
        ],
    )


def _load_fresh_cache(cache_path: Optional[Path], ttl_days: int) -> Optional[TrendRadar]:
    if not cache_path or not cache_path.exists():
        return None
    try:
        radar = TrendRadar.model_validate_json(cache_path.read_text(encoding="utf-8"))
        cached_date = datetime.fromisoformat(radar.updated_at).date()
        if (date.today() - cached_date).days <= ttl_days:
            return radar
    except Exception:
        return None
    return None


def _save_cache(cache_path: Optional[Path], radar: TrendRadar) -> None:
    if not cache_path:
        return
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            radar.model_dump_json(indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def fetch_live_trends(
    config: DirectorConfig,
    force_refresh: bool = False,
) -> TrendRadar:
    """Pesquisa tendências recentes de edição para Instagram Reels e TikTok usando Gemini + Google Search."""
    if not force_refresh:
        cached = _load_fresh_cache(config.trends_cache_path, config.trends_cache_ttl_days)
        if cached is not None:
            return cached

    api_key = config.resolve_api_key()
    if not config.enable_live_trends or not api_key:
        return get_baseline_trends()

    try:
        from google import genai

        today_str = date.today().isoformat()
        client = genai.Client(api_key=api_key)
        prompt = f"""
Hoje é {today_str}. Pesquise na web as tendências MAIS RECENTES (últimos 90 dias) de
edição de vídeos talking-head (pessoa falando direto para a câmera) para Instagram Reels
e TikTok (no Brasil e globalmente).

Avalie especificamente o desempenho atual destes 4 estilos de acabamento que o nosso robô possui:
{format_catalog_for_prompt()}

Retorne um JSON estrito no schema solicitado com:
- `updated_at`: "{today_str}"
- `source`: "gemini_google_search"
- `summary_instagram` e `summary_tiktok` objetivos e atuais
- `key_editing_rules` (4 a 6 regras práticas de edição de alta retenção agora)
- `avoid_patterns` (3 a 5 padrões saturados para evitar)
- `style_signals` contendo EXATAMENTE os 4 estilos (`nativo_facetime`, `clean_editorial`, `caption_news`, `dinamico_retencao`) com notas de 1 a 10 para Instagram Reels e TikTok.
""".strip()

        interaction = client.interactions.create(
            model=config.director_model,
            input=prompt,
            tools=[{"type": "google_search"}],
            generation_config={"thinking_level": "medium"},
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": TrendRadar.model_json_schema(),
            },
        )
        radar = TrendRadar.model_validate_json(interaction.output_text)
        radar.updated_at = today_str
        radar.source = "gemini_google_search"
        _save_cache(config.trends_cache_path, radar)
        return radar
    except Exception:
        # Fallback seguro caso haja erro de rede, cota ou pesquisa indisponível
        baseline = get_baseline_trends()
        _save_cache(config.trends_cache_path, baseline)
        return baseline
