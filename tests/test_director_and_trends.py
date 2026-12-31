"""Testes do Diretor, TimelineMapper, Transcribe UTF-8 e Radar de Tendências."""

from types import SimpleNamespace

from diretor_videos.config import DirectorConfig
from diretor_videos.director import (
    TimelineMapper,
    heuristic_edit_plan,
    sanitize_edit_plan,
)
from diretor_videos.models import EditPlan, KeepSegment, Transcript, WordTimestamp, ZoomEvent
from diretor_videos.transcriber import extract_words_from_gemini_response
from diretor_videos.trends import fetch_live_trends, get_baseline_trends


def _sample_words() -> list[WordTimestamp]:
    return [
        WordTimestamp(word="Atenção:", start=0.80, end=1.20),
        WordTimestamp(word="nova", start=1.22, end=1.50),
        WordTimestamp(word="lei", start=1.52, end=1.80),
        WordTimestamp(word="mudou", start=1.82, end=2.20),
        # Pausa longa de 2.0s (ex.: erro / respiração)
        WordTimestamp(word="hoje", start=4.20, end=4.55),
        WordTimestamp(word="mesmo.", start=4.57, end=5.00),
    ]


def test_timeline_mapper_remaps_words_across_cut():
    segs = [
        KeepSegment(start=0.75, end=2.25, reason="gancho"),
        KeepSegment(start=4.15, end=5.05, reason="fechamento"),
    ]
    mapper = TimelineMapper(segs)
    assert abs(mapper.total_duration - 2.40) < 0.01

    remapped = mapper.remap_words(_sample_words())
    assert len(remapped) == 6
    # Primeira palavra estava em 0.80s (0.05s após raw_start=0.75) -> edit_start=0.05
    assert abs(remapped[0].start - 0.05) < 0.02
    # Palavra "hoje" estava em 4.20s (0.05s após 4.15) -> 1.50 + 0.05 = 1.55
    assert abs(remapped[4].start - 1.55) < 0.02


def test_extract_words_handles_utf8_byte_offsets():
    # "Atenção não" tem bytes multi-byte UTF-8 ("ç", "ã")
    text = "Atenção não"
    raw = text.encode("utf-8")
    idx_end_1 = len("Atenção".encode("utf-8"))
    idx_start_2 = len("Atenção ".encode("utf-8"))
    idx_end_2 = len(raw)

    fake_resp = SimpleNamespace(
        output_text=text,
        steps=[
            SimpleNamespace(
                content=[
                    SimpleNamespace(
                        text=text,
                        annotations=[
                            SimpleNamespace(
                                type="word_info",
                                text=None,
                                start_index=0,
                                end_index=idx_end_1,
                                start_offset="0.100s",
                                end_offset="0.550s",
                            ),
                            SimpleNamespace(
                                type="word_info",
                                text=None,
                                start_index=idx_start_2,
                                end_index=idx_end_2,
                                start_offset="0.600s",
                                end_offset="0.950s",
                            ),
                        ],
                    )
                ]
            )
        ],
    )
    full, words = extract_words_from_gemini_response(fake_resp)
    assert full == "Atenção não"
    assert [w.word for w in words] == ["Atenção", "não"]
    assert words[0].start == 0.1
    assert words[1].end == 0.95


def test_heuristic_director_picks_style_by_content():
    trends = get_baseline_trends()
    news_t = Transcript(
        full_text="Atenção: nova lei mudou hoje mesmo e impacta 50% das empresas.",
        duration=12.0,
        words=_sample_words(),
    )
    plan = heuristic_edit_plan(news_t, trends)
    assert plan.chosen_style == "caption_news"
    assert len(plan.keep_segments) == 2  # pausa de 2s foi cortada

    tutorial_t = Transcript(
        full_text="Primeiro passo dessa estratégia para gravar melhor no celular.",
        duration=20.0,
        words=_sample_words(),
    )
    plan_tut = heuristic_edit_plan(tutorial_t, trends)
    assert plan_tut.chosen_style == "clean_editorial"


def test_sanitize_removes_zooms_and_headline_for_nativo_style():
    transcript = Transcript(full_text="Opinião sincera.", duration=10.0, words=_sample_words())
    raw = EditPlan(
        chosen_style="nativo_facetime",
        style_rationale="Conversa direta.",
        content_category="opiniao",
        headline_hook="NÃO DEVERIA APARECER",
        keep_segments=[KeepSegment(start=0.5, end=5.5)],
        zoom_events=[ZoomEvent(start=1.0, end=3.0, scale=1.15)],
        emphasis_words=["Atenção!"],
    )
    clean = sanitize_edit_plan(raw, transcript, editing_preference="organico")
    assert clean.chosen_style == "nativo_facetime"
    assert clean.headline_hook is None
    assert clean.zoom_events == []
    assert clean.emphasis_words == ["atenção"]


def test_sanitize_upgrades_nativo_to_clean_editorial_when_produzido_and_adds_motion():
    words = [
        WordTimestamp(word=f"palavra{i}", start=i * 0.4, end=i * 0.4 + 0.35)
        for i in range(45)
    ]
    transcript = Transcript(
        full_text=" ".join(w.word for w in words),
        duration=20.0,
        words=words,
    )
    raw = EditPlan(
        chosen_style="nativo_facetime",
        style_rationale="Conversa direta.",
        content_category="opiniao",
        keep_segments=[KeepSegment(start=0.0, end=18.0)],
        zoom_events=[],
    )
    clean = sanitize_edit_plan(raw, transcript, editing_preference="produzido", motion_intensity="alto")
    assert clean.chosen_style == "clean_editorial"
    # Cadência automática garante múltiplos movimentos de câmera em 18s de vídeo
    assert len(clean.zoom_events) >= 2


def test_trends_cache_roundtrip(tmp_path):
    cache_file = tmp_path / "trends.json"
    cfg = DirectorConfig(
        gemini_api_key=None,
        enable_live_trends=False,
        trends_cache_path=cache_file,
    )
    radar = fetch_live_trends(cfg)
    assert radar.source == "baseline_curado_2026"
    assert len(radar.style_signals) == 4
