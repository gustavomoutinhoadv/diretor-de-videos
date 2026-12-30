"""Testes de geração de legendas .ASS nos 4 estilos e validação de safe zones."""

from diretor_videos.director import TimelineMapper
from diretor_videos.models import CalloutCard, EditPlan, KeepSegment, WordTimestamp
from diretor_videos.styles import STYLE_CATALOG
from diretor_videos.subtitles import (
    chunk_words,
    escape_ass_text,
    format_ass_time,
    generate_ass_subtitles,
    inspect_ass_safe_zones,
)


def test_ass_formatting_and_escaping():
    assert format_ass_time(0.0) == "0:00:00.00"
    assert format_ass_time(65.432) == "0:01:05.43"
    assert escape_ass_text("Olá {mundo}\nteste") == r"Olá \{mundo\}\Nteste"


def test_chunk_words_breaks_on_punctuation_and_limits():
    words = [
        WordTimestamp(word="Primeiro", start=0.0, end=0.3),
        WordTimestamp(word="ponto.", start=0.31, end=0.6),
        WordTimestamp(word="Agora", start=0.62, end=0.9),
        WordTimestamp(word="veja", start=0.91, end=1.1),
        WordTimestamp(word="isso", start=1.12, end=1.3),
        WordTimestamp(word="aqui", start=1.32, end=1.5),
    ]
    chunks = chunk_words(words, max_words=3, max_chars=24)
    assert len(chunks) == 3
    assert [w.word for w in chunks[0]] == ["Primeiro", "ponto."]


def test_generate_ass_all_styles_pass_safe_zones(tmp_path):
    words = [
        WordTimestamp(word="Atenção:", start=0.2, end=0.6),
        WordTimestamp(word="essa", start=0.62, end=0.85),
        WordTimestamp(word="mudança", start=0.87, end=1.30),
        WordTimestamp(word="afeta", start=1.32, end=1.65),
        WordTimestamp(word="você", start=1.67, end=2.05),
        WordTimestamp(word="hoje.", start=2.07, end=2.50),
        WordTimestamp(word="Veja", start=3.80, end=4.10),
        WordTimestamp(word="os", start=4.12, end=4.25),
        WordTimestamp(word="números.", start=4.27, end=4.75),
    ]
    segs = [KeepSegment(start=0.1, end=5.0)]
    mapper = TimelineMapper(segs)

    for style_id in STYLE_CATALOG:
        plan = EditPlan(
            chosen_style=style_id,
            style_rationale="Teste automatizado.",
            content_category="teste",
            headline_hook="MUDANÇA IMPORTANTE HOJE",
            keep_segments=segs,
            emphasis_words=["mudança", "números"],
            callout_cards=[CalloutCard(start=3.7, end=4.9, text="3 dados chave", badge="DADO")],
        )
        ass_file = tmp_path / f"{style_id}.ass"
        generate_ass_subtitles(plan, words, mapper, ass_file)
        assert ass_file.exists()
        ok, detail = inspect_ass_safe_zones(ass_file)
        assert ok, f"{style_id} falhou safe zones: {detail}"
        text = ass_file.read_text(encoding="utf-8")
        assert "Dialogue:" in text
        if style_id == "caption_news":
            assert "DESTAQUE" in text
            assert "MUDANÇA IMPORTANTE HOJE" in text
        if style_id == "nativo_facetime":
            assert "MUDANÇA IMPORTANTE HOJE" not in text
