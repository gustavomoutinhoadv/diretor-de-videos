"""Testes dos modelos Pydantic, schemas Gemini e catálogo dos 4 estilos."""

import json
from pathlib import Path

from diretor_videos.config import SAFE_ZONE_BOTTOM
from diretor_videos.models import EditPlan, TrendRadar
from diretor_videos.styles import STYLE_CATALOG, format_catalog_for_prompt, get_style_spec


def test_all_four_styles_present_and_safe():
    expected = {"nativo_facetime", "clean_editorial", "caption_news", "dinamico_retencao"}
    assert set(STYLE_CATALOG.keys()) == expected
    for sid in expected:
        spec = get_style_spec(sid)
        assert spec.margin_v >= SAFE_ZONE_BOTTOM
        assert spec.min_pause_to_cut > 0
        assert spec.max_words_per_chunk >= 2


def test_prompt_catalog_includes_all_styles():
    prompt_text = format_catalog_for_prompt()
    for sid in STYLE_CATALOG:
        assert sid in prompt_text


def test_pydantic_schemas_export_clean_json():
    edit_schema = EditPlan.model_json_schema()
    trends_schema = TrendRadar.model_json_schema()
    assert "properties" in edit_schema
    assert "chosen_style" in edit_schema["properties"]
    assert "keep_segments" in edit_schema["properties"]
    assert "style_signals" in trends_schema["properties"]


def test_colab_notebook_is_valid_json_and_python():
    nb_path = Path(__file__).resolve().parents[1] / "colab" / "Diretor_de_Videos_Colab.ipynb"
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell["source"])
        compile(src, f"colab_cell_{idx}.py", "exec")
