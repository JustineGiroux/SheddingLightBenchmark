import json

from shedding_light.data import find_results_file
from shedding_light.models import MODELS, RESULT_KINDS, display_name, model_id_from_filename


def test_registry_has_16_parseable_ids():
    assert len(MODELS) == 16
    for model_id in MODELS:
        assert " " not in model_id and "_" not in model_id and "/" not in model_id
        assert "[" not in model_id and "(" not in model_id


def test_model_id_roundtrip():
    for model_id in MODELS:
        for kind in RESULT_KINDS:
            assert model_id_from_filename(f"{model_id}_{kind}_light_directions.json") == model_id
    assert display_name("FLUX.1-Fill-dev") == "FLUX.1 Fill [dev]"
    assert display_name("unknown-model") == "unknown-model"


def test_find_results_file_distinguishes_probe_kinds(tmp_path):
    model_dir = tmp_path / "FLUX.1-Fill-dev"
    model_dir.mkdir()
    probe = model_dir / "FLUX.1-Fill-dev_probe_light_directions.json"
    chrome = model_dir / "FLUX.1-Fill-dev_chrome_pos_probe_light_directions.json"
    probe.write_text(json.dumps([]))
    chrome.write_text(json.dumps([]))
    assert find_results_file(model_dir, "probe") == probe
    assert find_results_file(model_dir, "chrome_pos_probe") == chrome


def test_find_results_file_accepts_evaluate_output(tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    assert find_results_file(results_dir, "probe") is None
    ldo = results_dir / "light_directions.json"
    ldo.write_text(json.dumps([]))
    assert find_results_file(results_dir, "probe") == ldo
    assert find_results_file(results_dir, "chrome_pos_probe") == ldo
    assert find_results_file(ldo, "probe") == ldo
