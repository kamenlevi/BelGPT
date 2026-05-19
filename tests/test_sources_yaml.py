from pathlib import Path

import yaml


def test_sources_yaml_well_formed():
    cfg = yaml.safe_load(Path("data/sources.yaml").read_text())
    assert "belarusian_primary" in cfg
    assert "replay" in cfg
    for group in ("belarusian_primary", "replay"):
        for entry in cfg[group]:
            assert "id" in entry and "kind" in entry and "stage" in entry, entry
            assert entry["kind"] in {"hf", "hf_lang", "url", "git"}, entry["kind"]


def test_stage_consistency():
    cfg = yaml.safe_load(Path("data/sources.yaml").read_text())
    for entry in cfg["belarusian_primary"]:
        assert entry["stage"] == "primary", entry
    for entry in cfg["replay"]:
        assert entry["stage"] == "replay", entry
