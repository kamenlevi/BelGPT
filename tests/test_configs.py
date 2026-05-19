from pathlib import Path

import yaml


def test_branch_config_loads():
    for cfg_path in ["training/configs/branch_qwen25_7b.yaml", "training/configs/branch_full.yaml"]:
        cfg = yaml.safe_load(Path(cfg_path).read_text())
        assert "model" in cfg and "optim" in cfg and "train" in cfg
        assert cfg["optim"]["lr"] > 0
        assert cfg["train"]["max_steps"] > 0


def test_merge_template_placeholders():
    cfg = yaml.safe_load(Path("training/configs/merge_ties_dare.yaml").read_text())
    assert cfg["merge_method"] in {"ties", "dare_ties", "linear", "model_stock"}
    assert isinstance(cfg["models"], list) and len(cfg["models"]) >= 1
