"""scripts/run_experiments.py: queue contents and the candidates table."""

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_experiments", ROOT / "scripts" / "run_experiments.py")
rx = importlib.util.module_from_spec(spec)
sys.modules["run_experiments"] = rx  # dataclasses need the module registered
spec.loader.exec_module(rx)


def test_queue_never_trains_on_val_and_never_overwrites_weights():
    for run in rx.TRAIN_QUEUE:
        cmd = rx.train_cmd(run, 150)
        assert "--no-copy" in cmd  # weights/best.pt is chosen by a person, not by the queue
        assert (ROOT / run.data).exists() or run.data.startswith("datasets/holdout/")
    assert {r.name for r in rx.TRAIN_QUEUE if r.needs_oi} >= {"ho_p2n_oi", "ho_n2p_oi", "y11s_640_oi"}


def test_data_oi_yaml_uses_own_val_and_apple_pear_list():
    import yaml

    cfg = yaml.safe_load((ROOT / "data" / "data_oi.yaml").read_text(encoding="utf-8"))
    base = yaml.safe_load((ROOT / "data" / "data.yaml").read_text(encoding="utf-8"))
    assert cfg["val"] == base["val"] == "own/val/images"
    assert cfg["train"] == ["own/train/images", "holdout/oi_apple_pear.txt"]
    assert not any("openimages" in p for p in base["train"])  # default training stays own data only


def test_eval_sweeps_on_own_val_only():
    cmd = rx.eval_cmd("y11s_640", tta=True)
    assert cmd[cmd.index("--images") + 1] == "datasets/own/val/images"
    assert "--write-config" not in cmd and "--tta" in cmd and cmd[cmd.index("--tta") + 1] == "on"
    assert "org" not in rx.eval_name("y11s_640", True)


def test_candidates_table(tmp_path):
    pc = {c: {"precision": 0.7, "recall": 0.5, "f1": 0.6} for c in ("apple", "banana", "pear", "orange")}
    rep = {"conf_threshold": 0.45, "map": {"mAP50": 0.8, "mAP50_95": 0.55}, "macro_f1": 0.79,
           "counting": {"mae": 0.25}, "per_class": pc, "meta": {"speed_ms_per_image": {"mean_ms": 12.3}}}
    (tmp_path / "cand_y11s_640_tta_metrics.json").write_text(json.dumps(rep), encoding="utf-8")
    table = rx.candidates_table(tmp_path, ["y11s_640", "y11m_640"])
    rows = table.splitlines()[2:]
    assert rows == ["| y11s_640 | - | on | 0.45 | 0.800 | 0.550 | 0.790 | 0.250 | 0.50 | 0.70 | 12.3 |"]


def test_yolo26_runs_are_optional_and_evaluated_three_ways():
    optional = {r.name for r in rx.TRAIN_QUEUE if r.optional}
    assert optional and all(n.startswith("y26") for n in optional)
    y26 = next(r for r in rx.TRAIN_QUEUE if r.name == "y26l_640")
    cmd = rx.train_cmd(y26, 150)
    assert cmd[cmd.index("--epochs") + 1] == "200" and cmd[cmd.index("--patience") + 1] == "50"
    assert rx.eval_modes("y26l_640") == [(False, None), (False, False), (True, False)]
    assert rx.eval_modes("y11l_640") == [(False, None), (True, None)]
    assert rx.eval_name("y26l_640", True, False) == "cand_y26l_640_nms_tta"
    nms = rx.eval_cmd("y26l_640", False, False)
    assert nms[nms.index("--end2end") + 1] == "off"
    assert "--end2end" not in rx.eval_cmd("y11l_640", True)
