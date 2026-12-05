"""Saturday experiment queue for the training PC: one command, runs unattended, safe to re-run.

Steps (each one is skipped when its result already exists, so after a stop just run it again):
1. Download Open Images V7 fruit images (scripts/download_openimages.py) if datasets/openimages_yolo is missing.
2. Write the cross-photographer lists (scripts/holdout_experiment.py -> datasets/holdout/).
3. Train (yolo11s/m/l, imgsz 640, same settings as the first runs, --no-copy):
   - ho_p2n, ho_p2n_oi, ho_n2p, ho_n2p_oi: train on one person's frames, test on the other's,
     without / with Open Images apple+pear images (does external data help on fruit we never shot?);
   - y11{s,m,l}_640_oi: final candidates = own train split + Open Images apple+pear (data/data_oi.yaml).
4. Evaluate every final candidate on own val (y11{s,m,l}_640 from the overnight queue and the *_oi runs),
   without and with test-time augmentation, threshold swept for the best macro F1 (own val only)
   -> reports/candidates.md; holdout table -> reports/holdout_experiment.md.

Nothing here changes config.yaml or weights/: the final model, TTA and threshold are chosen by a person
from these two tables, then frozen with scripts/evaluate.py --sweep --write-config.

    python scripts/run_experiments.py              # everything
    python scripts/run_experiments.py --dry-run    # only print what would run
    python scripts/run_experiments.py --runs ho_p2n ho_p2n_oi --epochs 1   # smoke test
    python scripts/run_experiments.py --runs y26l_640                      # optional YOLO26 run (not in the default queue)

YOLO26 (Ultralytics, Jan 2026) has an NMS-free head that needs more epochs on small datasets, so its runs get
200 epochs / patience 50, and they are evaluated three ways: NMS-free head, classic head + NMS, classic head + TTA
(TTA does not work with the NMS-free head).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
OI_DIR = ROOT / "datasets" / "openimages_yolo"
OI_LIST = ROOT / "datasets" / "holdout" / "oi_apple_pear.txt"
VAL_IMAGES = "datasets/own/val/images"
VAL_LABELS = "datasets/own/val/labels"


@dataclass(frozen=True)
class Run:
    name: str
    data: str  # data yaml, relative to the repo root
    model: str = "yolo11s.pt"
    batch: int = 16
    needs_oi: bool = False
    epochs: int | None = None    # None = --epochs
    patience: int = 40
    optional: bool = False       # only when named in --runs


TRAIN_QUEUE = [
    Run("ho_p2n", "datasets/holdout/p2n.yaml"),
    Run("ho_p2n_oi", "datasets/holdout/p2n_oi.yaml", needs_oi=True),
    Run("ho_n2p", "datasets/holdout/n2p.yaml"),
    Run("ho_n2p_oi", "datasets/holdout/n2p_oi.yaml", needs_oi=True),
    Run("y11s_640_oi", "data/data_oi.yaml", "yolo11s.pt", 16, needs_oi=True),
    Run("y11m_640_oi", "data/data_oi.yaml", "yolo11m.pt", 16, needs_oi=True),
    Run("y11l_640_oi", "data/data_oi.yaml", "yolo11l.pt", 8, needs_oi=True),
    Run("y26l_640", "data/data.yaml", "yolo26l.pt", 8, epochs=200, patience=50, optional=True),
    Run("y26l_640_oi", "data/data_oi.yaml", "yolo26l.pt", 8, needs_oi=True, epochs=200, patience=50, optional=True),
    Run("y26m_640", "data/data.yaml", "yolo26m.pt", 16, epochs=200, patience=50, optional=True),
]
# overnight runs (own train only) + the *_oi runs above
CANDIDATES = ["y11s_640", "y11m_640", "y11l_640", "y11s_640_oi", "y11m_640_oi", "y11l_640_oi",
              "y26l_640", "y26l_640_oi", "y26m_640"]
# (tta, end2end) settings evaluated per candidate; end2end None = the model's default head
YOLO11_MODES = [(False, None), (True, None)]
YOLO26_MODES = [(False, None), (False, False), (True, False)]


def eval_modes(run: str) -> list[tuple[bool, bool | None]]:
    return YOLO26_MODES if run.startswith("y26") else YOLO11_MODES


def train_cmd(run: Run, epochs: int) -> list[str]:
    return [PY, "scripts/train.py", "--data", run.data, "--model", run.model, "--imgsz", "640",
            "--epochs", str(run.epochs or epochs), "--patience", str(run.patience), "--batch", str(run.batch),
            "--name", run.name, "--no-copy"]


def eval_name(run: str, tta: bool, end2end: bool | None = None) -> str:
    return f"cand_{run}" + ("_nms" if end2end is False else "") + ("_tta" if tta else "")


def eval_cmd(run: str, tta: bool, end2end: bool | None = None) -> list[str]:
    cmd = [PY, "scripts/evaluate.py", "--name", eval_name(run, tta, end2end), "--images", VAL_IMAGES,
           "--labels", VAL_LABELS, "--weights", f"runs/{run}/weights/best.pt", "--tta", "on" if tta else "off",
           "--sweep"]
    if end2end is not None:
        cmd += ["--end2end", "on" if end2end else "off"]
    return cmd


def candidates_table(reports_dir: Path, runs: list[str]) -> str:
    """Markdown table of the cand_* reports: one row per (run, TTA), at each row's own best threshold."""
    lines = ["| run | head | TTA | conf | mAP50 | mAP50:95 | macro F1 | count MAE | banana R | pear P | ms/img |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for run in runs:
        for tta, end2end in eval_modes(run):
            path = reports_dir / f"{eval_name(run, tta, end2end)}_metrics.json"
            if not path.exists():
                continue
            head = "-" if not run.startswith("y26") else ("NMS" if end2end is False else "NMS-free")
            r = json.loads(path.read_text(encoding="utf-8"))
            pc = r["per_class"]
            speed = r.get("meta", {}).get("speed_ms_per_image", {}).get("mean_ms", "n/a")
            lines.append(f"| {run} | {head} | {'on' if tta else 'off'} | {r['conf_threshold']:.2f} | {r['map']['mAP50']:.3f} | "
                         f"{r['map']['mAP50_95']:.3f} | {r['macro_f1']:.3f} | {r['counting']['mae']:.3f} | "
                         f"{pc['banana']['recall']:.2f} | {pc['pear']['precision']:.2f} | {speed} |")
    return "\n".join(lines)


def run_step(cmd: list[str], dry: bool, failures: list[str], label: str) -> bool:
    print(f"\n=== {label}: {' '.join(cmd[1:])}", flush=True)
    if dry:
        return True
    t0 = time.time()
    code = subprocess.call(cmd, cwd=ROOT)
    print(f"=== {label}: exit {code}, {(time.time() - t0) / 60:.1f} min", flush=True)
    if code != 0:
        failures.append(label)
    return code == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=None, help="only these training runs (default: all)")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    failures: list[str] = []

    # 1-2. external data + lists
    if not any((OI_DIR / "images").glob("*.jpg")):
        run_step([PY, "scripts/download_openimages.py", "--max-pear", "600", "--max-other", "150"],
                 args.dry_run, failures, "download Open Images")
    run_step([PY, "scripts/holdout_experiment.py"], args.dry_run, failures, "holdout lists")

    # 3. training
    queue = [r for r in TRAIN_QUEUE if (r.name in args.runs if args.runs else not r.optional)]
    for run in queue:
        run_dir = ROOT / "runs" / run.name
        if (run_dir / "train_meta.json").exists():
            print(f"\n=== {run.name}: already trained, skipping")
            continue
        if run.needs_oi and not OI_LIST.exists() and not args.dry_run:
            print(f"\n=== {run.name}: no Open Images list ({OI_LIST}), skipping")
            failures.append(run.name)
            continue
        if run_dir.exists() and not args.dry_run:  # an interrupted earlier attempt: keep it, but out of the way
            run_dir.rename(run_dir.with_name(f"{run.name}_interrupted_{time.strftime('%H%M%S')}"))
        run_step(train_cmd(run, args.epochs), args.dry_run, failures, run.name)

    # 4. evaluation on own val (threshold swept on own val only; config.yaml is not touched)
    if not args.skip_eval:
        for run in CANDIDATES:
            if not (ROOT / "runs" / run / "weights" / "best.pt").exists() and not args.dry_run:
                print(f"\n=== {run}: no runs/{run}/weights/best.pt, not evaluated")
                continue
            for tta, end2end in eval_modes(run):
                if (ROOT / "reports" / f"{eval_name(run, tta, end2end)}_metrics.json").exists():
                    continue
                run_step(eval_cmd(run, tta, end2end), args.dry_run, failures, eval_name(run, tta, end2end))

    if not args.dry_run:
        (ROOT / "reports").mkdir(exist_ok=True)
        table = candidates_table(ROOT / "reports", CANDIDATES)
        (ROOT / "reports" / "candidates.md").write_text(
            "# Final candidates on own val (threshold swept per row, IoU 0.50)\n\n" + table + "\n", encoding="utf-8")
        print("\n" + table)
        run_step([PY, "scripts/holdout_experiment.py", "--report"], False, failures, "holdout report")
    print("\nFAILED: " + ", ".join(failures) if failures else "\nAll steps finished.")


if __name__ == "__main__":
    main()
