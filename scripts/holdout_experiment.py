"""Cross-photographer check: train on one person's scenes, test on the other person's scenes.

Why: our own val split shares the *same physical fruits* with train (we each had only a few apples, pears,
oranges and bananas), so it overestimates how well the model handles fruit it has never seen, like the
organizers' photos. Training on Platon's scenes and testing on Nikita's (and the other way round) gives
new fruits, a new home and a new phone in the test part. We use it to decide whether extra training data
(Open Images pears and apples) helps on unfamiliar fruit. It is an experiment only: the submitted model is
trained on the normal train split (data/data.yaml), or on it plus the same Open Images list (data/data_oi.yaml)
if this experiment shows a gain. scripts/run_experiments.py runs all of it in one go.

Steps (after scripts/split_by_scene.py, which writes the oriented images to datasets/own):
    python scripts/download_openimages.py --max-pear 600 --max-other 150   # only for the "+oi" variants
    python scripts/holdout_experiment.py                                    # lists + yaml in datasets/holdout/
    python scripts/train.py --data datasets/holdout/p2n.yaml    --name ho_p2n    --no-copy
    python scripts/train.py --data datasets/holdout/p2n_oi.yaml --name ho_p2n_oi --no-copy
    python scripts/holdout_experiment.py --report                           # table from runs/ho_*/results.csv

Open Images: only images whose boxes are all apple/pear are used. Its "orange" and "banana" boxes include
grapefruit, lemons, orange slices and banana slices, which our rules do not count.
"""

import argparse
import csv
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitscan.classes import CLASS_NAMES  # noqa: E402

KEEP_EXTERNAL = {0, 2}  # apple, pear


def owners(shot_list: Path) -> dict[str, str]:
    with open(shot_list, newline="", encoding="utf-8") as f:
        return {r["scene_id"].strip(): r["owner"].strip() for r in csv.DictReader(f)}


def scene_of(file_name: str, scene_ids) -> str | None:
    stem = Path(file_name).stem
    return next((s for s in scene_ids if stem.startswith(s + "_")), None)


def frames_by_owner(own_dir: Path, owner_of: dict[str, str]) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    for part in ("train", "val"):
        for img in sorted((own_dir / part / "images").glob("*.jpg")):
            sid = scene_of(img.name, owner_of)
            if sid is None:
                raise SystemExit(f"{img.name}: scene not in data/shot_list.csv")
            out.setdefault(owner_of[sid], []).append(img.resolve())
    return out


def external_apple_pear(ext_dir: Path) -> list[Path]:
    """Open Images frames whose labels are non-empty and contain only apple/pear boxes."""
    keep = []
    for img in sorted((ext_dir / "images").glob("*.jpg")):
        lab = ext_dir / "labels" / f"{img.stem}.txt"
        if not lab.exists():
            continue
        classes = {int(line.split()[0]) for line in lab.read_text(encoding="utf-8").splitlines() if line.strip()}
        if classes and classes <= KEEP_EXTERNAL:
            keep.append(img.resolve())
    return keep


def write_list(path: Path, images: list[Path]) -> Path:
    path.write_text("".join(f"{p.as_posix()}\n" for p in images), encoding="utf-8")
    return path


def write_yaml(path: Path, train: list[Path], val: Path) -> None:
    cfg = {"path": str(path.parent.resolve()), "train": [str(p.resolve()) for p in train], "val": str(val.resolve()),
           "names": dict(enumerate(CLASS_NAMES))}
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")


def best_row(results_csv: Path) -> dict:
    with open(results_csv, newline="", encoding="utf-8") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    return max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))


def report(runs_dir: Path) -> str:
    lines = ["| run | best epoch | precision | recall | mAP50 | mAP50:95 |", "|---|---|---|---|---|---|"]
    for res in sorted(runs_dir.glob("ho_*/results.csv")):
        b = best_row(res)
        lines.append(f"| {res.parent.name} | {b['epoch']} | {float(b['metrics/precision(B)']):.3f} | "
                     f"{float(b['metrics/recall(B)']):.3f} | {float(b['metrics/mAP50(B)']):.3f} | "
                     f"{float(b['metrics/mAP50-95(B)']):.3f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", default="datasets/own")
    ap.add_argument("--external", default="datasets/openimages_yolo")
    ap.add_argument("--shot-list", default="data/shot_list.csv")
    ap.add_argument("--out", default="datasets/holdout")
    ap.add_argument("--report", action="store_true", help="print the results table of runs/ho_*")
    args = ap.parse_args()

    if args.report:
        table = report(ROOT / "runs")
        print(table)
        (ROOT / "reports").mkdir(exist_ok=True)
        (ROOT / "reports" / "holdout_experiment.md").write_text(table + "\n", encoding="utf-8")
        return

    by_owner = frames_by_owner(ROOT / args.own, owners(ROOT / args.shot_list))
    if len(by_owner) != 2 or "Nikita" not in by_owner:
        raise SystemExit(f"expected scenes of exactly two people, got {sorted(by_owner)}")
    other = next(o for o in by_owner if o != "Nikita")  # Platon (called "Friend" in data/shot_list.csv)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    nik = write_list(out / "nikita.txt", by_owner["Nikita"])
    pla = write_list(out / "platon.txt", by_owner[other])
    ext = external_apple_pear(ROOT / args.external)
    oi = write_list(out / "oi_apple_pear.txt", ext) if ext else None

    write_yaml(out / "p2n.yaml", [pla], nik)
    write_yaml(out / "n2p.yaml", [nik], pla)
    if oi:
        write_yaml(out / "p2n_oi.yaml", [pla, oi], nik)
        write_yaml(out / "n2p_oi.yaml", [nik, oi], pla)
    print(f"Nikita: {len(by_owner['Nikita'])} frames, Platon: {len(by_owner[other])} frames, "
          f"Open Images apple/pear: {len(ext)} frames" + ("" if ext else " (run download_openimages.py for +oi)"))
    print(f"Written to {out}")


if __name__ == "__main__":
    main()
