"""Дообучение YOLO на собственной обучающей части (+ Kaggle) с сохранением весов, настроек и журнала.

Пример (компьютер с RTX 3070):
    python scripts/train.py --model yolo11s.pt --epochs 80 --batch 16 --device 0 --name y11s_e80
По умолчанию --aug hard: сильные фотометрические аугментации под «некрасивый» набор организаторов (src/fruitscan/augment.py).
Пример (Mac M5):
    python scripts/train.py --model yolo11s.pt --epochs 80 --batch 8 --device mps --name y11s_e80_mac

Что сохраняется в runs/<name>/:
  weights/best.pt, weights/last.pt — веса;
  args.yaml                        — все настройки запуска (пишет Ultralytics);
  results.csv, *.png               — журнал по эпохам и графики (пишет Ultralytics);
  train_meta.json                  — команда, железо, версии, хеш коммита, SHA-256 весов (пишем мы).
best.pt копируется в weights/best.pt — именно его использует приложение (если не указан --no-copy).
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitscan.augment import AUG_PRESETS, train_kwargs  # noqa: E402
from fruitscan.detector import hardware_info, pick_device  # noqa: E402


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "n/a"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_data_yaml(src: Path, dst: Path) -> Path:
    """Делает пути в data.yaml абсолютными — так Ultralytics найдёт данные независимо от ОС и папки запуска."""
    cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
    base = (ROOT / cfg.get("path", ".")).resolve()

    def fix(p):
        return [str(base / x) for x in p] if isinstance(p, list) else str(base / p)

    existing = []
    for p in (cfg["train"] if isinstance(cfg["train"], list) else [cfg["train"]]):
        if (base / p).exists():
            existing.append(p)
        else:
            print(f"[!] нет папки {base / p} — пропускаю её в train")
    cfg["train"] = fix(existing)
    cfg["val"] = fix(cfg["val"])
    cfg["path"] = str(base)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/data.yaml")
    ap.add_argument("--model", default="yolo11s.pt", help="стартовые веса (COCO), скачаются автоматически")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=20, help="остановка, если val не улучшается N эпох")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--no-copy", action="store_true", help="не копировать best.pt в weights/")
    ap.add_argument("--aug", default="hard", choices=sorted(AUG_PRESETS),
                    help="аугментации: hard — тёмные/пересвеченные кадры, размытие, шум, JPEG (набор организаторов «некрасивый»); default — как в Ultralytics")
    args = ap.parse_args()

    from ultralytics import YOLO, __version__ as ul_version

    device = pick_device(args.device)
    name = args.name or datetime.now().strftime("train_%Y%m%d_%H%M")
    data_yaml = resolve_data_yaml(ROOT / args.data, ROOT / "runs" / f"{name}_data.yaml")

    t0 = time.time()
    model = YOLO(args.model)
    model.train(
        data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        patience=args.patience, device=device, workers=args.workers, seed=args.seed,
        deterministic=True, project=str(ROOT / "runs"), name=name, exist_ok=False,
        **train_kwargs(args.aug),
    )
    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"

    meta = {
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "args": vars(args),
        "device": device,
        "hardware": hardware_info(device),
        "ultralytics": ul_version,
        "git_commit": git_commit(),
        "started": datetime.fromtimestamp(t0).isoformat(timespec="seconds"),
        "duration_min": round((time.time() - t0) / 60, 1),
        "data_yaml": str(data_yaml),
        "best_weights": str(best),
        "best_sha256": sha256(best),
    }
    (save_dir / "train_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.no_copy:
        (ROOT / "weights").mkdir(exist_ok=True)
        shutil.copy2(best, ROOT / "weights" / "best.pt")
        print(f"best.pt скопирован в weights/best.pt (SHA-256 {meta['best_sha256'][:12]}…)")
    print(f"Журнал и веса: {save_dir}")


if __name__ == "__main__":  # обязательно для Windows: загрузчик данных запускает дочерние процессы
    main()
