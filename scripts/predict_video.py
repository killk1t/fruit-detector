"""Подсчёт фруктов в видео: каждый физический фрукт — один раз (см. src/fruitscan/video.py).

    python scripts/predict_video.py --video clip.mp4 [--out reports/video_clip.json]

Веса, порог, TTA — из config.yaml, как у фото. Печатает число фруктов каждого класса за весь ролик и кадр, где их видно
больше всего; с --out сохраняет то же в JSON вместе с рамками каждого обработанного кадра."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fruitscan.config import Config  # noqa: E402
from fruitscan.detector import Detector  # noqa: E402
from fruitscan.video import analyze_video  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Подсчёт фруктов в видео без повторов")
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="JSON с итогом и рамками по кадрам")
    ap.add_argument("--fps", type=float, default=8.0, help="сколько кадров в секунду обрабатывать")
    ap.add_argument("--max-frames", type=int, default=120)
    args = ap.parse_args()

    cfg = Config.load()
    det = Detector.from_config(cfg)
    res = analyze_video(args.video, det, cfg.conf_threshold, target_fps=args.fps, max_frames=args.max_frames,
                        progress=lambda k, n: print(f"\rкадр {k}/{n}", end="", flush=True))
    print()
    best = res.frames[res.best_frame()] if res.frames else None
    print("Фруктов за весь ролик (каждый один раз):", res.counts)
    if best:
        print(f"Больше всего видно на кадре {best.index} ({best.time_s:.1f} с)")
    if args.out:
        data = res.summary() | {
            "video": args.video.name,
            "best_frame": best.index if best else None,
            "frames": [{"index": f.index, "time_s": round(f.time_s, 3), "track_ids": f.track_ids,
                        "boxes": [b.to_dict() for b in f.boxes]} for f in res.frames],
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        print("Сохранено:", args.out)


if __name__ == "__main__":
    main()
