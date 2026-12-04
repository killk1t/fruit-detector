"""Таблица «кадры и объекты по классам» для README + проверка минимумов ТЗ.

Пример:
    python scripts/dataset_report.py
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitscan.dataset import REQ_TOTAL, REQ_TRAIN, REQ_VAL, check, folder_stats, stats_markdown  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", default="datasets/own")
    ap.add_argument("--extra", default="datasets/kaggle_yolo", help="внешний набор (только train); пропустить, если нет")
    ap.add_argument("--out", default="reports/dataset.md")
    args = ap.parse_args()

    own = ROOT / args.own
    train = folder_stats(own / "train" / "images", own / "train" / "labels")
    val = folder_stats(own / "val" / "images", own / "val" / "labels")
    rows = {"свои: train": train, "свои: val": val, "свои: всего": train.add(val)}
    extra = ROOT / args.extra
    if (extra / "images").exists():
        rows["Kaggle (только train)"] = folder_stats(extra / "images", extra / "labels")

    md = stats_markdown(rows)
    checks = []
    for name, st, req in (("Своя съёмка, всего", train.add(val), REQ_TOTAL),
                          ("Обучающая часть", train, REQ_TRAIN), ("Проверочная часть", val, REQ_VAL)):
        p = check(st, req)
        checks.append(f"- {name}: {'выполнено' if not p else 'НЕ выполнено (' + '; '.join(p) + ')'}")
    text = md + "\nПроверка минимумов ТЗ:\n" + "\n".join(checks) + "\n"
    print(text)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"Сохранено в {out}")


if __name__ == "__main__":
    main()
