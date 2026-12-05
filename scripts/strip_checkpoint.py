"""Убирает из чекпойнта Ultralytics сохранённые объекты аугментаций albumentations.

Зачем: `scripts/train.py --aug hard` передаёт в Ultralytics список преобразований albumentations, и он попадает в
`model.args["augmentations"]` внутри `best.pt`. Тогда при загрузке весов Python импортирует albumentations, а без него
Ultralytics пытается доустановить пакет из интернета (плохо для офлайн-демо и запуска на наборе организаторов).
Для предсказаний эти объекты не нужны. Скрипт заменяет их на None и проверяет, что все тензоры модели совпадают
с исходными, то есть предсказания не меняются.

    python scripts/strip_checkpoint.py --src runs/y11m_640_oi/weights/best.pt --dst weights/best.pt
"""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path


def pickle_mentions(path: Path, needle: bytes = b"albumentations") -> int:
    """Сколько раз имя модуля встречается в pickle чекпойнта (0 = загрузка его не импортирует)."""
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith("data.pkl"))
        return z.read(name).count(needle)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    args = ap.parse_args()

    import torch

    ck = torch.load(args.src, map_location="cpu", weights_only=False)
    for key in ("model", "ema"):
        m = ck.get(key)
        if m is not None and isinstance(getattr(m, "args", None), dict):
            m.args["augmentations"] = None
    if isinstance(ck.get("train_args"), dict):
        ck["train_args"]["augmentations"] = None
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, args.dst)

    a = torch.load(args.src, map_location="cpu", weights_only=False)["model"].state_dict()
    b = torch.load(args.dst, map_location="cpu", weights_only=False)["model"].state_dict()
    same = a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    if not same:
        raise SystemExit("тензоры отличаются — что-то пошло не так")
    print(f"src {args.src}: sha256 {sha256(args.src)}, albumentations в pickle: {pickle_mentions(args.src)}")
    print(f"dst {args.dst}: sha256 {sha256(args.dst)}, albumentations в pickle: {pickle_mentions(args.dst)}")
    print("все тензоры модели совпадают")


if __name__ == "__main__":
    main()
