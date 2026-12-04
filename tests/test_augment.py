import numpy as np
import pytest

from fruitscan.augment import AUG_PRESETS, albumentations_for, train_kwargs


def test_unknown_preset_rejected():
    with pytest.raises(ValueError):
        train_kwargs("extreme")


def test_default_preset_changes_nothing():
    assert train_kwargs("default") == {}


def test_hard_preset_keys_are_valid_ultralytics_settings():
    cfg = pytest.importorskip("ultralytics.cfg")
    unknown = set(AUG_PRESETS["hard"]) - set(cfg.DEFAULT_CFG_DICT)
    assert not unknown, f"not Ultralytics settings: {unknown}"


def test_hard_transforms_are_image_only_and_run():
    A = pytest.importorskip("albumentations")
    transforms = albumentations_for("hard")
    assert transforms, "hard preset must add transforms when albumentations is installed"
    # image-only: boxes must never move
    assert all(isinstance(t, A.ImageOnlyTransform) for t in transforms)
    img = np.random.default_rng(0).integers(0, 255, (96, 128, 3), dtype=np.uint8)
    out = A.Compose([type(t)(**{**t.get_transform_init_args(), "p": 1.0}) for t in transforms])(image=img)["image"]
    assert out.shape == img.shape and out.dtype == img.dtype


def test_hard_kwargs_include_transforms():
    pytest.importorskip("albumentations")
    kw = train_kwargs("hard")
    assert kw["hsv_v"] > 0.4 and "augmentations" in kw
