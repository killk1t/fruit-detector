"""Training augmentation presets.

The organizers warned that their test photos are "ugly": fruit partly covered, bad light, clutter. Our own photos
already include such cases (docs/SHOT_LIST.md); the "hard" preset adds more of them synthetically during training.
Only photometric (image-only) Albumentations transforms are used, so boxes never move; geometry is handled by
Ultralytics' own mosaic/scale/rotate settings, which update the boxes correctly.
"""

from __future__ import annotations

# Ultralytics hyperparameters. Hue stays small on purpose: colour is what separates green apples from pears and
# oranges from apples, so we vary brightness and saturation a lot but hue only a little.
AUG_PRESETS: dict[str, dict] = {
    "default": {},
    "hard": {
        "hsv_h": 0.015,
        "hsv_s": 0.8,
        "hsv_v": 0.6,          # much darker / brighter frames (default 0.4)
        "degrees": 10.0,       # tilted phone
        "translate": 0.15,
        "scale": 0.6,          # fruit far away and close up
        "perspective": 0.0005,
        "fliplr": 0.5,
        "mosaic": 1.0,         # mosaic also crops objects at tile borders = partial visibility
        "mixup": 0.1,          # overlapping / see-through clutter
        "close_mosaic": 10,
    },
}


def albumentations_for(preset: str) -> list | None:
    """Image-only transforms for the preset, or None to keep Ultralytics' defaults."""
    if preset != "hard":
        return None
    try:
        import albumentations as A
    except ImportError:
        print("[!] albumentations is not installed (pip install -r requirements.txt): training continues with the "
              "'hard' Ultralytics settings only, without blur/noise/shadow transforms.")
        return None

    return [
        A.RandomBrightnessContrast(brightness_limit=(-0.45, 0.25), contrast_limit=(-0.3, 0.3), p=0.4),
        A.RandomGamma(gamma_limit=(60, 160), p=0.3),
        A.RandomShadow(shadow_roi=(0, 0, 1, 1), num_shadows_limit=(1, 2), shadow_intensity_range=(0.3, 0.7), p=0.2),
        A.MotionBlur(blur_limit=(3, 9), p=0.15),
        A.GaussianBlur(blur_limit=(3, 7), p=0.1),
        A.GaussNoise(std_range=(0.02, 0.08), p=0.2),
        A.ISONoise(p=0.1),
        A.ImageCompression(quality_range=(40, 90), p=0.2),
        A.CLAHE(p=0.05),
        A.ToGray(p=0.02),
    ]


def train_kwargs(preset: str) -> dict:
    """Extra keyword arguments for `YOLO.train()` for the given preset."""
    if preset not in AUG_PRESETS:
        raise ValueError(f"Unknown augmentation preset '{preset}', choose from {sorted(AUG_PRESETS)}")
    kwargs = dict(AUG_PRESETS[preset])
    transforms = albumentations_for(preset)
    if transforms is not None:
        kwargs["augmentations"] = transforms
    return kwargs
