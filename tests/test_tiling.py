"""Tiled detection (fruitscan.tiling) with a fake detector, no model needed.

The fake «sees» ground-truth fruit: each pixel of the synthetic photo stores its own (x, y), so the fake can tell which
part of the photo a crop is and return the fruit inside it, cut at the crop edge like a real detector would. On the
full photo it behaves like our model on a pile: one box over the whole pile.
"""

import numpy as np
import pytest
from PIL import Image

from fruitscan.boxes import Box
from fruitscan.tiling import merge_boxes, predict_tiled, tile_grid


def coded_image(width, height):
    """R, G = x // 16, y // 16; B = (x % 16) * 16 + y % 16, so a crop's top-left pixel gives its offset."""
    xs, ys = np.meshgrid(np.arange(width), np.arange(height))
    rgb = np.stack([xs // 16, ys // 16, (xs % 16) * 16 + ys % 16], axis=-1).astype(np.uint8)
    return Image.fromarray(rgb, "RGB")


def offset_of(crop):
    r, g, b = crop.getpixel((0, 0))
    return r * 16 + b // 16, g * 16 + b % 16


class FakeDetector:
    def __init__(self, truth, width, height, pile_box=None, min_visible=0.3):
        self.truth, self.w, self.h, self.pile_box, self.min_visible = truth, width, height, pile_box, min_visible
        self.calls = 0

    def predict(self, image, conf):
        self.calls += 1
        ox, oy = offset_of(image)
        cw, ch = image.size
        if (ox, oy, cw, ch) == (0, 0, self.w, self.h) and self.pile_box:
            return [self.pile_box] + [t for t in self.truth if t.area > 0.05 * self.w * self.h]
        out = []
        for t in self.truth:
            x1, y1 = max(t.x1, ox), max(t.y1, oy)
            x2, y2 = min(t.x2, ox + cw), min(t.y2, oy + ch)
            if x2 > x1 and y2 > y1 and (x2 - x1) * (y2 - y1) >= self.min_visible * t.area:
                out.append(Box(t.class_name, x1 - ox, y1 - oy, x2 - ox, y2 - oy, t.confidence))
        return out


def match(found, truth, min_iou=0.9):
    def iou(a, b):
        iw, ih = min(a.x2, b.x2) - max(a.x1, b.x1), min(a.y2, b.y2) - max(a.y1, b.y1)
        if iw <= 0 or ih <= 0:
            return 0.0
        return iw * ih / (a.area + b.area - iw * ih)
    return sum(any(iou(f, t) >= min_iou for f in found) for t in truth)


def test_tile_grid_covers_photo_with_overlap():
    tiles = tile_grid(1200, 900, n=3, overlap=0.25)
    xs = sorted({t[0] for t in tiles})
    assert len(xs) == 3 and tiles[0][:2] == (0, 0)
    assert max(t[2] for t in tiles) == 1200 and max(t[3] for t in tiles) == 900
    size = tiles[0][2] - tiles[0][0]
    assert xs[1] - xs[0] < size  # neighbours overlap
    assert tile_grid(500, 400, n=1) == [(0, 0, 500, 400)]
    with pytest.raises(ValueError):
        tile_grid(100, 100, n=0)


def test_pile_of_400_small_fruit_found_one_by_one():
    w, h = 1600, 1200
    truth = [Box("apple" if (i + j) % 2 else "orange", 20 + i * 78, 20 + j * 58, 20 + i * 78 + 50, 20 + j * 58 + 40, 0.8)
             for i in range(20) for j in range(20)]
    fake = FakeDetector(truth, w, h, pile_box=Box("apple", 10, 10, w - 10, h - 10, 0.79))
    found = predict_tiled(fake.predict, coded_image(w, h), conf=0.55, n=3)
    assert fake.calls == 1 + len(tile_grid(w, h, n=3)) == 1 + 3 * 2  # full photo + 3 tiles across, 2 down
    assert len(found) == 400  # more than Ultralytics' default max_det = 300, no duplicates
    assert match(found, truth) == 400  # every fruit whole (no half boxes cut at tile edges)
    assert not any(b.area > 0.5 * w * h for b in found)  # the «whole pile» box is gone


def test_big_fruit_across_tiles_counted_once():
    w, h = 1200, 900
    big = Box("pear", 300, 200, 900, 800, 0.9)  # crosses inner tile edges; tiles see only pieces of it
    fake = FakeDetector([big], w, h)
    found = predict_tiled(fake.predict, coded_image(w, h), conf=0.55, n=3)
    assert len(found) == 1 and match(found, [big], 0.99) == 1


def test_merge_keeps_most_confident_of_overlapping_boxes_any_class():
    a = Box("apple", 0, 0, 100, 100, 0.9)
    b = Box("pear", 5, 5, 100, 100, 0.6)      # same fruit, other class from another tile
    c = Box("apple", 200, 0, 300, 100, 0.7)   # separate fruit
    assert merge_boxes([b, a, c]) == [a, c]
