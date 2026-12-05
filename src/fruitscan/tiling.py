"""Tiled detection for crowded photos (a pile or a market stall with dozens or hundreds of fruit).

Why it is needed: the model looks at the whole photo shrunk to 640 px. In a pile each fruit then is only a few pixels
wide, so the model either misses them or draws one box over the whole pile, and Ultralytics also stops at 300 boxes.
Here the photo is cut into n × n overlapping tiles. Each tile is detected on its own, so the fruit look as big as in
our training photos. The tiles' boxes are shifted back to photo coordinates and merged with a normal full-photo pass.

Opt-in only (the app's «Много фруктов» switch): `Detector.predict`, evaluate.py, predict_folder.py and the organizers'
run do not use it, and the threshold / weights are the same. Cost: n × n + 1 model runs per photo (10 for n = 3).
"""

from __future__ import annotations

from typing import Callable

from PIL import Image

from fruitscan.boxes import Box

PredictFn = Callable[[Image.Image, float], list[Box]]


def tile_grid(width: int, height: int, n: int = 3, overlap: float = 0.25) -> list[tuple[int, int, int, int]]:
    """Square tiles (x1, y1, x2, y2) that cover the photo: n along the longer side, neighbours overlap by `overlap`
    of a tile. A fruit smaller than the overlap is whole in at least one tile."""
    if n < 1 or not 0 <= overlap < 1:
        raise ValueError("n >= 1 and 0 <= overlap < 1")
    long_side = max(width, height)
    size = int(round(long_side / (n - (n - 1) * overlap))) if n > 1 else long_side

    def starts(side: int) -> list[int]:
        if side <= size:
            return [0]
        k = max(2, int(round((side - size) / (size * (1 - overlap)))) + 1)
        step = (side - size) / (k - 1)
        return [int(round(i * step)) for i in range(k)]

    return [(x, y, min(width, x + size), min(height, y + size)) for y in starts(height) for x in starts(width)]


def _area(b: Box) -> float:
    return max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)


def _overlaps(a: Box, b: Box) -> tuple[float, float]:
    """(IoU, intersection over the smaller box)."""
    iw = min(a.x2, b.x2) - max(a.x1, b.x1)
    ih = min(a.y2, b.y2) - max(a.y1, b.y1)
    if iw <= 0 or ih <= 0:
        return 0.0, 0.0
    inter = iw * ih
    aa, bb = _area(a), _area(b)
    return inter / (aa + bb - inter), inter / max(1e-9, min(aa, bb))


def _cut_by_inner_edge(b: Box, tile: tuple[int, int, int, int], width: int, height: int, margin: float) -> bool:
    """True if a box (photo coordinates) touches a tile edge that lies inside the photo: the fruit is cut there and
    shows up whole in the neighbouring tile or in the full-photo pass."""
    x1, y1, x2, y2 = tile
    return ((x1 > 0 and b.x1 <= x1 + margin) or (y1 > 0 and b.y1 <= y1 + margin)
            or (x2 < width and b.x2 >= x2 - margin) or (y2 < height and b.y2 >= y2 - margin))


def _is_group_box(g: Box, boxes: list[Box], min_inside: int = 3) -> bool:
    """A box holding the centres of at least `min_inside` much smaller boxes is a «whole pile» box, not a fruit."""
    ga = _area(g)
    inside = 0
    for o in boxes:
        if o is g or _area(o) >= ga / 4:
            continue
        cx, cy = (o.x1 + o.x2) / 2, (o.y1 + o.y2) / 2
        if g.x1 <= cx <= g.x2 and g.y1 <= cy <= g.y2:
            inside += 1
            if inside >= min_inside:
                return True
    return False


def merge_boxes(boxes: list[Box], iou: float = 0.5, ios: float = 0.8) -> list[Box]:
    """Drops «whole pile» boxes, then keeps the most confident box among overlapping ones (any class: in a pile the
    same fruit can come out as apple in one tile and pear in another)."""
    boxes = [b for b in boxes if not _is_group_box(b, boxes)]
    kept: list[Box] = []
    for b in sorted(boxes, key=lambda b: -b.confidence):
        if all(not (o[0] > iou or o[1] > ios) for o in (_overlaps(b, k) for k in kept)):
            kept.append(b)
    return kept


def predict_tiled(predict: PredictFn, image: Image.Image, conf: float, n: int = 3, overlap: float = 0.25) -> list[Box]:
    """`predict(image, conf) -> list[Box]` is Detector.predict (or anything with the same signature)."""
    image = image.convert("RGB")
    width, height = image.size
    found = list(predict(image, conf))  # full photo: big fruit that do not fit in one tile
    for tile in tile_grid(width, height, n, overlap):
        x1, y1 = tile[0], tile[1]
        margin = max(2.0, 0.01 * (tile[2] - tile[0]))
        for b in predict(image.crop(tile), conf):
            shifted = Box(b.class_name, b.x1 + x1, b.y1 + y1, b.x2 + x1, b.y2 + y1, b.confidence)
            if not _cut_by_inner_edge(shifted, tile, width, height, margin):
                found.append(shifted)
    return merge_boxes(found)
