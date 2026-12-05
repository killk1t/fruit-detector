"""Картинка с рамками для экрана: мелкие фото увеличиваются вместе с рамками, большие не меняются."""

from PIL import Image

from fruitscan.boxes import Box
from fruitscan.draw import DISPLAY_MIN_WIDTH, draw_boxes, draw_for_display, upscale_for_display


def test_small_image_is_upscaled_with_boxes():
    img = Image.new("RGB", (320, 240), (90, 90, 90))
    boxes = [Box("apple", 10, 20, 110, 120, 0.9)]
    big, scaled = upscale_for_display(img, boxes)
    s = DISPLAY_MIN_WIDTH / 320
    assert big.size == (DISPLAY_MIN_WIDTH, round(240 * s))
    b = scaled[0]
    assert (b.x1, b.y1, b.x2, b.y2) == (10 * s, 20 * s, 110 * s, 120 * s)
    assert (b.class_name, b.confidence) == ("apple", 0.9)
    assert boxes[0].x1 == 10  # исходные рамки не изменены (их сохраняют и выгружают)


def test_large_image_is_untouched():
    img = Image.new("RGB", (2000, 1500))
    boxes = [Box("pear", 1, 2, 3, 4, 0.5)]
    out, same = upscale_for_display(img, boxes)
    assert out is img and same == boxes


def test_draw_for_display_size_and_colors():
    img = Image.new("RGB", (400, 300), (0, 0, 0))
    out = draw_for_display(img, [Box("banana", 50, 50, 350, 250, 0.8)])
    assert out.width == DISPLAY_MIN_WIDTH
    assert draw_boxes(img, []).size == img.size
    # рамка нарисована цветом банана на увеличенной картинке, по пересчитанной координате
    s = DISPLAY_MIN_WIDTH / 400
    assert out.getpixel((round(200 * s), round(250 * s))) != (0, 0, 0)
