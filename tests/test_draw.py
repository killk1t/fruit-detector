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


def test_labels_do_not_overlap_in_a_crowded_scene():
    from fruitscan.draw import _overlap, place_labels

    boxes = [Box("banana", 215, 55, 525, 630, 0.86), Box("apple", 508, 78, 798, 322, 0.90),
             Box("pear", 352, 238, 566, 543, 0.86), Box("apple", 508, 272, 843, 624, 0.91),
             Box("banana", 646, 296, 1060, 980, 0.82), Box("orange", 806, 315, 1188, 672, 0.92),
             Box("pear", 352, 533, 655, 835, 0.87)]
    rects = place_labels(boxes, [(220, 44)] * len(boxes), (1362, 984), line=6)
    assert all(_overlap(a, b) == 0 for i, a in enumerate(rects) for b in rects[i + 1:])
    assert all(0 <= r[0] and r[2] <= 1362 and 0 <= r[1] and r[3] <= 984 for r in rects)  # в пределах кадра


def test_label_is_drawn_over_other_outlines_and_text_is_contrasting():
    from fruitscan.classes import CLASS_COLORS
    from fruitscan.draw import _text_color

    assert _text_color(CLASS_COLORS["banana"]) == (0, 0, 0)  # на жёлтом — чёрный текст
    assert _text_color(CLASS_COLORS["apple"]) == (255, 255, 255)  # на красном — белый
    # Вертикальная линия рамки банана проходит через подпись яблока: подпись должна лечь поверх линии.
    img = Image.new("RGB", (1280, 1280), (40, 40, 40))
    # (банан рисуется после яблока — раньше его линия перечёркивала уже нарисованную подпись яблока)
    out = draw_boxes(img, [Box("apple", 570, 290, 1175, 935, 0.92), Box("banana", 60, 250, 760, 1250, 0.91)])
    row = [out.getpixel((x, 280)) for x in range(575, 860)]  # строка внутри подписи «яблоко», линия банана x≈760
    assert CLASS_COLORS["banana"] not in row
