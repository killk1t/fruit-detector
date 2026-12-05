import pytest
from PIL import Image

from fruitscan.assist import (
    check_expected,
    cut_edges,
    expected_total,
    find_phrase,
    mean_brightness,
    position,
    shooting_tips,
)
from fruitscan.boxes import Box

W, H = 1200, 900


def gray(value: int, size=(W, H)) -> Image.Image:
    return Image.new("RGB", size, (value, value, value))


def box(c, x1, y1, x2, y2, conf=0.9) -> Box:
    return Box(c, x1, y1, x2, y2, conf)


# ---------------- советы при съёмке ----------------
def test_brightness_of_flat_images():
    assert mean_brightness(gray(0)) == pytest.approx(0)
    assert mean_brightness(gray(200)) == pytest.approx(200, abs=1)


def test_no_tips_for_a_normal_photo():
    boxes = [box("apple", 400, 300, 700, 600)]
    assert shooting_tips(boxes, gray(140)) == []


def test_dark_and_overexposed_photos():
    boxes = [box("apple", 400, 300, 700, 600)]
    assert any("тёмный" in t for t in shooting_tips(boxes, gray(20)))
    assert any("пересвечен" in t for t in shooting_tips(boxes, gray(240)))


def test_nothing_found_adds_only_the_light_reason():
    # «не найдены — снимите ближе» говорит основная фраза; советы не повторяют её
    assert shooting_tips([], gray(140)) == []
    assert shooting_tips([], gray(10)) == ["Снимок тёмный — включите свет или подойдите к окну."]


def test_fruit_cut_at_one_edge():
    tips = shooting_tips([box("banana", 900, 300, W, 600)], gray(140))
    assert tips == ["Часть фрукта не попала в кадр справа — сдвиньте камеру вправо."]


def test_fruit_cut_at_two_edges_means_step_back():
    boxes = [box("banana", 0, 300, 300, 600), box("pear", 500, 600, 700, H)]
    assert cut_edges(boxes, W, H) == ["left", "bottom"]
    assert shooting_tips(boxes, gray(140)) == ["Фрукты не помещаются в кадр — отодвиньте камеру подальше."]


def test_tiny_fruit_means_come_closer():
    tips = shooting_tips([box("orange", 600, 400, 630, 430)], gray(140))
    assert any("мелкими" in t for t in tips)


def test_foreign_classes_are_ignored():
    # рамка чужого класса во весь кадр не даёт совета «обрезано у края»
    assert shooting_tips([box("dog", 0, 0, W, H)], gray(140)) == []


# ---------------- поиск ----------------
@pytest.mark.parametrize("cx,cy,expected", [
    (600, 450, "в центре"), (100, 450, "слева"), (1100, 450, "справа"),
    (600, 100, "вверху по центру"), (600, 800, "внизу по центру"),
    (100, 100, "слева вверху"), (1100, 800, "справа внизу"),
])
def test_position_grid(cx, cy, expected):
    assert position(box("apple", cx - 10, cy - 10, cx + 10, cy + 10), W, H) == expected


def test_find_one_and_several():
    boxes = [box("pear", 1050, 750, 1150, 850), box("pear", 50, 50, 150, 150), box("apple", 500, 400, 700, 500)]
    assert find_phrase(boxes, "pear", W, H) == "Две груши: слева вверху и справа внизу."
    assert find_phrase(boxes, "apple", W, H) == "Одно яблоко: в центре."


def test_find_absent_class():
    assert find_phrase([], "pear", W, H) == "Груш на фото не найдено."
    assert find_phrase([], "banana", W, H) == "Бананов на фото не найдено."


# ---------------- сверка с ожидаемым ----------------
def test_everything_matches():
    ok, text = check_expected({"pear": 3, "apple": 2}, {"pear": 3, "apple": 2})
    assert ok and text == "Всё сходится: два яблока и три груши."


def test_missing_extra_and_absent():
    ok, text = check_expected({"pear": 2, "apple": 2, "orange": 1}, {"pear": 3, "apple": 2, "banana": 1})
    assert not ok
    assert "Бананов не найдено, ожидался один." in text
    assert "Груши: ожидалось три, найдено две — не хватает одной." in text
    assert "Лишнее: один апельсин." in text
    assert text.endswith("Сходится: два яблока.")


def test_more_than_expected_uses_accusative():
    _, text = check_expected({"pear": 3, "apple": 4}, {"pear": 2, "apple": 2})
    assert "Груши: ожидалось две, найдено три — на одну больше." in text
    assert "Яблоки: ожидалось два, найдено четыре — на два больше." in text


def test_singular_agreement():
    _, text = check_expected({"pear": 1, "apple": 3}, {"pear": 2, "apple": 1})
    assert "Груши: ожидалось две, найдена одна — не хватает одной." in text
    assert "Яблоки: ожидалось одно, найдено три — на два больше." in text


def test_missing_several_uses_genitive():
    _, text = check_expected({"banana": 1}, {"banana": 6})
    assert "не хватает пяти" in text


def test_nothing_expected_nothing_found():
    assert check_expected({}, {}) == (True, "Ничего не ожидалось и ничего не найдено.")


def test_expected_total_ignores_negatives():
    assert expected_total({"apple": 2, "pear": -1, "banana": 0}) == 2


# ---------------- строки для экрана ----------------
from fruitscan.assist import check_display, check_rows, find_places, find_title, scene_items, scene_title  # noqa: E402
from fruitscan.voice import speech_html  # noqa: E402


def test_scene_title_and_items():
    boxes = [box("pear", 0, 0, 100, 100), box("pear", 1100, 0, 1200, 100), box("apple", 500, 400, 700, 500)]
    assert scene_title(boxes) == "На фото 3 фрукта"
    assert scene_title([]) == "Фрукты не найдены"
    assert scene_items(boxes, W) == [
        {"class_name": "apple", "label": "Яблоко", "count": 1, "where": "в центре"},
        {"class_name": "pear", "label": "Груши", "count": 2, "where": "слева, справа"},
    ]


def test_find_title_and_places_match_the_phrase():
    boxes = [box("pear", 1050, 750, 1150, 850), box("pear", 50, 50, 150, 150)]
    assert find_title("pear", 2) == "Две груши:"
    assert find_places(boxes, "pear", W, H) == ["слева вверху", "справа внизу"]
    assert find_title("orange", 0) == "Апельсинов на фото не найдено."


def test_check_rows_short_statuses():
    rows = {r["class_name"]: r for r in check_rows({"pear": 2, "orange": 1, "apple": 2}, {"pear": 3, "apple": 2})}
    assert rows["pear"]["status"] == "✗ не хватает 1" and not rows["pear"]["ok"]
    assert rows["orange"]["status"] == "✗ лишних 1"
    assert rows["apple"]["status"] == "✓ сходится" and rows["apple"]["ok"]
    assert rows["banana"]["status"] == "—"


def test_check_display_lines_are_the_spoken_sentences():
    ok, title, lines = check_display({"pear": 2, "apple": 2}, {"pear": 3, "apple": 2})
    assert not ok and title == "Не сходится"
    assert lines == ["Груши: ожидалось три, найдено две — не хватает одной.", "Сходится: два яблока."]
    assert check_display({"pear": 3}, {"pear": 3}) == (True, "Всё сходится", ["Три груши."])


def test_big_speak_button_still_escapes_text():
    page = speech_html("</script><b>x</b>", big=True)
    assert "</script><b>" not in page and "96px" in page


def test_pile_tip_replaces_move_away_tip():
    from fruitscan.assist import is_pile

    img = Image.new("RGB", (1000, 800), (128, 128, 128))
    pile = Box("apple", 5, 0, 1000, 800, 0.79)  # одна рамка на всю кучу: почти весь кадр, 4 края
    assert is_pile(pile, 1000, 800)
    tips = shooting_tips([pile], img)
    assert any("кучей" in t for t in tips) and not any("отодвиньте" in t for t in tips)
    # крупный, но не во весь кадр фрукт — не куча
    assert not is_pile(Box("apple", 100, 100, 900, 700, 0.9), 1000, 800)


def test_doubtful_candidates_tip():
    img = Image.new("RGB", (1000, 800), (128, 128, 128))
    pear = Box("pear", 300, 200, 600, 700, 0.79)
    tips = shooting_tips([pear], img, doubtful=2)
    assert "Модель видит ещё 2 возможных фрукта, но не уверена" in tips[-1]
    assert "Модель видит 1 возможный фрукт" in shooting_tips([], img, doubtful=1)[-1]  # без уверенных — без «ещё»
    assert shooting_tips([pear], img) == []  # без кандидатов ниже порога совета нет
