import pytest

from fruitscan.boxes import Box
from fruitscan.voice import count_phrase, describe_scene, number_word, plural_form, speech_html, zone

APPLE = ("яблоко", "яблока", "яблок")


@pytest.mark.parametrize("n,expected", [
    (1, "яблоко"), (2, "яблока"), (4, "яблока"), (5, "яблок"), (11, "яблок"), (12, "яблок"),
    (14, "яблок"), (21, "яблоко"), (22, "яблока"), (25, "яблок"), (111, "яблок"), (0, "яблок"),
])
def test_plural_form(n, expected):
    assert plural_form(n, APPLE) == expected


def test_number_word_gender():
    assert number_word(1, "f") == "одна" and number_word(2, "f") == "две"
    assert number_word(1, "n") == "одно" and number_word(2, "m") == "два"
    assert number_word(7, "m") == "семь" and number_word(12, "m") == "12"


def test_count_phrases():
    assert count_phrase(1, "pear") == "одна груша"
    assert count_phrase(2, "pear") == "две груши"
    assert count_phrase(2, "apple") == "два яблока"
    assert count_phrase(5, "banana") == "пять бананов"
    assert count_phrase(3, "orange") == "три апельсина"
    assert count_phrase(21, "fruit") == "21 фрукт"


def B(c, x1, x2, conf=0.9):
    return Box(c, x1, 10, x2, 50, confidence=conf)


def test_zones():
    assert zone(B("apple", 0, 20), 300) == "слева"
    assert zone(B("apple", 140, 160), 300) == "в центре"
    assert zone(B("apple", 280, 300), 300) == "справа"


def test_describe_scene_counts_and_positions():
    boxes = [B("apple", 0, 40), B("apple", 130, 170), B("pear", 260, 300)]
    assert describe_scene(boxes, 300) == "На фото три фрукта: два яблока — слева и в центре; одна груша — справа."


def test_describe_empty_scene():
    assert describe_scene([], 300).startswith("Фрукты не найдены")


def test_low_confidence_warning():
    text = describe_scene([B("banana", 0, 40, conf=0.3)], 300)
    assert text.startswith("На фото один фрукт: один банан — слева.")
    assert "неуверенная" in text


def test_speech_html_is_safe_and_has_controls():
    html = speech_html('Тест "кавычки" </script><script>alert(1)</script>', autoplay=True)
    assert html.count("</script>") == 1  # единственный закрывающий тег — наш
    assert "Озвучить результат" in html and 'id="stop"' in html
    assert "if (true)" in html


def test_compact_speech_button_with_own_label_is_escaped():
    from fruitscan.voice import speech_html

    page = speech_html("Примерно 100 килокалорий.", big=True, compact=True, label="🔊 Озвучить <КБЖУ>")
    assert "min-height: 60px" in page and "&lt;КБЖУ&gt;" in page and 'aria-label="🔊 Озвучить &lt;КБЖУ&gt;"' in page
    assert "min-height: 96px" in speech_html("x", big=True)  # обычная крупная кнопка не изменилась
