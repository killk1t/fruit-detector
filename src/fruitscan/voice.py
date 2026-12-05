"""Голосовой помощник для слабовидящих: результат детекции -> короткая фраза по-русски -> озвучка.

Текст строится здесь (с правильными формами слов: «одна груша», «два яблока», «пять бананов»)
и показывается крупно на странице — его прочитает и экранный диктор (VoiceOver, NVDA).
Озвучивает браузер через встроенный синтез речи (Web Speech API) голосами операционной системы:
приоритет у локальных голосов, интернет для озвучки не нужен. Детекция при этом остаётся локальной.

Ограничения (их нужно честно показывать пользователю):
- фраза повторяет ровно то, что нашла модель: пропущенный фрукт не будет назван, ошибочный — будет;
- положение грубое: слева / в центре / справа по центру рамки;
- нужен русский голос в системе (macOS: «Милена»; Windows: русский языковой пакет).
"""

from __future__ import annotations

import html
import json

from fruitscan.boxes import Box, count_by_class
from fruitscan.classes import CLASS_NAMES

# (одна, две-четыре, пять и больше), род для числительных
NOUNS: dict[str, tuple[tuple[str, str, str], str]] = {
    "apple": (("яблоко", "яблока", "яблок"), "n"),
    "banana": (("банан", "банана", "бананов"), "m"),
    "pear": (("груша", "груши", "груш"), "f"),
    "orange": (("апельсин", "апельсина", "апельсинов"), "m"),
    "fruit": (("фрукт", "фрукта", "фруктов"), "m"),
}

_ONE_TWO = {"m": ("один", "два"), "f": ("одна", "две"), "n": ("одно", "два")}
_WORDS = {3: "три", 4: "четыре", 5: "пять", 6: "шесть", 7: "семь", 8: "восемь", 9: "девять", 10: "десять"}

ZONES = ("слева", "в центре", "справа")
LOW_CONFIDENCE = 0.5


def plural_form(n: int, forms: tuple[str, str, str]) -> str:
    """Русское согласование с числом: 1 яблоко, 2 яблока, 5 яблок, 11 яблок, 21 яблоко."""
    n = abs(n)
    if 11 <= n % 100 <= 14:
        return forms[2]
    if n % 10 == 1:
        return forms[0]
    if 2 <= n % 10 <= 4:
        return forms[1]
    return forms[2]


def number_word(n: int, gender: str) -> str:
    """Числа до десяти словами (с учётом рода для 1 и 2), больше — цифрами."""
    if n in (1, 2):
        return _ONE_TWO[gender][n - 1]
    return _WORDS.get(n, str(n))


def count_phrase(n: int, key: str) -> str:
    forms, gender = NOUNS[key]
    return f"{number_word(n, gender)} {plural_form(n, forms)}"


def zone(box: Box, width: float) -> str:
    cx = (box.x1 + box.x2) / 2
    return ZONES[min(2, max(0, int(3 * cx / width)))] if width > 0 else ZONES[1]


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " и " + items[-1]


def describe_scene(boxes: list[Box], image_width: float) -> str:
    """Фраза для озвучки, например: «На фото три фрукта: два яблока — слева и в центре; одна груша — справа.»"""
    counts = count_by_class(boxes)
    total = sum(counts.values())
    if total == 0:
        return "Фрукты не найдены. Попробуйте снять ближе и при хорошем освещении."
    parts = []
    for c in CLASS_NAMES:
        if not counts[c]:
            continue
        zones_here = {zone(b, image_width) for b in boxes if b.class_name == c}
        where = _join([z for z in ZONES if z in zones_here])
        parts.append(f"{count_phrase(counts[c], c)} — {where}")
    text = f"На фото {count_phrase(total, 'fruit')}: " + "; ".join(parts) + "."
    if any(b.confidence < LOW_CONFIDENCE for b in boxes if b.class_name in CLASS_NAMES):
        text += " Часть находок неуверенная — лучше переснять ближе и при хорошем свете."
    return text


def speech_html(text: str, autoplay: bool = False, rate: float = 1.0, big: bool = False, label: str | None = None,
                compact: bool = False) -> str:
    """Кнопки «Озвучить» и «Стоп» для встраивания в страницу (streamlit.components.v1.html).
    Браузеры разрешают озвучку только после действия пользователя, поэтому автозапуск может не сработать —
    кнопка остаётся всегда. ``compact`` — та же крупная чёрно-белая кнопка, но ниже (для второстепенных блоков);
    ``label`` — своя надпись на кнопке озвучки."""
    js_text = json.dumps(text, ensure_ascii=False).replace("</", "<\\/")  # текст не может закрыть <script>
    if big:  # крупная кнопка на всю ширину: чёрно-белая, для слабовидящих (тема приложения тёмная)
        h, fs, fs_stop, w_stop = (60, 22, 18, 100) if compact else (96, 30, 22, 120)
        speak_style = (f"flex: 1 1 auto; min-height: {h}px; font-size: {fs}px; font-weight: 800; border: 0; "
                       "border-radius: 18px; background: #fff; color: #000; cursor: pointer")
        stop_style = (f"flex: 0 0 {w_stop}px; min-height: {h}px; font-size: {fs_stop}px; font-weight: 700; "
                      "border: 2px solid #fff; border-radius: 18px; background: #000; color: #fff; cursor: pointer")
        speak_label, stop_label, status_color = "Озвучить", "Стоп", "#d6d6d6"
    else:
        speak_style = stop_style = ("font-size: 1.05rem; padding: .55rem 1rem; border-radius: .5rem; "
                                    "border: 1px solid #888; cursor: pointer")
        speak_label, stop_label, status_color = "Озвучить результат", "Стоп", "#888"
    from fruitscan.icons import SPEAKER  # значок динамика — маска цвета текста кнопки

    icon = (f"display: inline-block; width: 1.15em; height: 1.15em; margin-right: .5em; vertical-align: -0.2em; "
            f"background-color: currentColor; -webkit-mask: url('{SPEAKER}') center / contain no-repeat; "
            f"mask: url('{SPEAKER}') center / contain no-repeat")
    aria = "Озвучить результат"
    if label:
        speak_label = aria = html.escape(label)
    return f"""
<div style="font-family: sans-serif; display: flex; gap: .6rem; align-items: center; flex-wrap: wrap; margin: 0">
  <button id="speak" aria-label="{aria}" style="{speak_style}"><span aria-hidden="true" style="{icon}"></span>{speak_label}</button>
  <button id="stop" aria-label="Остановить озвучку" style="{stop_style}"><span aria-hidden="true" style="display: inline-block;
    width: .7em; height: .7em; margin-right: .5em; border-radius: 2px; background: currentColor"></span>{stop_label}</button>
  <span id="status" role="status" aria-live="polite" style="color: {status_color}; width: 100%"></span>
</div>
<script>
const text = {js_text};
const statusEl = document.getElementById("status");
function russianVoice() {{
  const voices = window.speechSynthesis.getVoices();
  const ru = voices.filter(v => (v.lang || "").toLowerCase().startsWith("ru"));
  return ru.find(v => v.localService) || ru[0] || null;   // сначала локальные голоса — работают без интернета
}}
function speak() {{
  if (!("speechSynthesis" in window)) {{ statusEl.textContent = "Браузер не поддерживает озвучку"; return; }}
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = "ru-RU";
  u.rate = {float(rate)};
  const v = russianVoice();
  if (v) {{ u.voice = v; statusEl.textContent = ""; }}
  else {{ statusEl.textContent = "Русский голос не найден — установите его в настройках системы"; }}
  window.speechSynthesis.speak(u);
}}
document.getElementById("speak").onclick = speak;
document.getElementById("stop").onclick = () => window.speechSynthesis && window.speechSynthesis.cancel();
if ({str(bool(autoplay)).lower()}) {{ setTimeout(speak, 300); }}
</script>
"""
