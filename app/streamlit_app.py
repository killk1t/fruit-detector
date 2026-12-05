"""Веб-интерфейс FruitScan.

Запуск из корня репозитория:
    streamlit run app/streamlit_app.py

Интерфейс рассчитан на человека со слабым зрением: тёмная контрастная тема (.streamlit/config.toml), крупный текст
и кнопки, результат списком по строкам, большая кнопка «Озвучить».

Раздел «Проверка» — три задачи на выбор:
  «Что на фото»       — рамки, классы, уверенность, количество по классам, где лежат;
  «Найти фрукт»       — где лежит выбранный вид (сетка 3×3), на фото подсвечен только он;
  «Сверить с заказом» — найденное против ожидаемого: чего не хватает и что лишнее.
Во всех задачах: фото с рамками и уверенностью, строка с количеством по классам, советы по съёмке, сохранение в историю.
Раздел «История»: сохранённые сцены (переживают перезапуск — лежат в SQLite), просмотр, экспорт в CSV/JSON.

Кнопка «👓» слева вверху переключает режим (по умолчанию выключен — светлая тема):
  👓 включён  — всё описанное выше: тёмная контрастная тема, три задачи, озвучка, советы по съёмке;
  👓 выключен — обычный счётчик калорий: светлая тема, фото → рамки и количество → калории и БЖУ, без озвучки,
                без задач «Найти» и «Сверить» и без советов. «История» и «Настройки» (без голоса) остаются.

Пока нет обученных весов (weights/best.pt), приложение работает на стандартной COCO-модели или на офлайн-заглушке —
об этом всегда предупреждает баннер (см. fruitscan.detector.load_detector).
"""

import hashlib
import html
import io
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitscan.assist import (  # noqa: E402
    DOUBT_CONF,
    check_display,
    check_expected,
    check_rows,
    expected_total,
    find_phrase,
    find_places,
    find_title,
    scene_items,
    scene_title,
    shooting_tips,
)
from fruitscan.boxes import count_by_class  # noqa: E402
from fruitscan.classes import CLASS_LABELS_RU, CLASS_NAMES  # noqa: E402
from fruitscan.config import Config  # noqa: E402
from fruitscan.db import HistoryDB  # noqa: E402
from fruitscan.draw import draw_for_display  # noqa: E402
from fruitscan.export import to_csv_detections, to_csv_summary, to_json  # noqa: E402
from fruitscan.images import open_image  # noqa: E402
from fruitscan.video import VIDEO_TYPES, analyze_video, frame_image  # noqa: E402
from fruitscan.voice import LOW_CONFIDENCE, NOUNS, describe_scene, plural_form, speech_html  # noqa: E402

try:  # КБЖУ — необязательное расширение: без модуля или таблицы USDA блок просто не показывается
    from fruitscan import nutrition  # noqa: E402
except Exception:  # pragma: no cover
    nutrition = None

st.set_page_config(page_title="FruitScan", page_icon="🍎", layout="wide")
# Значок очков для кнопки режима (PNG 96×96, чёрные линии на прозрачном фоне).
GLASSES_PNG = "data:image/png;base64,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"
cfg = Config.load()

MODES = {
    "scene": ("Что на фото", "Сколько и каких фруктов, где лежат"),
    "find": ("Найти фрукт", "Где лежит груша, яблоко…"),
    "check": ("Сверить с заказом", "Чего не хватает и что лишнее"),
}
PLURAL_SHORT = {"apple": "Яблоки", "banana": "Бананы", "pear": "Груши", "orange": "Апельсины"}

# Крупные элементы и радиокнопки в виде больших карточек (выбранная — жёлтая). Тема — в .streamlit/config.toml.
CSS = """
<style>
html, body, [data-testid="stAppViewContainer"] { font-size: 18px; }
/* Кнопка режима (очки) слева вверху: включена (жёлтая) — режим для слабовидящих. Подпись кнопки — для экранного
   диктора, на экране вместо неё значок очков (GLASSES_ICON). */
div.st-key-access button { min-height: 60px !important; padding: 0 .4rem !important;
  background-image: GLASSES_ICON !important; background-repeat: no-repeat !important;
  background-position: center !important; background-size: auto 62% !important; }
.st-key-access button * { color: transparent !important; font-size: 0 !important; }
.block-container { padding-top: 3.6rem; padding-bottom: 2rem; max-width: 1320px; }  /* место под верхнюю панель */
[data-testid="stWidgetLabel"] p { font-size: 1.1rem; font-weight: 700; }
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] button {
  width: 100%; min-height: 64px; font-size: 1.15rem; font-weight: 800; border-radius: 14px; border: 2px solid #fff; }
/* Кнопки — на всю ширину своей колонки (обёртки у Streamlit по умолчанию шириной «по содержимому»). */
[data-testid="stElementContainer"]:has(.stButton), [data-testid="stElementContainer"]:has(.stDownloadButton),
.stButton, .stDownloadButton { width: 100% !important; max-width: 100% !important; }
/* Вертикальное фото не должно уходить за экран: высота не больше 75% окна, пропорции сохраняются. */
[data-testid="stImage"] img { max-height: 75vh; object-fit: contain; }
button[kind="primary"], button[kind="primaryFormSubmit"], [data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-primaryFormSubmit"] { color: #000 !important; border-color: #FFD60A !important; }
button:focus-visible, input:focus-visible { outline: 4px solid #4dabff !important; outline-offset: 2px; }
/* Радиокнопки — большие карточки. Селекторы не завязаны на точную вложенность: в разных версиях Streamlit она разная. */
/* Радио в Streamlit по умолчанию шириной «по содержимому»: тогда карточки переносятся по одной в строку. Растягиваем. */
[data-testid="stElementContainer"]:has([data-testid="stRadio"]), [data-testid="stRadio"],
[data-testid="stRadio"] > div { width: 100% !important; max-width: 100% !important; }
[data-testid="stRadio"] [role="radiogroup"] { display: flex !important; flex-direction: row !important; flex-wrap: wrap;
  gap: .75rem; width: 100%; }
[data-testid="stRadio"] [role="radiogroup"] > * { flex: 1 1 200px; margin: 0 !important; min-height: 60px;
  padding: .7rem 1rem; box-sizing: border-box; border: 2px solid #8a8a8a; border-radius: 14px; background: #141414;
  display: flex; align-items: center; }
/* Нажимается вся карточка, а не только текст в середине: невидимый слой подписи (label::after) накрывает карточку,
   а щелчок по нему — это щелчок по самой подписи. Работает, и если карточка — сам <label>, и если он внутри. */
[data-testid="stRadio"] [role="radiogroup"] > * { position: relative; cursor: pointer; }
[data-testid="stRadio"] [role="radiogroup"] > * label { position: static !important; }
[data-testid="stRadio"] [role="radiogroup"] label::after { content: ""; position: absolute; inset: 0; z-index: 1;
  border-radius: inherit; cursor: pointer; }
[data-testid="stRadio"] [role="radiogroup"] > *:hover { border-color: #FFD60A; }
[data-testid="stRadio"] [role="radiogroup"] > *:has(input:checked),
[data-testid="stRadio"] [role="radiogroup"] > *:has([aria-checked="true"]) { background: #FFD60A; border-color: #FFD60A; }
[data-testid="stRadio"] [role="radiogroup"] > *:has(input:checked) *,
[data-testid="stRadio"] [role="radiogroup"] > *:has([aria-checked="true"]) * { color: #000 !important; }
[data-testid="stRadio"] [role="radiogroup"] p { font-size: 1.25rem; font-weight: 800; }
[data-testid="stRadio"] [role="radiogroup"] [data-testid="stCaptionContainer"] p { font-size: 1rem; font-weight: 600; }
/* Раздел, источник фото и скорость речи — всегда в одну строку, даже в узкой колонке.
   Класс st-key-<key> Streamlit вешает на контейнер виджета с key=. */
.st-key-page [role="radiogroup"], .st-key-source [role="radiogroup"],
.st-key-w_set_rate_name [role="radiogroup"] { flex-wrap: nowrap !important; }
.st-key-page [role="radiogroup"] > *, .st-key-source [role="radiogroup"] > *,
.st-key-w_set_rate_name [role="radiogroup"] > * { flex: 1 1 0 !important; min-width: 0; justify-content: center; }
/* Загрузка файла: только большая кнопка, без подсказок и без карточки с именем файла. */
[data-testid="stFileUploaderDropzoneInstructions"], [data-testid="stFileUploaderFile"],
[data-testid="stFileUploaderDeleteBtn"], [data-testid="stFileChips"] { display: none !important; }
/* В 1.68: section[stFileUploaderDropzone] (flex) > input + span > button. Растягиваем кнопку на всю ячейку
   и подписываем по-русски (внутренности кнопки — иконка и «Upload» — прячем, текст даёт ::after). */
[data-testid="stFileUploaderDropzone"] { padding: 0 !important; border: 0 !important; background: transparent !important;
  align-items: stretch !important; min-height: 0 !important; }
[data-testid="stFileUploaderDropzone"] > span { flex: 1 1 auto; display: flex; min-width: 0; }
[data-testid="stFileUploaderDropzone"] button { width: 100% !important; min-height: 72px; border-radius: 14px;
  border: 2px solid #fff !important; background: #000 !important; color: #fff !important; }
[data-testid="stFileUploaderDropzone"] button > * { display: none !important; }
[data-testid="stFileUploaderDropzone"] button::after { content: "📁  Выбрать фото"; font-size: 1.35rem; font-weight: 800; }
.st-key-video_upload [data-testid="stFileUploaderDropzone"] button::after { content: "🎬  Выбрать видео"; }
[data-testid="stNumberInput"] input { font-size: 1.6rem; font-weight: 800; min-height: 60px; }
[data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"] { min-width: 52px; }
[data-testid="stTextInput"] input { font-size: 1.1rem; min-height: 52px; }
.fs-brand { font-size: 2.2rem; font-weight: 800; line-height: 1.1; }
.fs-h { font-size: 1.6rem; font-weight: 800; margin: .2rem 0 0; }
.fs-title { font-size: 1.7rem; font-weight: 800; margin: 0 0 .6rem; line-height: 1.25; }
.fs-list.fs-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); }
@media (max-width: 640px) { .fs-list.fs-grid { grid-template-columns: minmax(0, 1fr); } }
.fs-list { list-style: none; margin: 0 0 1rem; padding: 0; display: flex; flex-direction: column; gap: .6rem; }
.fs-row { border: 2px solid #5c5c5c; border-radius: 14px; padding: .6rem .9rem; display: flex; align-items: center;
  justify-content: space-between; gap: 1rem; }
/* У Markdown в Streamlit свои отступы для ul/li (слева и у li — padding только слева): без этого карточки
   сдвинуты вправо, а цифры и плашки упираются в правую рамку. */
ul.fs-list { margin: 0 0 1rem 0 !important; padding: 0 !important; list-style: none !important; }
ul.fs-list > li.fs-row { margin: 0 !important; padding: .7rem 1.2rem .7rem 1rem !important; min-width: 0; }
.fs-row.bad { border: 4px solid #ff8a80; }
.fs-name { font-size: 1.4rem; font-weight: 800; }
.fs-sub { font-size: 1.05rem; color: #d6d6d6; }
.fs-num { font-size: 1.8rem; font-weight: 800; line-height: 1; flex: none; }
.fs-badge { font-size: 1.05rem; font-weight: 800; padding: .3rem .8rem; border-radius: 10px; color: #000;
  background: #b9f6c5; white-space: nowrap; flex: none; }
.fs-row.bad .fs-badge { background: #ff8a80; }
.fs-places { margin: 0 0 1rem; padding-left: 2rem; font-size: 1.6rem; font-weight: 700; line-height: 1.5; }
.fs-tip { border: 3px solid #FFD60A; border-radius: 12px; padding: .7rem 1rem; margin: .5rem 0; font-size: 1.15rem;
  font-weight: 600; }
.fs-summary { border-radius: 14px; padding: .9rem 1.1rem; margin: .4rem 0 1rem; color: #000; background: #b9f6c5; }
.fs-summary.bad { background: #ff8a80; }
.fs-summary b { display: block; font-size: 1.5rem; margin-bottom: .3rem; }
.fs-summary div { font-size: 1.15rem; font-weight: 700; line-height: 1.4; }
.fs-h2 { font-size: 1.3rem; font-weight: 800; margin: .6rem 0 .3rem; }
/* КБЖУ: крупный итог по калориям и строка белков, жиров, углеводов. */
.fs-kbju { border: 2px solid #5c5c5c; border-radius: 14px; padding: .6rem 1rem; margin: .4rem 0 .5rem; }
.fs-kbju b { display: block; font-size: 1.7rem; font-weight: 800; line-height: 1.2; }
.fs-kbju span { font-size: 1.05rem; font-weight: 700; color: #d6d6d6; }
/* Полоса «сколько каждого вида» под фото: все четыре вида и всего; нули приглушены. */
.fs-cnts { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: .5rem; margin: .6rem 0 .4rem; }
.fs-cnt { border: 2px solid #5c5c5c; border-radius: 12px; padding: .3rem .7rem .35rem; display: flex;
  flex-direction: column; gap: 0; min-width: 0; }
.fs-cnt span { font-size: .9rem; font-weight: 700; color: #d6d6d6; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; }
.fs-cnt b { font-size: 1.6rem; font-weight: 800; line-height: 1.15; }
.fs-cnt.zero { opacity: .5; }
.fs-cnt.total { border-color: #fff; }
@media (max-width: 640px) { .fs-cnts { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
.fs-note { font-size: 1.15rem; margin: .2rem 0 .6rem; }
.fs-loading { border: 3px solid #FFD60A; border-radius: 12px; padding: .8rem 1rem; margin: .4rem 0;
  font-size: 1.15rem; font-weight: 700; }
.fs-steps .fs-name { font-size: 1.15rem; font-weight: 700; }
.fs-cnts.fs-fruits { grid-template-columns: repeat(2, minmax(0, 1fr)); }
/* Выбор записи в истории — крупная плашка, как кнопки. */
[data-testid="stSelectbox"] [data-baseweb="select"] > div { min-height: 64px; font-size: 1.25rem; font-weight: 800;
  border: 2px solid #fff; border-radius: 14px; }
[data-baseweb="popover"] li { font-size: 1.2rem; min-height: 48px; }
</style>
"""

# Обычный режим (👓 выключен): светлая тема поверх тёмной из .streamlit/config.toml, шрифты и элементы обычного размера.
CSS_PLAIN = """
<style>
/* fs-plain */
html, body, [data-testid="stAppViewContainer"] { font-size: 16px; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stMain"], [data-testid="stBottom"],
[data-testid="stBottomBlockContainer"] { background: #ffffff !important; color: #1d1d1f !important; }
.stApp p, .stApp li, .stApp label, .stApp span, .stApp h1, .stApp h2, .stApp h3, .stApp td, .stApp th, .stApp summary,
[data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"], [data-testid="stWidgetLabel"] p { color: #1d1d1f; }
[data-testid="stCaptionContainer"] p { color: #6e6e73 !important; }
[data-testid="stWidgetLabel"] p { font-size: 1rem; font-weight: 600; }
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] button {
  min-height: 46px; font-size: 1rem; font-weight: 600; border-radius: 10px; border: 1px solid #d2d2d7 !important;
  background: #ffffff !important; color: #1d1d1f !important; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color: #1f8f4e !important; color: #1f8f4e !important; }
button[kind="primary"], button[kind="primaryFormSubmit"], [data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-primaryFormSubmit"] { background: #1f8f4e !important; color: #ffffff !important;
  border-color: #1f8f4e !important; }
button:disabled { opacity: .45; }
[data-testid="stRadio"] [role="radiogroup"] > * { min-height: 46px; padding: .45rem .9rem; border: 1px solid #d2d2d7;
  border-radius: 10px; background: #f5f5f7; }
[data-testid="stRadio"] [role="radiogroup"] > *:has(input:checked),
[data-testid="stRadio"] [role="radiogroup"] > *:has([aria-checked="true"]) { background: #1f8f4e; border-color: #1f8f4e; }
[data-testid="stRadio"] [role="radiogroup"] > *:has(input:checked) *,
[data-testid="stRadio"] [role="radiogroup"] > *:has([aria-checked="true"]) * { color: #ffffff !important; }
[data-testid="stRadio"] [role="radiogroup"] p { font-size: 1.05rem; font-weight: 600; }
[data-testid="stRadio"] [role="radiogroup"] > *:hover { border-color: #1f8f4e; }
[data-testid="stFileUploaderDropzone"] button { min-height: 56px; border-radius: 10px; border: 1px dashed #a1a1a6 !important;
  background: #f5f5f7 !important; color: #1d1d1f !important; }
[data-testid="stFileUploaderDropzone"] button::after { font-size: 1.1rem; font-weight: 600; }
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="input"] input, [data-baseweb="textarea"] textarea,
[data-baseweb="select"] > div { background: #f5f5f7 !important; color: #1d1d1f !important; }
[data-testid="stNumberInput"] input { font-size: 1.15rem; font-weight: 600; min-height: 44px; }
[data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"] { background: #e8e8ed !important;
  color: #1d1d1f !important; }
[data-testid="stTextInput"] input { font-size: 1rem; min-height: 44px; }
[data-testid="stSelectbox"] [data-baseweb="select"] > div { min-height: 46px; font-size: 1rem; font-weight: 600;
  border: 1px solid #d2d2d7; border-radius: 10px; }
[data-testid="stSelectbox"] [data-baseweb="select"], [data-testid="stSelectbox"] [data-baseweb="select"] div {
  background-color: #f5f5f7 !important; color: #1d1d1f !important; }
[data-testid="stSelectbox"] svg { fill: #1d1d1f !important; color: #1d1d1f !important; }
/* Выпадающий список (в 1.68 он виртуальный, без ul/li) — всё внутри светлое. */
[data-testid="stSelectbox"] div, [data-testid="stSelectbox"] input { background-color: #f5f5f7 !important;
  color: #1d1d1f !important; }
[data-baseweb="popover"], [data-baseweb="popover"] div, [data-baseweb="popover"] ul, [data-baseweb="popover"] li,
[data-testid="stSelectboxVirtualDropdown"], [data-testid="stSelectboxVirtualDropdown"] * {
  background-color: #ffffff !important; color: #1d1d1f !important; }
[data-baseweb="popover"] [aria-selected="true"], [data-baseweb="popover"] [role="option"]:hover,
[data-baseweb="popover"] li:hover { background-color: #e8f5ec !important; }
/* Подсказки при наведении: светлая плашка с тёмным текстом. */
[data-baseweb="tooltip"], [data-baseweb="tooltip"] div, [data-testid="stTooltipContent"] {
  background-color: #ffffff !important; color: #1d1d1f !important; }
[data-baseweb="tooltip"] *, [data-testid="stTooltipContent"] * { color: #1d1d1f !important; }
[data-baseweb="tooltip"] { box-shadow: 0 4px 16px rgba(0,0,0,.15); border: 1px solid #e5e5ea; border-radius: 8px; }
/* Кружки радиокнопок из тёмной темы на светлых карточках не нужны: выбранная карточка и так зелёная.
   Прячем только первый блок подписи без текста (сам кружок). */
[data-testid="stRadio"] [role="radiogroup"] label > div:first-of-type:not(:has(p)):not(:has([data-testid="stMarkdownContainer"])) {
  display: none !important; }
/* Поля ввода (число, текст): в 1.68 фон и цвет — на вложенных div, поэтому красим всё внутри. */
[data-testid="stNumberInput"] div, [data-testid="stNumberInput"] input, [data-testid="stTextInput"] div,
[data-testid="stTextInput"] input, [data-testid="stTextArea"] div, [data-testid="stTextArea"] textarea {
  background-color: #f5f5f7 !important; color: #1d1d1f !important; caret-color: #1d1d1f; }
[data-testid="stNumberInput"] button { background-color: #e8e8ed !important; color: #1d1d1f !important; }
[data-testid="stNumberInput"] svg, [data-testid="stExpander"] svg, [data-testid="stHeader"] svg {
  fill: #1d1d1f !important; color: #1d1d1f !important; }
[data-testid="stTextInput"] input::placeholder, [data-testid="stNumberInput"] input::placeholder { color: #8e8e93 !important; }
/* Текст на зелёных кнопках — белый (иначе общее правило для p делает его тёмным). */
button[kind="primary"] *, button[kind="primaryFormSubmit"] *, [data-testid="stBaseButton-primary"] *,
[data-testid="stBaseButton-primaryFormSubmit"] * { color: #ffffff !important; }
/* Сообщения («Сцена сохранена», ошибки, предупреждения): светлый фон по типу, тёмный текст. */
[data-testid="stAlertContainer"] { background-color: #f5f5f7 !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) { background-color: #e6f4ea !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) { background-color: #fdecea !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) { background-color: #fff6db !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) { background-color: #e8f1fd !important; }
[data-testid="stAlertContainer"] *, [data-testid="stAlert"] * { color: #1d1d1f !important; }
/* Загрузка модели, «Ищу фрукты…», прогресс видео, статус в верхней панели, подписи ползунка — тёмный текст. */
[data-testid="stSpinner"], [data-testid="stSpinner"] *, [data-testid="stStatusWidget"], [data-testid="stStatusWidget"] *,
[data-testid="stProgress"] *, [data-testid="stSlider"] div, [data-testid="stSliderThumbValue"],
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"], [data-testid="stCheckbox"] *,
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: #1d1d1f !important; }
[data-testid="stCameraInput"] button { background-color: #1f8f4e !important; color: #ffffff !important; }
/* Галочка: белый квадрат с серой рамкой, отмеченная — зелёная. */
[data-testid="stCheckbox"] label > span:first-of-type:not(:has(p)), [data-baseweb="checkbox"] > span:first-of-type:not(:has(p)) {
  background-color: #ffffff !important; border: 2px solid #a1a1a6 !important; }
[data-testid="stCheckbox"] label:has(input:checked) > span:first-of-type:not(:has(p)),
[data-baseweb="checkbox"]:has(input:checked) > span:first-of-type:not(:has(p)) {
  background-color: #1f8f4e !important; border-color: #1f8f4e !important; }
/* Кнопка «на весь экран» у фото и панель кнопок таблиц — светлые. */
[data-testid="stElementToolbar"], [data-testid="stElementToolbar"] div, [data-testid="stElementToolbar"] button,
[data-testid="stElementToolbarButton"], [data-testid="stElementToolbarButton"] button {
  background-color: #ffffff !important; color: #1d1d1f !important; }
[data-testid="stElementToolbar"] button { border: 1px solid #d2d2d7 !important; border-radius: 8px; }
[data-testid="stElementToolbar"] svg { fill: #1d1d1f !important; color: #1d1d1f !important; }
/* Раскрывающиеся блоки: заголовок светлый и в раскрытом виде. */
[data-testid="stExpander"] details, [data-testid="stExpander"] summary,
[data-testid="stExpander"] details[open] > summary { background-color: #ffffff !important; }
[data-testid="stExpander"] summary:hover { background-color: #f5f5f7 !important; }
/* Обычные таблицы: тёмный текст, заголовок чуть серее. */
.stApp table, .stApp table * { color: #1d1d1f !important; background-color: #ffffff !important; }
.stApp table th { background-color: #f5f5f7 !important; font-weight: 600; }
[data-baseweb="popover"] ul, [data-baseweb="popover"] li { background: #ffffff !important; color: #1d1d1f !important;
  font-size: 1rem; }
[data-testid="stForm"], [data-testid="stExpander"] details { border: 1px solid #e5e5ea !important; background: #ffffff; }
[data-testid="stCameraInput"] { background: #f5f5f7; border-radius: 10px; }
.stApp table { background: #ffffff; } .stApp td, .stApp th { border-color: #e5e5ea !important; }
/* Кнопка очков: светлый фон, значок тот же (общее правило для кнопок задаёт background и стёрло бы значок). */
div.st-key-access button { background-color: #f5f5f7 !important; border: 1px solid #d2d2d7 !important;
  background-image: GLASSES_ICON !important; background-repeat: no-repeat !important;
  background-position: center !important; background-size: auto 62% !important; }
.fs-brand { font-size: 1.8rem; color: #1d1d1f; }
.fs-h { font-size: 1.3rem; } .fs-title { font-size: 1.35rem; } .fs-h2 { font-size: 1.15rem; }
.fs-sub, .fs-cnt span, .fs-kbju span { color: #6e6e73 !important; }
.fs-name { font-size: 1.15rem; } .fs-num { font-size: 1.4rem; }
.fs-row, .fs-cnt { border: 1px solid #e5e5ea; background: #fafafa; }
.fs-cnt b { font-size: 1.35rem; } .fs-cnt.total { border-color: #1d1d1f; }
.fs-kbju { border: 1px solid #b7e1c4; background: #effaf2; }
.fs-loading { border: 1px solid #b7e1c4; background: #effaf2; color: #1d1d1f; font-size: 1rem; font-weight: 600; }
.fs-kbju b { font-size: 1.5rem; color: #1d1d1f; }
</style>
"""


def access() -> bool:
    """Режим для слабовидящих (кнопка «👓»). По умолчанию выключен: светлый счётчик калорий."""
    return bool(st.session_state.get("set_access", False))


def _toggle_access() -> None:
    st.session_state["set_access"] = not access()


def esc(text) -> str:
    return html.escape(str(text))


def stretched(widget, *args, **kwargs):
    """Кнопка на всю ширину колонки: width="stretch" есть только в новых Streamlit, в старых хватает CSS выше."""
    try:
        return widget(*args, width="stretch", **kwargs)
    except TypeError:
        return widget(*args, **kwargs)


def _keep(widget_key: str, store_key: str) -> None:
    st.session_state[store_key] = st.session_state[widget_key]


def persistent(widget, label: str, store_key: str, *wargs, **kwargs):
    """Виджет настроек, значение которого живёт в session_state[store_key] и не теряется при переходе между
    разделами (Streamlit удаляет состояние виджетов, которых нет на текущей странице)."""
    widget_key = f"w_{store_key}"
    st.session_state[widget_key] = st.session_state[store_key]
    return widget(label, *wargs, key=widget_key, on_change=_keep, args=(widget_key, store_key), **kwargs)


def card_radio(label: str, options, **kwargs):
    """Радио-«карточки» во всю ширину. В новых Streamlit радио по умолчанию шириной по содержимому, и карточки
    встают по одной в строку; параметра width нет в старых версиях — тогда хватает CSS выше."""
    try:
        return st.radio(label, options, width="stretch", **kwargs)
    except TypeError:
        return st.radio(label, options, **kwargs)


@st.cache_resource
def get_db() -> HistoryDB:
    return HistoryDB(cfg.db_path, cfg.images_dir)


@st.cache_resource
def _model_state() -> dict:
    """Общий для всех вкладок флаг «модель уже загружена» (живёт, пока запущен сервер)."""
    return {"ready": False}


def load_model():
    """Модель с нашим сообщением о загрузке вместо стандартного спиннера Streamlit: тот в светлой теме
    рисовался на чёрном фоне. Сообщение видно только при первой загрузке за запуск сервера."""
    state = _model_state()
    if state["ready"]:
        return get_detector()
    slot = st.empty()
    slot.markdown("<div class='fs-loading' role='status'>Загружаю модель распознавания… Только при первом запуске, "
                  "до минуты.</div>", unsafe_allow_html=True)
    try:
        loaded = get_detector()
        state["ready"] = True
        return loaded
    finally:
        slot.empty()


@st.cache_resource(show_spinner=False)
def get_detector():
    """Своя модель, если есть weights/best.pt; иначе стандартная COCO-модель; иначе офлайн-заглушка.

    Загружается один раз на запуск сервера (torch, веса, перенос на GPU/MPS) и сразу прогревается одним пустым
    кадром: иначе первое настоящее фото обрабатывалось бы в разы дольше остальных."""
    from PIL import Image

    from fruitscan.detector import load_detector  # тяжёлый импорт (torch) — только при первой детекции

    loaded = load_detector(cfg)
    try:
        loaded.detector.predict(Image.new("RGB", (cfg.imgsz, cfg.imgsz)), conf=float(cfg.conf_threshold))
    except Exception:  # прогрев — только ускорение; если не вышел, первая детекция просто будет медленнее
        pass
    return loaded


def show_mode_banner(loaded) -> None:
    if loaded.mode == "fallback":
        st.warning(loaded.message, icon="⚠️")
    elif loaded.mode == "stub":
        st.error(loaded.message, icon="🧪")


# ---------------- Озвучка ----------------
def autoplay_once(slot: str, key: str) -> bool:
    """Озвучивать сразу только новое и только одно за перерисовку страницы.
    Streamlit перерисовывает страницу при каждом действии; без этого фраза звучала бы заново при любом клике,
    и фразы накладывались бы друг на друга."""
    if st.session_state.get(f"_last_spoken_{slot}") == key:
        return False
    st.session_state[f"_last_spoken_{slot}"] = key  # уже показанное не озвучиваем позже «вдогонку»
    if not st.session_state.get("set_autoplay", False) or st.session_state.get("_spoke_this_run"):
        return False
    st.session_state["_spoke_this_run"] = True
    return True


def speak_button(text: str, slot: str, key: str) -> None:
    """Большая кнопка «Озвучить» на всю ширину панели."""
    components.html(
        speech_html(text, autoplay=autoplay_once(slot, key),
                    rate=SPEECH_RATES.get(st.session_state.get("set_rate_name"), 1.0), big=True),
        height=130,
    )


# ---------------- КБЖУ ----------------
@st.cache_resource
def get_foods():
    """Таблица USDA (data/nutrition_usda.csv) или None, если модуля/таблицы нет — тогда блок КБЖУ скрыт."""
    try:
        return nutrition.load_foods() if nutrition is not None else None
    except Exception:
        return None


def nutrition_block(counts: dict, photo_hash: str) -> dict | None:
    """Калории и БЖУ найденных фруктов. Массу вводит пользователь (так требуют условия); подсказка —
    количество × средний плод по USDA. Возвращает словарь для meta записи (→ JSON) или None."""
    foods = get_foods()
    present = [c for c in CLASS_NAMES if counts.get(c, 0) > 0]
    if foods is None or not present:
        return None
    defaults = nutrition.default_grams(counts, foods)
    st.markdown("<div class='fs-h2'>Калории и БЖУ</div>", unsafe_allow_html=True)
    cols = st.columns(2)
    grams = {}
    for i, c in enumerate(present):
        with cols[i % 2]:
            # ключ — по фото и количеству: у нового фото (или после смены порога) своя подсказка по массе
            grams[c] = st.number_input(f"{PLURAL_SHORT[c]}, г", 0, nutrition.MAX_GRAMS, value=defaults[c], step=10,
                                       key=f"grams_{photo_hash}_{c}_{counts[c]}")
            st.caption(f"≈ {nutrition.for_portion(foods[c], grams[c]).kcal:.0f} ккал")
    card = nutrition.make_card(grams, foods)
    t = card.total
    st.markdown(f"<div class='fs-kbju'><b>≈ {t.kcal:.0f} ккал</b><span>белки {t.protein:.1f} г · жиры {t.fat:.1f} г · "
                f"углеводы {t.carbs:.1f} г</span></div>", unsafe_allow_html=True)
    if access():
        components.html(speech_html(nutrition.card_phrase(card), autoplay=False, big=True, compact=True,
                                    label="🔊 Озвучить КБЖУ",
                                    rate=SPEECH_RATES.get(st.session_state.get("set_rate_name"), 1.0)), height=92)
    st.caption(nutrition.source_line(foods))
    return nutrition.card_to_dict(card, foods) if card.total_grams > 0 else None


def nutrition_line(meta: dict) -> None:
    """Строка КБЖУ в «Истории», если она была посчитана при сохранении."""
    n = meta.get("nutrition")
    if not n:
        return
    t, g = n["total"], sum(n["grams"].values())
    st.markdown(f"<div class='fs-kbju'><b>≈ {t['kcal']:.0f} ккал</b><span>в {g:.0f} г фруктов · белки {t['protein_g']:.1f} г · "
                f"жиры {t['fat_g']:.1f} г · углеводы {t['carbs_g']:.1f} г</span></div>", unsafe_allow_html=True)


# ---------------- Блоки результата ----------------
def counts_strip(counts: dict) -> None:
    """Сколько каждого вида — под фото во всех задачах, включая нули (обязательная функция ТЗ: количество объектов
    каждого класса). В «Найти фрукт» так видно и остальные фрукты на фото."""
    cells = "".join(f"<div class='fs-cnt{' zero' if counts[c] == 0 else ''}'><span>{esc(PLURAL_SHORT[c])}</span>"
                    f"<b>{counts[c]}</b></div>" for c in CLASS_NAMES)
    cells += f"<div class='fs-cnt total'><span>Всего</span><b>{sum(counts.values())}</b></div>"
    st.markdown(f"<div class='fs-cnts' role='group' aria-label='Количество по видам'>{cells}</div>",
                unsafe_allow_html=True)


def tips_block(tips: list[str]) -> None:
    for tip in tips:
        st.markdown(f"<div class='fs-tip' role='note'>💡 {esc(tip)}</div>", unsafe_allow_html=True)


def scene_panel(boxes, width: int) -> str:
    """«Что на фото»: заголовок с общим числом и список по видам. Возвращает фразу для озвучки."""
    rows = "".join(
        f"<li class='fs-row'><span><div class='fs-name'>{esc(it['label'])}</div>"
        f"<div class='fs-sub'>{esc(it['where'])}</div></span><span class='fs-num'>{it['count']}</span></li>"
        for it in scene_items(boxes, width)
    )
    st.markdown(f"<div class='fs-title'>{esc(scene_title(boxes))}</div><ul class='fs-list fs-grid'>{rows}</ul>",
                unsafe_allow_html=True)
    if any(b.confidence < LOW_CONFIDENCE for b in boxes):
        st.markdown("<div class='fs-sub'>Часть находок неуверенная — лучше переснять ближе и при хорошем свете.</div>",
                    unsafe_allow_html=True)
    return describe_scene(boxes, width)


def find_panel(boxes, width: int, height: int) -> tuple[str, str]:
    """«Найти фрукт»: плитки видов, заголовок и нумерованный список мест. Возвращает (вид, фраза для озвучки)."""
    choice = card_radio("Какой фрукт найти", CLASS_NAMES, horizontal=True, key="find_class",
                        format_func=lambda c: CLASS_LABELS_RU[c].capitalize())
    places = find_places(boxes, choice, width, height)
    items = "".join(f"<li>{esc(p)}</li>" for p in places)
    st.markdown(f"<div class='fs-title'>{esc(find_title(choice, len(places)))}</div>"
                + (f"<ol class='fs-places'>{items}</ol>" if places else ""), unsafe_allow_html=True)
    st.markdown("<div class='fs-sub'>На фото подсвечены только фрукты этого вида.</div>", unsafe_allow_html=True)
    return choice, find_phrase(boxes, choice, width, height)


def expected_inputs() -> dict:
    """Ожидаемое количество каждого вида. Значения живут в session_state и переходят на следующие снимки."""
    cols = st.columns(2)
    return {c: cols[i % 2].number_input(f"{PLURAL_SHORT[c]}, ожидаю", 0, 99, step=1, key=f"exp_{c}")
            for i, c in enumerate(CLASS_NAMES)}


def check_panel(counts: dict) -> tuple[dict, str]:
    """«Сверить с заказом»: ввод ожидаемого, строки сверки и итог. Возвращает (ожидаемое, фраза для озвучки)."""
    expected = expected_inputs()
    if expected_total(expected) == 0:
        hint = "Укажите, сколько фруктов каждого вида вы ожидаете — помощник скажет, чего не хватает и что лишнее."
        st.markdown(f"<div class='fs-sub'>{esc(hint)}</div>", unsafe_allow_html=True)
        return expected, hint
    rows = "".join(
        f"<li class='fs-row{'' if r['ok'] else ' bad'}'><span><div class='fs-name'>{esc(r['label'])}</div>"
        f"<div class='fs-sub'>ожидаю {r['expected']} · найдено {r['found']}</div></span>"
        f"<span class='fs-badge'>{esc(r['status'])}</span></li>"
        for r in check_rows(counts, expected) if r["expected"] or r["found"]
    )
    ok, title, lines = check_display(counts, expected)
    body = "".join(f"<div>{esc(line)}</div>" for line in lines)
    hint = "" if ok else "<div style='font-weight:600'>При сомнении переснимите ближе и при хорошем свете.</div>"
    st.markdown(f"<ul class='fs-list'>{rows}</ul><div class='fs-summary{'' if ok else ' bad'}' role='status'>"
                f"<b>{esc(title)}</b>{body}{hint}</div>", unsafe_allow_html=True)
    return expected, check_expected(counts, expected)[1]


def boxes_table(boxes) -> pd.DataFrame:
    return pd.DataFrame([
        {"Класс": CLASS_LABELS_RU[b.class_name], "Уверенность": round(b.confidence, 3),
         "x1": round(b.x1), "y1": round(b.y1), "x2": round(b.x2), "y2": round(b.y2)}
        for b in sorted(boxes, key=lambda b: -b.confidence)
    ])


# ---------------- Проверка ----------------
def pick_photo() -> tuple[bytes, str] | None:
    """Источник фото: камера или файл. Возвращает последнее выбранное фото (байты, имя) или None, пока фото нет.

    Фото держим в session_state["photo"], а сам виджет сразу сбрасываем (новый key):
    * файл — иначе Streamlit рисует в загрузчике карточку с именем файла и кнопку «+» (место занимают, пользу не несут);
    * камера — видоискатель снова «живой», и следующий снимок — одно нажатие, как в приложении камеры
      (без сброса пришлось бы сначала нажимать «Clear photo»).
    Новое фото из любого источника заменяет предыдущее."""
    source = card_radio("Откуда взять фото", ["Камера", "Файл", "Видео"], horizontal=True, key="source",
                        label_visibility="collapsed")
    if source == "Видео":
        return pick_video_frame()
    round_ = st.session_state.get("photo_round", 0)
    if source == "Камера":
        got = st.camera_input("Сделайте снимок фруктов", key=f"camera_{round_}", label_visibility="collapsed")
    else:
        got = st.file_uploader("Фотография (JPEG или PNG)", type=["jpg", "jpeg", "png"], key=f"upload_{round_}",
                               label_visibility="collapsed")
    if got is not None:
        data = got.getvalue()
        name = got.name if source == "Файл" else f"camera_{hashlib.sha256(data).hexdigest()[:8]}.jpg"
        st.session_state["photo"] = (data, name)
        st.session_state["photo_round"] = round_ + 1
        st.rerun()
    return st.session_state.get("photo")


def pick_video_frame() -> tuple[bytes, str] | None:
    """Видео (необязательное расширение ТЗ): фрукты за весь ролик считаются по одному разу (fruitscan.video),
    а выбранный кадр дальше идёт как обычное фото — его и сохраняем в историю («сохраняется выбранная сцена»)."""
    got = st.file_uploader("Видео (MP4 или MOV)", type=VIDEO_TYPES, key="video_upload", label_visibility="collapsed")
    if got is None:
        st.session_state.pop("video_res", None)
        return None
    data = got.getvalue()
    conf = float(st.session_state["set_conf"])
    key = f"{hashlib.sha256(data).hexdigest()[:12]}:{conf:.2f}"
    path = Path(tempfile.gettempdir()) / f"fruitscan_{key.split(':')[0]}{Path(got.name).suffix.lower()}"
    if st.session_state.get("video_key") != key:
        path.write_bytes(data)
        bar = st.progress(0.0, text="Смотрю видео…")
        try:
            res = analyze_video(path, load_model().detector, conf,
                                progress=lambda k, n: bar.progress(k / n, text=f"Смотрю видео: кадр {k} из {n}"))
        except ValueError:
            res = None
        bar.empty()
        if res is None or not res.frames:
            st.error("Не удалось прочитать видео. Подойдут MP4 и MOV с телефона.")
            return None
        st.session_state.update(video_key=key, video_res=res, video_pos=res.best_frame())
    res = st.session_state["video_res"]
    st.markdown("<div class='fs-sub'>За весь ролик — каждый фрукт один раз:</div>", unsafe_allow_html=True)
    counts_strip(res.counts)
    pos = st.slider("Кадр для сохранения", 0, len(res.frames) - 1, key="video_pos",
                    help="По умолчанию — кадр, где видно больше всего фруктов. Этот кадр показывается ниже и "
                         "сохраняется в историю.")
    frame = res.frames[pos]
    st.caption(f"Кадр {frame.index} из {res.n_frames} · {frame.time_s:.1f} с")
    buf = io.BytesIO()
    frame_image(path, frame.index).save(buf, "JPEG", quality=92)
    return buf.getvalue(), f"{Path(got.name).stem}_frame{frame.index}.jpg"


FRUIT_EMOJI = {"apple": "🍎", "banana": "🍌", "pear": "🍐", "orange": "🍊"}


def empty_state(helper: bool, source: str) -> None:
    """Пока фото нет: как пользоваться (по шагам) и что умеет находить модель — с калорийностью на 100 г (USDA)."""
    if helper:
        first = {"Камера": "Наведите камеру на фрукты и сделайте снимок",
                 "Файл": "Нажмите «Выбрать фото»", "Видео": "Нажмите «Выбрать видео»"}[source]
        steps = ["Выберите задачу сверху: что на фото, найти фрукт или сверить с заказом", first,
                 "Нажмите «Озвучить» — помощник прочитает результат и подскажет, если кадр неудачный"]
    else:
        first = {"Камера": "Сфотографируйте фрукты", "Файл": "Выберите фото с фруктами",
                 "Видео": "Выберите видео с фруктами"}[source]
        steps = [first, "Модель обведёт и посчитает каждый фрукт",
                 "Калории и БЖУ посчитаются сами; массу можно поправить"]
    rows = "".join(f"<li class='fs-row'><span class='fs-name'>{i}. {esc(t)}</span></li>" for i, t in enumerate(steps, 1))
    st.markdown(f"<div class='fs-h2'>Как это работает</div><ul class='fs-list fs-steps'>{rows}</ul>",
                unsafe_allow_html=True)
    foods = get_foods()
    cells = "".join(
        f"<div class='fs-cnt'><span>{FRUIT_EMOJI[c]} {esc(CLASS_LABELS_RU[c].capitalize())}</span>"
        + (f"<b>{nutrition.for_portion(foods[c], 100).kcal:.0f}</b><span>ккал / 100 г</span>" if foods else "")
        + "</div>" for c in CLASS_NAMES)
    st.markdown(f"<div class='fs-h2'>Что находит модель</div><div class='fs-cnts fs-fruits'>{cells}</div>",
                unsafe_allow_html=True)
    if foods:
        st.caption(nutrition.source_line(foods))


def page_detect(db: HistoryDB) -> None:
    conf = float(st.session_state["set_conf"])  # по умолчанию — порог из config.yaml (подобран на своей проверочной части)
    helper = access()  # 👓: три задачи, озвучка и советы; без него — только счётчик калорий
    if helper:
        st.markdown("<div class='fs-h'>Что нужно сделать?</div>", unsafe_allow_html=True)
        mode = card_radio("Что нужно сделать?", list(MODES), horizontal=True, key="mode", label_visibility="collapsed",
                          format_func=lambda m: MODES[m][0], captions=[MODES[m][1] for m in MODES])
    else:
        mode = "scene"

    left, right = st.columns([3, 2], gap="large")
    with left:
        photo = pick_photo()
    if photo is None:
        with right:
            source = st.session_state.get("source", "Файл")
            if source == "Видео":
                title = "Выберите видео"
                about = ("Помощник просмотрит ролик, посчитает каждый фрукт один раз и скажет результат вслух. "
                         "Потом можно выбрать кадр и сохранить его в историю." if helper else
                         "Посчитаем каждый фрукт в ролике один раз; кадр для калорий и сохранения выберете ползунком.")
            else:
                title = "Сделайте снимок" if source == "Камера" else "Выберите фото"
                about = ("Помощник найдёт яблоки, бананы, груши и апельсины, скажет результат вслух и подскажет, "
                         "как переснять, если кадр неудачный." if helper else
                         "Найдём яблоки, бананы, груши и апельсины и посчитаем калории и БЖУ.")
            st.markdown(f"<div class='fs-title'>{title}</div><div class='fs-sub'>{about}</div>", unsafe_allow_html=True)
            empty_state(helper, source)
        return
    data, photo_name = photo
    try:
        image = open_image(data)
    except Exception:
        st.error("Не удалось открыть файл как изображение JPEG/PNG.")
        return

    loaded = load_model()
    detector = loaded.detector
    with st.spinner("Ищу фрукты…"):
        # Один проход с порогом пониже: всё, что показывается, сохраняется и выгружается, — только рамки ≥ conf
        # (их набор тот же, что при проходе с conf: NMS по классу сначала оставляет более уверенные рамки; это
        # проверяет tests/test_doubt_probe.py на итоговых весах). Остальные кандидаты — только повод для совета.
        probe = min(conf, DOUBT_CONF)
        if tiled := bool(st.session_state.get("set_tiled")):
            # «Много фруктов»: фото режется на перекрывающиеся части (fruitscan.tiling), ~7–10 проходов модели
            from fruitscan.tiling import predict_tiled

            t0 = time.perf_counter()
            found = predict_tiled(detector.predict, image, probe)
            ms = (time.perf_counter() - t0) * 1000
        else:
            found, ms = detector.predict_timed(image, probe)
    boxes = [b for b in found if b.confidence >= conf]
    doubtful = len(found) - len(boxes)
    counts = count_by_class(boxes)
    tips = shooting_tips(boxes, image, doubtful=doubtful) if helper else []
    if not tiled and any("кучей" in t for t in tips):
        tips.append("Если фруктов много, включите в «Настройках» режим «Много фруктов»: модель посчитает их по частям.")
    photo_key = f"{hashlib.sha256(data).hexdigest()[:12]}:{conf:.2f}"
    find_class = st.session_state.get("find_class", CLASS_NAMES[0])
    shown = [b for b in boxes if b.class_name == find_class] if mode == "find" else boxes

    st.session_state["last_run"] = {"ms": ms, "device": str(detector.device)}  # видно в «Настройках»

    with left:
        show_mode_banner(loaded)
        if abs(conf - float(cfg.conf_threshold)) > 1e-9:  # чтобы не забыть, что порог меняли
            st.caption(f"Порог уверенности изменён в «Настройках»: {conf:.2f} (обычно {cfg.conf_threshold:.2f}).")
        st.image(draw_for_display(image, shown))
        counts_strip(counts)
        tips_block(tips)

    with right:
        expected = {c: st.session_state.get(f"exp_{c}", 0) for c in CLASS_NAMES}
        if not helper:  # счётчик калорий: итог по фото и сразу КБЖУ
            expected = {}
            st.markdown(f"<div class='fs-title'>{esc(scene_title(boxes))}</div>", unsafe_allow_html=True)
            if not boxes:
                st.markdown("<div class='fs-sub'>Фрукты не найдены — считать нечего. Попробуйте другое фото.</div>",
                            unsafe_allow_html=True)
        elif mode == "scene":
            text, param = scene_panel(boxes, image.width), ""
        elif mode == "find":
            param, text = find_panel(boxes, image.width, image.height)
        else:
            expected, text = check_panel(counts)
            param = str(sorted(expected.items()))
        if helper:
            speak_button(" ".join([text, *tips]), "result", f"{photo_key}:{mode}:{param}")
        kbju = nutrition_block(counts, photo_key.split(":")[0])

        with st.form("save_form", clear_on_submit=True):
            note = st.text_input("Заметка к сцене (необязательно)")
            if stretched(st.form_submit_button, "Сохранить в историю", type="primary"):
                model_name = cfg.model_name if loaded.mode == "trained" else f"{detector.weights.name} ({loaded.mode})"
                scene_id = db.save_scene(
                    data, boxes, original_name=photo_name, model_name=model_name,
                    conf_threshold=conf, note=note,
                    # справочное (время, устройство, TTA) в интерфейсе не показываем, но сохраняем — оно попадает в JSON
                    meta={"detector_mode": loaded.mode, "tips": tips, "processing_ms": round(ms, 1),
                          "doubtful_below_threshold": doubtful,
                          "device": str(detector.device), "tta": bool(cfg.tta), "imgsz": cfg.imgsz, "tiled": tiled,
                          "helper_mode": helper,
                          **({"expected": expected} if expected_total(expected) else {}),
                          **({"nutrition": kbju} if kbju else {}),
                          **({"video": st.session_state["video_res"].summary() | {"frame": photo_name}}
                             if st.session_state.get("source") == "Видео" and "video_res" in st.session_state
                             else {})},
                )
                st.success(f"Сцена сохранена в историю (№{scene_id}).")


# ---------------- История ----------------
RECORD_FORMS = ("запись", "записи", "записей")


def scene_label(scene: dict) -> str:
    """«№5 · 05.12 10:20 · 2 фрукта» — для выбора записи."""
    when = scene["created_at"]  # ISO: 2026-12-05T10:20:31+03:00
    total = scene["total"]
    what = f"{total} {plural_form(total, NOUNS['fruit'][0])}" if total else "фруктов нет"
    return f"№{scene['id']} · {when[8:10]}.{when[5:7]} {when[11:16]} · {what}"


def _history_step(ids: list[int], delta: int) -> None:
    """Кнопки «◀ Новее / Старее ▶»: сдвигают выбранную запись (список — новые сверху)."""
    i = ids.index(st.session_state["hist_id"]) if st.session_state.get("hist_id") in ids else 0
    st.session_state["hist_id"] = ids[max(0, min(len(ids) - 1, i + delta))]


def record_actions(db: HistoryDB, scene: dict) -> None:
    """Одна строка: выгрузить эту запись (JSON, CSV с рамками) или удалить её. Удаление — в два шага."""
    sid = scene["id"]
    st.markdown("<div class='fs-h2'>Эта запись</div>", unsafe_allow_html=True)
    c_json, c_csv, c_del = st.columns([1, 1, 1.4])
    with c_json:
        stretched(st.download_button, "JSON", to_json([scene]), f"fruitscan_{sid}.json", "application/json",
                  key=f"dl_fruitscan_{sid}_json")
    with c_csv:
        stretched(st.download_button, "CSV", to_csv_detections([scene]), f"fruitscan_{sid}_boxes.csv", "text/csv",
                  key=f"dl_fruitscan_{sid}_boxes")
    confirming = st.session_state.get("hist_confirm_delete") == sid
    with c_del:
        if stretched(st.button, "🗑 Удалить", key="hist_del", disabled=confirming):
            st.session_state["hist_confirm_delete"] = sid
            st.rerun()
    if not confirming:
        return
    st.markdown(f"<div class='fs-tip'>Удалить запись №{sid}? Восстановить её будет нельзя.</div>",
                unsafe_allow_html=True)
    yes, no = st.columns(2)
    with yes:
        if stretched(st.button, "Да, удалить", type="primary", key="hist_del_yes"):
            db.delete_scene(sid)
            st.session_state.pop("hist_confirm_delete", None)
            st.rerun()  # выбор записи сам перейдёт на самую новую
    with no:
        if stretched(st.button, "Отмена", key="hist_del_no"):
            st.session_state.pop("hist_confirm_delete", None)
            st.rerun()


def whole_history_actions(scenes: list[dict], n_records: str) -> None:
    """Выгрузка всей истории: JSON, CSV с количеством по сценам, CSV со всеми рамками — одной строкой."""
    st.markdown(f"<div class='fs-h2'>Вся история ({n_records})</div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        stretched(st.download_button, "JSON", to_json(scenes), "fruitscan_history.json", "application/json",
                  key="dl_fruitscan_history_json")
    with c2:
        stretched(st.download_button, "CSV: количество", to_csv_summary(scenes), "fruitscan_history_counts.csv",
                  "text/csv", key="dl_fruitscan_history_counts")
    with c3:
        stretched(st.download_button, "CSV: все рамки", to_csv_detections(scenes), "fruitscan_history_boxes.csv",
                  "text/csv", key="dl_fruitscan_history_boxes")
    with st.expander("Таблица всех записей"):
        table = pd.DataFrame([
            {"№": s["id"], "Дата": s["created_at"].replace("T", " ")[:16], "Файл": s["original_name"],
             **{CLASS_LABELS_RU[c]: s["counts"][c] for c in CLASS_NAMES}, "Всего": s["total"], "Заметка": s["note"]}
            for s in scenes
        ])
        if access():
            st.dataframe(table, hide_index=True)
        else:  # таблица-холст st.dataframe не берёт светлые цвета из CSS — в светлой теме обычная таблица
            st.table(table.set_index("№"))


def page_history(db: HistoryDB) -> None:
    scenes = db.list_scenes()  # новые сверху; база SQLite — история переживает перезапуск приложения
    n = len(scenes)
    n_records = f"{n} {plural_form(n, RECORD_FORMS)}"
    st.markdown(f"<div class='fs-h'>История{' · ' + n_records if n else ''}</div>", unsafe_allow_html=True)
    if not scenes:
        st.markdown("<div class='fs-title'>Пока пусто</div><div class='fs-sub'>Сохраните результат в разделе «Проверка» — "
                    "он останется здесь и после перезапуска приложения.</div>", unsafe_allow_html=True)
        return

    by_id = {s["id"]: s for s in scenes}
    ids = list(by_id)
    if st.session_state.get("hist_id") not in by_id:  # первая загрузка или запись удалили
        st.session_state["hist_id"] = ids[0]
    current = st.session_state["hist_id"]
    newer, pick, older = st.columns([1, 3, 1], vertical_alignment="center")
    with newer:
        stretched(st.button, "◀ Новее", key="hist_newer", on_click=_history_step, args=(ids, -1),
                  disabled=current == ids[0])
    with pick:
        sid = st.selectbox("Запись", ids, key="hist_id", format_func=lambda i: scene_label(by_id[i]),
                           label_visibility="collapsed")
    with older:
        stretched(st.button, "Старее ▶", key="hist_older", on_click=_history_step, args=(ids, 1),
                  disabled=current == ids[-1])

    scene = by_id[sid]
    path = db.image_path(scene)
    left, right = st.columns([3, 2], gap="large")
    with left:
        if path.exists():
            st.image(draw_for_display(open_image(path), scene["boxes"]))
            counts_strip(scene["counts"])
        else:
            st.error(f"Файл изображения не найден: {path}")
        when = scene["created_at"]
        not_ours = " · распознано не нашей моделью" if scene["meta"].get("detector_mode", "trained") != "trained" else ""
        st.caption(f"Сохранено {when[8:10]}.{when[5:7]}.{when[:4]} {when[11:16]}{not_ours}")
    with right:
        text = scene_panel(scene["boxes"], scene["width"] or 1)
        if scene["meta"].get("expected"):
            ok, title, lines = check_display(scene["counts"], scene["meta"]["expected"])
            body = "".join(f"<div>{esc(line)}</div>" for line in lines)
            st.markdown(f"<div class='fs-summary{'' if ok else ' bad'}'><b>Сверка при сохранении: {esc(title)}</b>"
                        f"{body}</div>", unsafe_allow_html=True)
        if access():
            speak_button(text, "history", f"history:{sid}")
        nutrition_line(scene["meta"])
        if scene["note"]:
            st.markdown(f"<div class='fs-note'>Заметка: {esc(scene['note'])}</div>", unsafe_allow_html=True)

    # Выгрузка всей истории и этой записи — одним уровнем под фото и результатом. Модель, порог, время обработки
    # в интерфейсе не показываются, но есть в JSON (и модель с порогом — в CSV с количеством).
    left, right = st.columns([3, 2], gap="large")
    with left:
        whole_history_actions(scenes, n_records)
    with right:
        record_actions(db, scene)
        if scene["boxes"]:
            with st.expander("Все рамки: класс, уверенность, координаты"):
                if access():
                    st.dataframe(boxes_table(scene["boxes"]), hide_index=True)
                else:  # таблица-холст st.dataframe не берёт светлые цвета из CSS — в светлой теме обычная таблица
                    st.table(boxes_table(scene["boxes"]).set_index("Класс"))


# ---------------- Настройки ----------------
SPEECH_RATES = {"Медленно": 0.8, "Обычно": 1.0, "Быстро": 1.3}


def init_settings() -> None:
    st.session_state.setdefault("set_autoplay", False)  # озвучка по кнопке; автоозвучка — в «Настройках»
    st.session_state.setdefault("set_rate_name", "Обычно")
    st.session_state.setdefault("set_conf", float(cfg.conf_threshold))
    st.session_state.setdefault("set_tiled", False)
    st.session_state.setdefault("source", "Файл")  # по умолчанию — загрузка файла, а не камера
    # Выбор источника и задачи не сбрасывается при переходе в «Историю» / «Настройки» и обратно: Streamlit стирает
    # состояние виджетов, которых нет на странице, а повторное присваивание делает его обычным значением сессии.
    for key in ("source", "mode", "find_class"):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]
    st.session_state.setdefault("set_access", False)  # 👓 — режим для слабовидящих; по умолчанию светлая тема


def _reset_conf() -> None:
    st.session_state["set_conf"] = float(cfg.conf_threshold)


def timing_lines(db: HistoryDB) -> list[str]:
    """Время обработки: последнее фото в этом окне и сводка по сохранённым записям (переживает перезапуск)."""
    lines = []
    last = st.session_state.get("last_run")
    if last:
        lines.append(f"Последнее фото: {last['ms']:.0f} мс")
    ms = [s["meta"]["processing_ms"] for s in db.list_scenes()
          if s["meta"].get("detector_mode") == "trained" and s["meta"].get("processing_ms") is not None]
    if ms:
        lines.append(f"По истории ({len(ms)} фото): в среднем {sum(ms) / len(ms):.0f} мс, от {min(ms):.0f} до "
                     f"{max(ms):.0f} мс")
    if not lines:
        lines.append("Время обработки появится после первого фото на «Проверке».")
    return lines


def page_settings(db: HistoryDB) -> None:
    """Голос, порог уверенности и справка о модели — всё, что не нужно на экране «Проверки»."""
    left, right = st.columns([3, 2], gap="large")
    with left:
        if access():  # голос — только в режиме для слабовидящих (👓)
            st.markdown("<div class='fs-h'>Голос</div>", unsafe_allow_html=True)
            persistent(st.checkbox, "Озвучивать результат сразу", "set_autoplay",
                       help="Браузер может заблокировать автозапуск — тогда нажмите «Озвучить».")
            persistent(card_radio, "Скорость речи", "set_rate_name", list(SPEECH_RATES), horizontal=True)

        default = float(cfg.conf_threshold)
        st.markdown("<div class='fs-h'>Распознавание</div>", unsafe_allow_html=True)
        persistent(st.slider, "Порог уверенности", "set_conf", 0.05, 0.95, step=0.05,
                   help=f"Рамки с уверенностью ниже порога не показываются. Ниже — находит больше, но чаще ошибается. "
                        f"По умолчанию {default:.2f}: подобран на нашей проверочной части, метрики в README — с ним.")
        stretched(st.button, f"Вернуть {default:.2f}", key="conf_reset", on_click=_reset_conf,
                  disabled=abs(st.session_state["set_conf"] - default) < 1e-9)
        persistent(st.checkbox, "Много фруктов (медленнее)", "set_tiled",
                   help="Для куч и прилавков: фото режется на части, и каждая проверяется отдельно, поэтому мелкие фрукты "
                        "не теряются. В 7–10 раз медленнее. Результат по-прежнему только с рамками не ниже порога.")
    with right:
        loaded = load_model()
        st.markdown("<div class='fs-h'>Модель</div>", unsafe_allow_html=True)
        show_mode_banner(loaded)
        from fruitscan.detector import hardware_info

        device = str(loaded.detector.device)
        name = cfg.model_name if loaded.mode == "trained" else f"{loaded.detector.weights.name} ({loaded.mode})"
        lines = [f"Модель: {name}", f"Веса: {cfg.weights}", f"Размер входа: {cfg.imgsz} px · "
                 f"TTA: {'вкл' if cfg.tta else 'выкл'} · NMS IoU: {cfg.iou_nms}", f"Устройство: {device}",
                 f"Компьютер: {hardware_info(device)}"]
        lines += timing_lines(db)
        st.markdown("".join(f"<div class='fs-sub'>{esc(x)}</div>" for x in lines), unsafe_allow_html=True)


def main() -> None:
    st.session_state["_spoke_this_run"] = False  # см. autoplay_once
    init_settings()
    css = (CSS if access() else CSS + CSS_PLAIN).replace("GLASSES_ICON", f'url("{GLASSES_PNG}")')
    st.markdown(css, unsafe_allow_html=True)
    db = get_db()
    brand, nav = st.columns([2, 3], vertical_alignment="center")
    with brand:
        glasses, name = st.columns([1, 3], vertical_alignment="center")
        with glasses:
            on = access()
            stretched(st.button, "Режим для слабовидящих", key="access", on_click=_toggle_access, type="primary" if on else "secondary",
                      help="Режим для слабовидящих: включён" if on else "Режим для слабовидящих: выключен")
        name.markdown("<div class='fs-brand'>FruitScan</div>", unsafe_allow_html=True)
    with nav:
        page = card_radio("Раздел", ["Проверка", "История", "Настройки"], horizontal=True, key="page",
                          label_visibility="collapsed")
    if page == "Проверка":
        page_detect(db)
    elif page == "История":
        page_history(db)
    else:
        page_settings(db)


main()
