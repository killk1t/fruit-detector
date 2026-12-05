"""Веб-интерфейс FruitScan.

Запуск из корня репозитория:
    streamlit run app/streamlit_app.py

Раздел «Детекция»: загрузка JPEG/PNG или снимок с камеры -> рамки, классы, уверенность, количество по классам -> сохранение в историю.
Раздел «История»: сохранённые сцены (переживают перезапуск — лежат в SQLite), просмотр, экспорт в CSV/JSON.
Голосовой помощник: результат описывается короткой фразой по-русски и озвучивается кнопкой (или сразу).
Помощник для слабовидящих (fruitscan.assist): советы, как переснять; «найти фрукт»; сверка с ожидаемым набором.

Пока нет обученных весов (weights/best.pt), приложение работает на стандартной COCO-модели или на офлайн-заглушке —
об этом всегда предупреждает баннер вверху страницы (см. fruitscan.detector.load_detector).
"""

import hashlib
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitscan.boxes import count_by_class  # noqa: E402
from fruitscan.classes import CLASS_LABELS_RU, CLASS_NAMES  # noqa: E402
from fruitscan.config import Config  # noqa: E402
from fruitscan.db import HistoryDB  # noqa: E402
from fruitscan.draw import draw_boxes  # noqa: E402
from fruitscan.export import to_csv_detections, to_csv_summary, to_json  # noqa: E402
from fruitscan.images import open_image  # noqa: E402
from fruitscan.assist import check_expected, expected_total, find_phrase, shooting_tips  # noqa: E402
from fruitscan.voice import describe_scene, speech_html  # noqa: E402

st.set_page_config(page_title="FruitScan", page_icon="🍎", layout="wide")
cfg = Config.load()


@st.cache_resource
def get_db() -> HistoryDB:
    return HistoryDB(cfg.db_path, cfg.images_dir)


@st.cache_resource
def get_detector():
    """Своя модель, если есть weights/best.pt; иначе стандартная COCO-модель; иначе офлайн-заглушка."""
    from fruitscan.detector import load_detector  # тяжёлый импорт (torch) — только при первой детекции

    return load_detector(cfg)


def show_mode_banner(loaded) -> None:
    if loaded.mode == "fallback":
        st.warning(loaded.message, icon="⚠️")
    elif loaded.mode == "stub":
        st.error(loaded.message, icon="🧪")


def autoplay_once(slot: str, key: str) -> bool:
    """Озвучивать сразу только новое и только одно за перерисовку страницы.
    Streamlit перерисовывает страницу при каждом действии; без этого фраза о фото звучала бы заново,
    например, при выборе фрукта для поиска, и фразы накладывались бы друг на друга."""
    if st.session_state.get(f"_last_spoken_{slot}") == key:
        return False
    st.session_state[f"_last_spoken_{slot}"] = key  # уже показанное не озвучиваем позже «вдогонку»
    if not st.session_state.get("voice_autoplay", False) or st.session_state.get("_spoke_this_run"):
        return False
    st.session_state["_spoke_this_run"] = True
    return True


def speak_button(text: str, slot: str, key: str) -> None:
    components.html(
        speech_html(text, autoplay=autoplay_once(slot, key), rate=st.session_state.get("voice_rate", 1.0)),
        height=70,
    )


def voice_block(boxes, image_width: int, tips: list[str] | None = None, key: str = "") -> None:
    """Голосовой помощник: крупный текст (его читает экранный диктор) + советы по съёмке + кнопки озвучки."""
    text = describe_scene(boxes, image_width)
    st.markdown(f"#### 🗣 {text}")
    for tip in tips or []:
        st.info(tip, icon="💡")
    speak_button(" ".join([text, *(tips or [])]), "scene", key or text)


def find_block(boxes, width: int, height: int, key: str) -> None:
    """«Найти фрукт»: где лежит выбранный вид, словами и голосом."""
    choice = st.radio(
        "🔎 Найти фрукт", ["—", *CLASS_NAMES], horizontal=True, key="find_class",
        format_func=lambda c: "не искать" if c == "—" else CLASS_LABELS_RU[c],
        help="Помощник скажет, где на фото лежит выбранный фрукт: слева или справа, вверху или внизу.",
    )
    if choice == "—":
        return
    text = find_phrase(boxes, choice, width, height)
    st.markdown(f"**{text}**")
    speak_button(text, "find", f"{key}:{choice}")


def expected_block(counts: dict, key: str) -> dict:
    """Сверка с ожидаемым набором (например, с составом заказа). Возвращает ожидаемые количества."""
    with st.expander("📋 Сверка с ожидаемым набором (например, с заказом)",
                     expanded=expected_total({c: st.session_state.get(f"exp_{c}", 0) for c in CLASS_NAMES}) > 0):
        cols = st.columns(len(CLASS_NAMES))
        expected = {c: col.number_input(CLASS_LABELS_RU[c].capitalize(), 0, 99, step=1, key=f"exp_{c}")
                    for col, c in zip(cols, CLASS_NAMES)}
        if expected_total(expected) == 0:
            st.caption("Укажите, сколько фруктов каждого вида должно быть на фото — помощник скажет, "
                       "чего не хватает и что лишнее. Значения сохраняются для следующих снимков.")
            return expected
        ok, text = check_expected(counts, expected)
        (st.success if ok else st.error)(text)
        speak_button(text, "check", f"{key}:{sorted(expected.items())}")
        st.caption("Сверка верит модели: пропущенный фрукт будет «не хватать». Если не сходится — переснимите "
                   "ближе и при хорошем свете, прежде чем делать выводы.")
    return expected


def boxes_table(boxes) -> pd.DataFrame:
    return pd.DataFrame([
        {"Класс": CLASS_LABELS_RU[b.class_name], "Уверенность": round(b.confidence, 3),
         "x1": round(b.x1), "y1": round(b.y1), "x2": round(b.x2), "y2": round(b.y2)}
        for b in sorted(boxes, key=lambda b: -b.confidence)
    ])


def show_counts(counts: dict) -> None:
    cols = st.columns(len(CLASS_NAMES) + 1)
    for col, c in zip(cols, CLASS_NAMES):
        col.metric(CLASS_LABELS_RU[c].capitalize(), counts[c])
    cols[-1].metric("Всего", sum(counts.values()))


# ---------------- Детекция ----------------
def pick_photo() -> tuple[bytes, str] | None:
    """Источник фото: файл или камера. Возвращает (байты картинки, имя) или None, пока фото нет."""
    source = st.radio(
        "Откуда взять фото", ["Файл", "Камера"], horizontal=True,
        help="Камера работает прямо в браузере: при первом снимке браузер спросит разрешение.",
    )
    if source == "Камера":
        shot = st.camera_input("Сфотографируйте фрукты")
        if shot is None:
            st.info("Наведите камеру на фрукты и нажмите кнопку снимка под изображением.")
            return None
        data = shot.getvalue()
        return data, f"camera_{hashlib.sha256(data).hexdigest()[:8]}.jpg"  # имя не меняется при перерисовке страницы
    upload = st.file_uploader("Фотография (JPEG или PNG)", type=["jpg", "jpeg", "png"])
    if upload is None:
        st.info("Загрузите фото — приложение найдёт яблоки, бананы, груши и апельсины.")
        return None
    return upload.getvalue(), upload.name


def page_detect(db: HistoryDB) -> None:
    st.header("Детекция и подсчёт фруктов")
    conf = st.sidebar.slider(
        "Порог уверенности", 0.05, 0.95, float(cfg.conf_threshold), 0.01,
        help=f"Рабочий порог {cfg.conf_threshold:.2f} выбран на собственной проверочной части. "
             "Меняйте только для экспериментов.",
    )
    photo = pick_photo()
    if photo is None:
        return
    data, photo_name = photo
    try:
        image = open_image(data)
    except Exception:
        st.error("Не удалось открыть файл как изображение JPEG/PNG.")
        return

    loaded = get_detector()
    detector = loaded.detector
    show_mode_banner(loaded)

    with st.spinner("Ищу фрукты…"):
        boxes, ms = detector.predict_timed(image, conf)
    counts = count_by_class(boxes)

    photo_key = f"{hashlib.sha256(data).hexdigest()[:12]}:{conf:.2f}"
    tips = shooting_tips(boxes, image)

    left, right = st.columns([3, 2])
    with left:
        st.image(draw_boxes(image, boxes), caption=photo_name)
    with right:
        show_counts(counts)
        st.caption(f"Обработка: {ms:.0f} мс · устройство: {detector.device} · порог: {conf:.2f}")
        voice_block(boxes, image.width, tips, key=photo_key)
        find_block(boxes, image.width, image.height, photo_key)
        expected = expected_block(counts, photo_key)
        if boxes:
            st.dataframe(boxes_table(boxes), hide_index=True)

        with st.form("save_form", clear_on_submit=True):
            note = st.text_input("Заметка к сцене (необязательно)")
            if st.form_submit_button("Сохранить в историю", type="primary"):
                model_name = cfg.model_name if loaded.mode == "trained" else f"{detector.weights.name} ({loaded.mode})"
                scene_id = db.save_scene(
                    data, boxes, original_name=photo_name, model_name=model_name,
                    conf_threshold=conf, note=note,
                    meta={"detector_mode": loaded.mode, "tips": tips,
                          **({"expected": expected} if expected_total(expected) else {})},
                )
                st.success(f"Сцена сохранена в историю (№{scene_id}).")


# ---------------- История ----------------
def page_history(db: HistoryDB) -> None:
    st.header("История сохранённых результатов")
    scenes = db.list_scenes()
    if not scenes:
        st.info("История пуста. Сохраните результат на странице «Детекция».")
        return

    st.dataframe(pd.DataFrame([
        {"№": s["id"], "Дата": s["created_at"].replace("T", " ")[:19], "Файл": s["original_name"],
         **{CLASS_LABELS_RU[c]: s["counts"][c] for c in CLASS_NAMES}, "Всего": s["total"], "Заметка": s["note"]}
        for s in scenes
    ]), hide_index=True)

    by_id = {s["id"]: s for s in scenes}
    label = lambda i: f"№{i} · {by_id[i]['created_at'][:16].replace('T', ' ')} · {by_id[i]['original_name']}"  # noqa: E731

    st.subheader("Экспорт")
    select_all = st.checkbox("Выбрать всю историю")
    chosen = list(by_id) if select_all else st.multiselect("Записи для выгрузки", list(by_id), format_func=label)
    if chosen:
        selected = [by_id[i] for i in chosen]
        c1, c2, c3 = st.columns(3)
        c1.download_button("JSON (всё)", to_json(selected), "fruitscan_export.json", "application/json")
        c2.download_button("CSV: количество по сценам", to_csv_summary(selected), "fruitscan_counts.csv", "text/csv")
        c3.download_button("CSV: все рамки", to_csv_detections(selected), "fruitscan_boxes.csv", "text/csv")
    else:
        st.caption("Выберите записи, чтобы выгрузить их в CSV или JSON.")

    st.subheader("Просмотр сцены")
    sid = st.selectbox("Сцена", list(by_id), format_func=label)
    scene = by_id[sid]
    path = db.image_path(scene)
    left, right = st.columns([3, 2])
    with left:
        if path.exists():
            st.image(draw_boxes(open_image(path), scene["boxes"]))
        else:
            st.error(f"Файл изображения не найден: {path}")
    with right:
        show_counts(scene["counts"])
        st.caption(f"Модель: {scene['model_name']} · порог: {scene['conf_threshold']}")
        if scene["meta"].get("detector_mode", "trained") != "trained":
            st.warning("Этот результат получен не обученной моделью, а стандартной или демо-заглушкой.")
        voice_block(scene["boxes"], scene["width"] or 1, key=f"history:{sid}")
        if scene["meta"].get("expected"):
            ok, text = check_expected(scene["counts"], scene["meta"]["expected"])
            (st.success if ok else st.error)(f"Сверка при сохранении: {text}")
        if scene["note"]:
            st.write(f"Заметка: {scene['note']}")
        if scene["boxes"]:
            st.dataframe(boxes_table(scene["boxes"]), hide_index=True)
        if st.checkbox("Удалить эту запись"):
            if st.button("Подтвердить удаление", type="secondary"):
                db.delete_scene(sid)
                st.rerun()


def main() -> None:
    st.session_state["_spoke_this_run"] = False  # см. autoplay_once
    db = get_db()
    st.sidebar.title("🍎 FruitScan")
    page = st.sidebar.radio("Раздел", ["Детекция", "История"])
    st.sidebar.subheader("🔊 Голосовой помощник")
    st.sidebar.checkbox("Озвучивать результат сразу", key="voice_autoplay",
                        help="Браузер может заблокировать автозапуск — тогда нажмите «Озвучить результат».")
    st.sidebar.select_slider("Скорость речи", options=[0.75, 1.0, 1.25, 1.5], value=1.0, key="voice_rate")
    st.sidebar.caption(f"Модель: {cfg.model_name}\n\nВеса: {cfg.weights.name}")
    if page == "Детекция":
        page_detect(db)
    else:
        page_history(db)


main()
