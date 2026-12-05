"""Прогон веб-интерфейса целиком, без браузера: все три задачи раздела «Проверка», сохранение, «История», экспорт.

* ``test_app_flow_with_fake_streamlit`` выполняется всегда: модуль ``streamlit`` подменяется маленькой заглушкой
  (виджеты возвращают заданные в тесте значения, вывод собирается в список), и ``app/streamlit_app.py`` выполняется как
  скрипт. Ловит NameError/TypeError и ошибки логики страниц даже там, где Streamlit не установлен.
* ``test_app_flow_with_streamlit_apptest`` — тот же сценарий через официальный ``streamlit.testing.v1.AppTest``,
  если Streamlit установлен.

В обоих тестах детектор — офлайн-заглушка ``StubDetector`` (детерминированные рамки, без torch), а база и картинки
истории — во временной папке, так что настоящая ``storage/`` не трогается.
"""

from __future__ import annotations

import dataclasses
import io
import runpy
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

import fruitscan.detector as detector_module
from fruitscan.config import Config
from fruitscan.db import HistoryDB
from fruitscan.detector import LoadedDetector, StubDetector

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def _jpeg() -> bytes:
    img = Image.new("RGB", (640, 480), (150, 150, 150))
    img.paste((200, 40, 40), (100, 100, 260, 260))
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture
def app_env(tmp_path, monkeypatch):
    """Временная база и картинки истории + детектор-заглушка вместо модели."""
    cfg = dataclasses.replace(Config.load(), db_path=tmp_path / "history.sqlite", images_dir=tmp_path / "images")
    monkeypatch.setattr(Config, "load", classmethod(lambda cls, path=None: cfg))
    monkeypatch.setattr(detector_module, "load_detector",
                        lambda _cfg: LoadedDetector(StubDetector(), "stub", "ДЕМО-ЗАГЛУШКА (тест)"))
    return cfg


# ---------------- заглушка streamlit ----------------
class _Rerun(Exception):
    pass


class _Ctx:
    """Колонка / форма / раскрывашка / боковая панель: контекстный менеджер с теми же методами, что у st."""

    def __init__(self, st):
        self._st = st

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __getattr__(self, name):
        return getattr(self._st, name)


class FakeStreamlit(types.ModuleType):
    """Минимум API, который использует приложение. Значение виджета: choices[key] → прежнее значение из
    session_state (как у настоящих виджетов между перерисовками) → значение по умолчанию."""

    def __init__(self, state: dict, choices: dict, photo: bytes | None):
        super().__init__("streamlit")
        self.session_state, self.choices, self.photo, self.out = state, choices, photo, []
        self.sidebar = _Ctx(self)

    # раскладка и служебное
    def set_page_config(self, **kw):
        pass

    def cache_resource(self, func=None, **kw):  # и @st.cache_resource, и @st.cache_resource(show_spinner=...)
        return func if func is not None else (lambda f: f)

    def columns(self, spec, **kw):
        return [_Ctx(self) for _ in range(spec if isinstance(spec, int) else len(spec))]

    def expander(self, *a, **kw):
        return _Ctx(self)

    form = spinner = expander

    def empty(self):
        return _Ctx(self)

    def rerun(self):
        raise _Rerun

    # вывод
    def markdown(self, body, **kw):
        self.out.append(str(body))

    caption = info = warning = error = success = write = markdown

    def image(self, *a, **kw):
        self.out.append("<image>")

    def dataframe(self, *a, **kw):
        self.out.append("<dataframe>")

    def table(self, *a, **kw):
        self.out.append("<table>")

    def download_button(self, label, data, *a, key=None, **kw):
        assert data, label
        self.out.append(f"<download {key or label}>")

    # ввод
    def _value(self, label, key, default, on_change=None, args=()):
        if key is None:
            return self.choices.get(label, default)
        old = self.session_state.get(key, default)
        value = self.choices.get(key, old)
        self.session_state[key] = value
        if on_change is not None and value != old:  # как у Streamlit: колбэк при изменении значения
            on_change(*args)
        return value

    def radio(self, label, options, index=0, key=None, format_func=str, captions=None, on_change=None, args=(),
              **kw):
        options = list(options)
        [format_func(o) for o in options]
        assert captions is None or len(captions) == len(options)
        value = self._value(label, key, options[index], on_change, args)
        assert value in options, (label, value)
        return value

    def selectbox(self, label, options, index=0, key=None, format_func=str, **kw):
        return self.radio(label, options, index=index, key=key, format_func=format_func, **kw)

    def slider(self, label, min_value, max_value, value=None, step=None, key=None, on_change=None, args=(), **kw):
        value = self._value(label, key, min_value if value is None else value, on_change, args)
        assert min_value <= value <= max_value
        return value

    def multiselect(self, label, options, format_func=str, **kw):
        [format_func(o) for o in options]
        return self.choices.get(label, [])

    def checkbox(self, label, value=False, key=None, on_change=None, args=(), **kw):
        return self._value(label, key, value, on_change, args)

    def number_input(self, label, min_value, max_value, value=None, step=1, key=None, **kw):
        value = self._value(label, key, min_value if value is None else value)
        assert min_value <= value <= max_value
        return value

    def text_input(self, label, key=None, **kw):
        return self._value(label, key, "")

    def form_submit_button(self, label, disabled=False, on_click=None, args=(), **kw):
        clicked = not disabled and bool(self.choices.get(label, False))
        if clicked and on_click is not None:
            on_click(*args)
        return clicked

    button = form_submit_button

    def camera_input(self, label, key=None, **kw):
        return self.file_uploader(label, key=key and key.replace("camera_", "upload_"))

    def file_uploader(self, label, type=None, key=None, **kw):
        # Настоящий виджет после смены key (приложение меняет его после каждого фото) снова пуст.
        if self.photo is None or key != "upload_0":
            return None
        data = self.photo
        return types.SimpleNamespace(getvalue=lambda: data, name="test.jpg")


def _run_fake(monkeypatch, state: dict, choices: dict, photo: bytes | None = None) -> str:
    st = FakeStreamlit(state, choices, photo)
    components = types.ModuleType("streamlit.components")
    v1 = types.ModuleType("streamlit.components.v1")
    v1.html = lambda body, height=None, **kw: st.out.append("<speech>")
    components.v1 = v1
    st.components = components
    for name, module in (("streamlit", st), ("streamlit.components", components), ("streamlit.components.v1", v1)):
        monkeypatch.setitem(sys.modules, name, module)
    for _ in range(3):  # st.rerun() начинает скрипт заново, как в Streamlit
        st.out.clear()
        try:
            runpy.run_path(str(APP), run_name="__main__")
            return "\n".join(st.out)
        except _Rerun:
            continue
    raise AssertionError("приложение перезапускает себя без конца")


def test_app_flow_with_fake_streamlit(app_env, monkeypatch):
    state: dict = {"set_access": True}  # режим для слабовидящих (👓): три задачи, озвучка, советы
    # Нет фото: подсказка, без ошибок.
    out = _run_fake(monkeypatch, state, {"source": "Файл"})
    assert "Выберите фото" in out and "Как это работает" in out and "ккал / 100 г" in out  # пустой экран не пустой
    out = _run_fake(monkeypatch, state, {"source": "Видео"})  # подсказка — про видео, а не про фото
    assert "Выберите видео" in out and "ролик" in out and "Выберите фото" not in out
    out = _run_fake(monkeypatch, state, {"source": "Камера"})
    assert "Сделайте снимок" in out
    state["source"] = "Файл"

    # Выбрали файл: «Что на фото» — заголовок с количеством, строка по всем классам, кнопка озвучки.
    out = _run_fake(monkeypatch, state, {}, photo=_jpeg())
    assert state["photo_round"] == 1 and state["photo"][1] == "test.jpg"
    assert "На фото" in out and "<image>" in out and "<speech>" in out
    assert "Обработка" not in out and "<dataframe>" not in out  # справочное — в «Настройках» и в JSON
    assert "fs-cnts" in out and all(w in out for w in ("Яблоки", "Бананы", "Груши", "Апельсины", "Всего"))
    # КБЖУ: масса по умолчанию = количество × средний плод USDA, итог и обязательная подпись источника
    assert "Калории и БЖУ" in out and "ккал" in out and "Источник: USDA FoodData Central" in out
    assert "ДЕМО-ЗАГЛУШКА" in out

    # Фото остаётся после сброса загрузчика; «Найти фрукт» → про груши.
    out = _run_fake(monkeypatch, state, {"mode": "find", "find_class": "pear"})
    assert "груш" in out.lower()
    assert "fs-cnts" in out  # остальные виды видны и в «Найти фрукт»

    # «Сверить с заказом» с ожиданием двух груш → строки сверки и итог; сохраняем в историю.
    out = _run_fake(monkeypatch, state, {"mode": "check", "exp_pear": 2, "Сохранить в историю": True})
    assert "ожидаю 2" in out and "fs-summary" in out
    assert "Сцена сохранена в историю" in out
    scenes = HistoryDB(app_env.db_path, app_env.images_dir).list_scenes()
    assert len(scenes) == 1 and scenes[0]["original_name"] == "test.jpg"
    meta = scenes[0]["meta"]  # время и устройство не на экране, но в записи (и в JSON)
    assert meta["processing_ms"] >= 0 and meta["device"] and "tta" in meta and meta["expected"]["pear"] == 2
    n = meta["nutrition"]  # КБЖУ сохранены вместе со сценой
    assert n["source"].startswith("USDA") and n["total"]["kcal"] > 0 and set(n["grams"]) <= set(scenes[0]["counts"])

    # Сохраняем ещё раз (уже в «Что на фото»): в истории две записи, новая сверху.
    out = _run_fake(monkeypatch, state, {"mode": "scene", "Сохранить в историю": True})
    assert "Сцена сохранена в историю (№2)" in out

    # «История»: выбрана самая новая запись, выгрузка этой записи и всей истории в JSON и CSV.
    out = _run_fake(monkeypatch, state, {"page": "История"})
    assert "История · 2 записи" in out and state["hist_id"] == 2
    assert "fs-kbju" in out and "в " in out  # КБЖУ записи, посчитанные при сохранении
    assert "<download dl_fruitscan_2_json>" in out and "<download dl_fruitscan_2_boxes>" in out
    assert all(f"<download dl_fruitscan_history_{k}>" in out for k in ("json", "counts", "boxes"))

    # Удаление в два шага: «Удалить» → подтверждение → «Да, удалить».
    out = _run_fake(monkeypatch, state, {"🗑 Удалить": True})
    assert "Удалить запись №2?" in out and len(HistoryDB(app_env.db_path, app_env.images_dir).list_scenes()) == 2
    out = _run_fake(monkeypatch, state, {"Да, удалить": True})
    assert "История · 1 запись" in out and state["hist_id"] == 1

    # «Настройки»: справка о модели и времени последнего фото; порог меняется и возвращается к значению из config.yaml.
    default = app_env.conf_threshold
    out = _run_fake(monkeypatch, state, {"page": "Настройки", "w_set_conf": 0.3, "w_set_autoplay": False})
    assert "Модель:" in out and "Последнее фото:" in out
    assert state["set_conf"] == 0.3 and state["set_autoplay"] is False
    out = _run_fake(monkeypatch, state, {"page": "Проверка"})
    assert "Порог уверенности изменён" in out and "0.30" in out
    assert state["set_conf"] == 0.3 and state["set_autoplay"] is False  # пережили переход между разделами
    _run_fake(monkeypatch, state, {"page": "Настройки", f"Вернуть {default:.2f}": True})
    assert state["set_conf"] == default
    out = _run_fake(monkeypatch, state, {"page": "Проверка"})
    assert "Порог уверенности изменён" not in out

    # «Много фруктов»: детекция по частям (fruitscan.tiling) включается в «Настройках» и работает на «Проверке».
    _run_fake(monkeypatch, state, {"page": "Настройки", "w_set_tiled": True})
    assert state["set_tiled"] is True
    out = _run_fake(monkeypatch, state, {"page": "Проверка"})
    assert "fs-cnts" in out and "<image>" in out

    # После перезапуска (новая сессия) «последнего фото» нет — время берётся из сохранённых записей нашей модели.
    db = HistoryDB(app_env.db_path, app_env.images_dir)
    db.save_scene(_jpeg(), [], meta={"detector_mode": "trained", "processing_ms": 120.0})
    db.save_scene(_jpeg(), [], meta={"detector_mode": "trained", "processing_ms": 240.0})
    out = _run_fake(monkeypatch, {}, {"page": "Настройки"})
    assert "Последнее фото" not in out and "По истории (2 фото): в среднем 180 мс, от 120 до 240 мс" in out


def test_file_is_default_source_and_choice_survives_other_pages(app_env, monkeypatch):
    state: dict = {}
    out = _run_fake(monkeypatch, state, {})
    assert state["source"] == "Файл" and "Выберите фото" in out  # не камера
    _run_fake(monkeypatch, state, {"source": "Видео"})
    _run_fake(monkeypatch, state, {"page": "Настройки"})
    out = _run_fake(monkeypatch, state, {"page": "Проверка"})
    assert state["source"] == "Видео" and "Выберите видео" in out


def test_camera_shot_is_kept_and_camera_resets(app_env, monkeypatch):
    state: dict = {"set_access": True}
    out = _run_fake(monkeypatch, state, {"source": "Камера"}, photo=_jpeg())
    assert state["photo_round"] == 1 and state["photo"][1].startswith("camera_")
    assert "На фото" in out
    # Следующая перерисовка: камера уже с новым key (пустая, «живая»), а снимок и результат остались.
    out = _run_fake(monkeypatch, state, {}, photo=_jpeg())
    assert state["photo_round"] == 1 and "На фото" in out


def test_glasses_toggle_switches_to_plain_calorie_counter(app_env, monkeypatch):
    state: dict = {}
    out = _run_fake(monkeypatch, state, {}, photo=_jpeg())  # по умолчанию 👓 выключен
    assert state["set_access"] is False and "fs-plain" in out and "Что нужно сделать?" not in out
    _run_fake(monkeypatch, state, {"Режим для слабовидящих": True})  # в Streamlit колбэк кнопки срабатывает до перерисовки
    out = _run_fake(monkeypatch, state, {})
    assert state["set_access"] is True and "fs-plain" not in out and "Что нужно сделать?" in out and "<speech>" in out

    # «👓» выключен: светлая тема, только счётчик калорий — без задач, озвучки и советов; фото осталось.
    out = _run_fake(monkeypatch, state, {"Режим для слабовидящих": True})
    assert state["set_access"] is False
    out = _run_fake(monkeypatch, state, {})
    assert "fs-plain" in out and "<image>" in out and "fs-cnts" in out
    assert "Калории и БЖУ" in out and "ккал" in out and "Источник: USDA FoodData Central" in out
    assert "<speech>" not in out and "Что нужно сделать?" not in out and "class='fs-tip'" not in out
    out = _run_fake(monkeypatch, state, {"Сохранить в историю": True})
    assert "Сцена сохранена в историю (№1)" in out
    meta = HistoryDB(app_env.db_path, app_env.images_dir).list_scenes()[0]["meta"]
    assert meta["helper_mode"] is False and meta["nutrition"]["total"]["kcal"] > 0

    # «История» и «Настройки» остаются, но без голоса.
    out = _run_fake(monkeypatch, state, {"page": "История"})
    assert "История · 1 запись" in out and "<speech>" not in out and "fs-plain" in out
    out = _run_fake(monkeypatch, state, {"page": "Настройки"})
    assert "Голос" not in out and "Модель:" in out

    # Снова «👓» — режим для слабовидящих со всеми задачами и озвучкой.
    _run_fake(monkeypatch, state, {"page": "Проверка", "Режим для слабовидящих": True})
    out = _run_fake(monkeypatch, state, {})
    assert state["set_access"] is True and "fs-plain" not in out and "Что нужно сделать?" in out and "<speech>" in out


def test_app_flow_with_streamlit_apptest(app_env):
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(APP), default_timeout=60)
    at.session_state["set_access"] = True  # режим для слабовидящих (по умолчанию выключен)
    at.run()
    assert not at.exception

    at.session_state["photo"] = (_jpeg(), "test.jpg")  # как после выбора файла или снимка
    at.radio(key="source").set_value("Файл").run()
    assert not at.exception
    assert any("На фото" in m.value for m in at.markdown)

    at.radio(key="mode").set_value("find").run()
    assert not at.exception
    at.radio(key="mode").set_value("check").run()
    assert not at.exception
    # «👓» выключен: обычный счётчик калорий — задач нет, фото и КБЖУ на месте; и обратно.
    at.button(key="access").click().run()
    assert not at.exception and at.session_state["set_access"] is False
    assert not any(r.key == "mode" for r in at.radio)
    assert any("Калории и БЖУ" in m.value for m in at.markdown)
    at.button(key="access").click().run()
    assert not at.exception and at.session_state["set_access"] is True and any(r.key == "mode" for r in at.radio)

    # История с двумя записями: выбрана новая, «Старее ▶» переходит к старой, удаление в два шага.
    db = HistoryDB(app_env.db_path, app_env.images_dir)
    first = db.save_scene(_jpeg(), [], original_name="a.jpg", model_name="stub")
    second = db.save_scene(_jpeg(), [], original_name="b.jpg", model_name="stub")
    at.radio(key="page").set_value("История").run()
    assert not at.exception
    assert at.selectbox(key="hist_id").value == second
    at.button(key="hist_older").click().run()
    assert at.selectbox(key="hist_id").value == first
    at.button(key="hist_del").click().run()
    at.button(key="hist_del_yes").click().run()
    assert not at.exception
    assert [s["id"] for s in db.list_scenes()] == [second]
    assert at.selectbox(key="hist_id").value == second

    # «Настройки»: порог меняется ползунком, переживает переход на «Проверку» и виден там напоминанием.
    at.radio(key="page").set_value("Настройки").run()
    assert not at.exception
    at.slider(key="w_set_conf").set_value(0.3).run()
    assert at.session_state["set_conf"] == 0.3
    at.radio(key="page").set_value("Проверка").run()
    assert not at.exception
    assert any("Порог уверенности изменён" in c.value for c in at.caption)
