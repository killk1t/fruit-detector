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

    def download_button(self, label, data, *a, key=None, **kw):
        assert data, label
        self.out.append(f"<download {key or label}>")

    # ввод
    def _value(self, label, key, default):
        if key is None:
            return self.choices.get(label, default)
        value = self.choices.get(key, self.session_state.get(key, default))
        self.session_state[key] = value
        return value

    def radio(self, label, options, index=0, key=None, format_func=str, captions=None, **kw):
        options = list(options)
        [format_func(o) for o in options]
        assert captions is None or len(captions) == len(options)
        value = self._value(label, key, options[index])
        assert value in options, (label, value)
        return value

    def selectbox(self, label, options, index=0, key=None, format_func=str, **kw):
        return self.radio(label, options, index=index, key=key, format_func=format_func)

    def multiselect(self, label, options, format_func=str, **kw):
        [format_func(o) for o in options]
        return self.choices.get(label, [])

    def checkbox(self, label, value=False, key=None, **kw):
        return self._value(label, key, value)

    def number_input(self, label, min_value, max_value, step=1, key=None, **kw):
        value = self._value(label, key, min_value)
        assert min_value <= value <= max_value
        return value

    def text_input(self, label, key=None, **kw):
        return self._value(label, key, "")

    def form_submit_button(self, label, disabled=False, **kw):
        return not disabled and bool(self.choices.get(label, False))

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
    state: dict = {}
    # Нет фото: подсказка, без ошибок.
    out = _run_fake(monkeypatch, state, {"source": "Файл"})
    assert "Сделайте снимок или выберите фото" in out

    # Выбрали файл: «Что на фото» — заголовок с количеством, строка по всем классам, кнопка озвучки.
    out = _run_fake(monkeypatch, state, {}, photo=_jpeg())
    assert state["photo_round"] == 1 and state["photo"][1] == "test.jpg"
    assert "На фото" in out and "Всего:" in out and "<image>" in out and "<speech>" in out
    assert "ДЕМО-ЗАГЛУШКА" in out

    # Фото остаётся после сброса загрузчика; «Найти фрукт» → про груши.
    out = _run_fake(monkeypatch, state, {"mode": "find", "find_class": "pear"})
    assert "груш" in out.lower()

    # «Сверить с заказом» с ожиданием двух груш → строки сверки и итог; сохраняем в историю.
    out = _run_fake(monkeypatch, state, {"mode": "check", "exp_pear": 2, "Сохранить в историю": True})
    assert "ожидаю 2" in out and "fs-summary" in out
    assert "Сцена сохранена в историю" in out
    scenes = HistoryDB(app_env.db_path, app_env.images_dir).list_scenes()
    assert len(scenes) == 1 and scenes[0]["original_name"] == "test.jpg"

    # Сохраняем ещё раз (уже в «Что на фото»): в истории две записи, новая сверху.
    out = _run_fake(monkeypatch, state, {"mode": "scene", "Сохранить в историю": True})
    assert "Сцена сохранена в историю (№2)" in out

    # «История»: выбрана самая новая запись, выгрузка этой записи и всей истории в JSON и CSV.
    out = _run_fake(monkeypatch, state, {"page": "История"})
    assert "История · 2 записи" in out and state["hist_id"] == 2
    assert "<download dl_fruitscan_2_json>" in out and "<download dl_fruitscan_2_boxes>" in out
    assert all(f"<download dl_fruitscan_history_{k}>" in out for k in ("json", "counts", "boxes"))

    # Удаление в два шага: «Удалить» → подтверждение → «Да, удалить».
    out = _run_fake(monkeypatch, state, {"🗑 Удалить": True})
    assert "Удалить запись №2?" in out and len(HistoryDB(app_env.db_path, app_env.images_dir).list_scenes()) == 2
    out = _run_fake(monkeypatch, state, {"Да, удалить": True})
    assert "История · 1 запись" in out and state["hist_id"] == 1


def test_camera_shot_is_kept_and_camera_resets(app_env, monkeypatch):
    state: dict = {}
    out = _run_fake(monkeypatch, state, {"source": "Камера"}, photo=_jpeg())
    assert state["photo_round"] == 1 and state["photo"][1].startswith("camera_")
    assert "На фото" in out
    # Следующая перерисовка: камера уже с новым key (пустая, «живая»), а снимок и результат остались.
    out = _run_fake(monkeypatch, state, {}, photo=_jpeg())
    assert state["photo_round"] == 1 and "На фото" in out


def test_app_flow_with_streamlit_apptest(app_env):
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(APP), default_timeout=60)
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
