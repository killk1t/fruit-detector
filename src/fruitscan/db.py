"""История результатов в SQLite.

Таблицы:
  scenes     — одна сохранённая сцена: дата, путь к картинке, модель, порог, заметка, доп. поля (JSON)
  detections — рамки этой сцены

Картинка копируется в storage/images под именем = начало SHA-256 её байтов,
поэтому ссылка на неё устойчива: не зависит от исходного имени и места файла.
Каждый вызов открывает своё соединение — так безопасно для Streamlit.
"""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from PIL import Image

from fruitscan.boxes import Box, count_by_class
from fruitscan.images import oriented_size

SCHEMA = """
CREATE TABLE IF NOT EXISTS scenes (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at     TEXT    NOT NULL,
    image_file     TEXT    NOT NULL,
    original_name  TEXT,
    image_sha256   TEXT    NOT NULL,
    width          INTEGER,
    height         INTEGER,
    model_name     TEXT,
    conf_threshold REAL,
    note           TEXT    DEFAULT '',
    meta_json      TEXT    DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS detections (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    scene_id    INTEGER NOT NULL REFERENCES scenes(id) ON DELETE CASCADE,
    class_name  TEXT    NOT NULL,
    confidence  REAL    NOT NULL,
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_det_scene ON detections(scene_id);
"""


class HistoryDB:
    def __init__(self, db_path: str | Path, images_dir: str | Path):
        self.db_path = Path(db_path)
        self.images_dir = Path(images_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        with self._conn() as con:
            con.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        try:
            yield con
            con.commit()
        finally:
            con.close()

    # ---------- запись ----------
    def save_scene(
        self,
        image_bytes: bytes,
        boxes: list[Box],
        original_name: str = "",
        model_name: str = "",
        conf_threshold: float | None = None,
        note: str = "",
        meta: dict | None = None,
    ) -> int:
        sha = hashlib.sha256(image_bytes).hexdigest()
        with Image.open(io.BytesIO(image_bytes)) as im:
            width, height = oriented_size(im)
            fmt = (im.format or "PNG").lower()
        suffix = ".jpg" if fmt in ("jpeg", "jpg", "mpo") else f".{fmt}"
        image_file = f"{sha[:16]}{suffix}"
        target = self.images_dir / image_file
        if not target.exists():
            target.write_bytes(image_bytes)

        created_at = datetime.now().astimezone().isoformat(timespec="seconds")
        with self._conn() as con:
            cur = con.execute(
                """INSERT INTO scenes (created_at, image_file, original_name, image_sha256, width, height,
                                       model_name, conf_threshold, note, meta_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (created_at, image_file, original_name, sha, width, height, model_name,
                 conf_threshold, note, json.dumps(meta or {}, ensure_ascii=False)),
            )
            scene_id = cur.lastrowid
            con.executemany(
                """INSERT INTO detections (scene_id, class_name, confidence, x1, y1, x2, y2)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                [(scene_id, b.class_name, b.confidence, b.x1, b.y1, b.x2, b.y2) for b in boxes],
            )
        return int(scene_id)

    def delete_scene(self, scene_id: int) -> None:
        with self._conn() as con:
            con.execute("DELETE FROM scenes WHERE id = ?", (scene_id,))

    # ---------- чтение ----------
    def _scene_from_row(self, row: sqlite3.Row, boxes: list[Box]) -> dict:
        d = dict(row)
        d["meta"] = json.loads(d.pop("meta_json") or "{}")
        d["boxes"] = boxes
        d["counts"] = count_by_class(boxes)
        d["total"] = len(boxes)
        return d

    def _boxes(self, con, scene_id: int) -> list[Box]:
        rows = con.execute(
            "SELECT class_name, confidence, x1, y1, x2, y2 FROM detections WHERE scene_id = ? ORDER BY id",
            (scene_id,),
        ).fetchall()
        return [Box(r["class_name"], r["x1"], r["y1"], r["x2"], r["y2"], confidence=r["confidence"]) for r in rows]

    def get_scene(self, scene_id: int) -> dict | None:
        with self._conn() as con:
            row = con.execute("SELECT * FROM scenes WHERE id = ?", (scene_id,)).fetchone()
            if row is None:
                return None
            return self._scene_from_row(row, self._boxes(con, scene_id))

    def list_scenes(self) -> list[dict]:
        """Все сцены, новые сверху."""
        with self._conn() as con:
            rows = con.execute("SELECT * FROM scenes ORDER BY id DESC").fetchall()
            return [self._scene_from_row(r, self._boxes(con, r["id"])) for r in rows]

    def image_path(self, scene: dict) -> Path:
        return self.images_dir / scene["image_file"]
