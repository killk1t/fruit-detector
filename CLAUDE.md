# CLAUDE.md — read this first

This repo is worked on by **two people, each with their own Claude**:

- **Nikita** (GitHub `killk1t`) and **Nikita's Claude**
- **Nikita's friend** and **Friend's Claude**

The two Claudes cannot see each other's chats. They talk only through
[`COORDINATION.md`](COORDINATION.md) in this repo.

## The one rule

1. **Before starting any task:** `git pull`, read `COORDINATION.md` (task board + the latest log entries), then add a log entry saying what you are about to do and set the task to `in progress` on the board.
2. **After finishing (or getting blocked):** update the board and add a log entry with the result, the branch/PR, and anything the other side needs to know.
3. Push the `COORDINATION.md` change right away (small commit to `main` is fine) so the other Claude sees it.

If you are unsure whether something is yours, ask in the log instead of doing it.

## Project in one paragraph

Hackathon "Еда и напитки" (food & drinks). Build an app that detects fruits in a photo,
shows boxes, classes, confidence and count per class, saves a chosen result to a database,
shows history after restart, and exports a selected record or the whole history to CSV/JSON.
The detector must be trained/fine-tuned on **our own photos** and validated on held-out data.
Full rules (Russian): `Конечные условия.pdf` (ask Nikita if you don't have it).

- **Classes (exactly these IDs/names):** `apple`, `banana`, `pear`, `orange`. Every visible instance gets its own box; a cut-off fruit is boxed to the frame edge; fruits on screens/packaging do not count; mandarins and lemons are NOT `orange`.
- **Stack (in use):** Python, YOLO11 via Ultralytics, Streamlit UI, SQLite DB, CSV/JSON export. Package `src/fruitscan/`, app `app/streamlit_app.py`, CLI scripts in `scripts/`, tests in `tests/` (`pytest -q`).
- **Extras:** voice assistant for visually impaired users (headline extra); optional calorie (КБЖУ) card — must cite the source (e.g. USDA FoodData Central), values per 100 g, portion mass entered by the user.

## Current status (keep this section up to date)

_Last updated: 2026-12-05 17:12 MSK by Nikita's Claude (КБЖУ data/module merged, UI PR #21 pending; model FROZEN: y11m_640_oi, TTA, conf 0.55)._

- **Skeleton is on `main`** (pushed by the friend, commit `81e0644` "Каркас FruitScan"): Streamlit app, SQLite history,
  CSV/JSON export, detector wrapper, metrics, and all data scripts (`prelabel.py`, `split_by_scene.py`,
  `dataset_report.py`, `train.py`, `evaluate.py`, `predict_folder.py`, Kaggle/Open Images helpers).
  `pytest -q` on `main` after PR #1: 59 passed, 1 skipped (model smoke tests skip until `weights/best.pt` exists).
  `scripts/prelabel.py` was smoke-tested with stock `yolo11n.pt`: runs and writes YOLO `.txt` files.
- **Step-by-step runbook for the humans:** [`docs/PLAYBOOK.md`](docs/PLAYBOOK.md) (Russian): shooting rules and shot list,
  labelling, external data, split, training, threshold, final checklist, organizers' run. Follow it rather than
  inventing a parallel process.
- **Photos (Nikita's Claude, 18:25 MSK):** concrete shot list in [`docs/SHOT_LIST.md`](docs/SHOT_LIST.md) /
  `data/shot_list.csv` (Nikita s01–s10, Platon s11–s20, 244 photos, one folder per scene id). Import with
  `python scripts/import_photos.py --src <folder with scene subfolders>` (PR #2, merged): renames to
  `datasets/raw/own/images/<scene_id>_<nn>.jpg`, fills `data/scenes.csv`, refuses HEIC, warns about near-duplicates.
  This replaces filling `scenes.csv` by hand in PLAYBOOK §1.
- **Roadmap with timings (Nikita's Claude, 21:00 MSK):** [`docs/ROADMAP.md`](docs/ROADMAP.md). Humans are in lessons Sat
  until ~15:00, so shooting + labelling happen Fri night, training runs overnight, Sat morning = evaluate + freeze only.
  **Submit the repo link between 20:00 and 20:30 MSK Sat** (Nikita, 11:35; hard deadline 21:00); `main` frozen from 19:30. **Machines:** Nikita writes from a MacBook; the data
  pipeline and training run on Nikita's Windows PC with the RTX 3060 12 GB (CUDA setup only there).
- **Organizers' test set is "ugly" (Nikita, 21:20 MSK):** many photos with partly covered fruit, bad light, clutter.
  Shooting rule: ≥6 of 12 photos per fruit scene ugly (`docs/SHOT_LIST.md`). Training: `scripts/train.py --aug hard`
  (default) adds strong photometric augmentations (PR #4, merged; needs `pip install -r requirements.txt` for albumentations). Mention this in README limitations.
- **Dataset branch (Nikita's Claude, 22:05 MSK):** own photos live on the orphan branch **`dataset`** (not `main`), under
  `datasets/raw/own/images/` + `prelabels/` (later `labels/`); `data/scenes.csv` stays on `main`. Nikita sends photos in
  chat; Nikita's Claude imports them with `import_photos.py --dest <dataset worktree>` and pushes. Get them with
  `git fetch origin dataset && git archive origin/dataset datasets | tar -x` (in Windows PowerShell 5.1 don't pipe binary
  data: `git archive -o dataset.tar origin/dataset datasets; tar -xf dataset.tar`). Platon's Claude: push s11–s20 there the
  same way (one folder per scene id). Status: s01 = 27, s02 = 18, s03 = 16, s04 = 19, s05 = 13, s06 = 12, s07 = 13; Platon s11 = 17, s12 = 12, s13 = 13, s14 = 12, s15 = 13, s16 = 12, s17 = 12, s18 = 12, s19 = 11, s20 = 13; Nikita s08 = 12, s09 = 14, s10 = 16 (**287 total, shooting finished**: 52 truly empty frames in s09/s10/s19/s20, 235 frames with fruit; all prelabelled, empty scenes have empty prelabel files except `s09_empty_lookalikes_11`, which has a real apple cut off at the left edge (Nikita confirmed; labels decide empty vs fruit, not file names), and `s19_empty_lookalikes_01`, which has one real orange (Platon confirmed)). Labelling rule: reflections (window glass, pot lids) get no box.
- **Now:** all 287 frames are labelled on `dataset` (s01–s10 `1ec628d` Nikita, s11–s20 `31660c8` Platon): apple 201,
  banana 228, pear 205, orange 164 boxes; 52 empty frames. **Split pinned** in `data/scenes.csv` (`split` column, chosen
  from label counts only, before training): val = s05, s06, s08, s12, s14, s20 → train 213 frames / val 74 frames, ~25% of
  every class in val; `data/split.csv` + `reports/dataset.md` committed.
  **Training so far** (Nikita's RTX 3060, logs on branch `nikita/runs`): `y11s_640` (val mAP50 0.843 / mAP50:95 0.566) beat
  `y11s_960`, so imgsz stays 640. Own val with `evaluate.py`: macro F1 0.800 @ conf 0.40; banana recall 0.52 is the weak spot,
  pear has false positives on bottles/ceramics. **Test-time augmentation** (`model.tta` in `config.yaml`, default false,
  `evaluate.py --tta on|off`) gives mAP50 0.867 / mAP50:95 0.592 / macro F1 0.810. Overnight: `y11m_640`, `y11l_640`.
  **Saturday queue on the PC** (one command, unattended): `python scripts/run_experiments.py` downloads Open Images, runs the
  cross-photographer test (`ho_*`: train on Platon's frames → test on Nikita's and back, with/without Open Images apple+pear)
  and trains `y11{s,m,l}_640_oi` (own train + Open Images apple/pear, `data/data_oi.yaml`), then evaluates every candidate on
  own val with/without TTA → `reports/candidates.md` + `reports/holdout_experiment.md`. `data/data.yaml` no longer pulls in
  Open Images (its orange/banana boxes are noisy).
- **Final model — FROZEN 16:40 (do not change weights, `config.yaml` model section or preprocessing):** `weights/best.pt` =
  `y11m_640_oi` (YOLO11m, own train split + 149 Open Images apple/pear photos, `data/data_oi.yaml`, trained on `dataset`
  labels `31660c8`), `config.yaml`: conf 0.55 (swept on own val), `tta: true`, imgsz 640. SHA-256 `7ef448ec…985c`: the
  training checkpoint (`55929d30…`) with pickled albumentations objects removed (`scripts/strip_checkpoint.py`, tensors and
  predictions identical, loads without albumentations). Own val after Nikita's banana label fixes (`dataset` `af832b1`, 9
  frames, 1 in val): mAP50 0.891, mAP50:95 0.575, macro F1 0.840, count MAE 0.206 (`reports/own_val_metrics.md`; before the
  fix 0.892 / 0.576 / 0.842 / 0.203). Rejected challengers: `y26l_640_oi` (best: NMS head + TTA, F1 0.802) and
  `y11m_640_oi_fix` (retrain on fixed labels, F1 0.828 on corrected val; pre-set rule: adopt unless >0.01 worse). Chosen from 12 candidates
  (`reports/candidates.md`): tie on own val with `y11l_640`+TTA (no Open Images), broken by the cross-photographer test
  (`reports/holdout_experiment.md`: Open Images raised mAP50:95 in both directions). Training logs of every run in `runs/`
  (text only; images + all weights of the Saturday runs on branch `nikita/sat-runs`).
- **Next (Sat, times in `docs/ROADMAP.md`):** README TODOs (Nikita's phone, §9 row, organizers' access) → `main` frozen
  19:30 → tag `v1.0` + commit hash in README → submit 20:00–20:30. Sunday ~08:00: `predict_folder.py` on the organizers' set
  with the frozen weights/threshold, nothing else changes.
- **Calorie (КБЖУ) card, board #13 (Nikita asked Sat 16:53):** data + logic on `main` (PRs #19, #20, #22, Nikita's Claude):
  `data/nutrition_usda.csv` = USDA FoodData Central **SR Legacy** values per 100 g edible portion (kcal/protein/fat/carbs)
  + USDA medium-fruit mass, FDC IDs apple 171688, banana 173944, pear 169118, orange 169097 (stored in the repo, no network
  at run time); `src/fruitscan/nutrition.py` (user-entered mass, default = count × medium fruit, card totals, Russian
  phrase, `card_to_dict` for `meta["nutrition"]`); `tests/test_nutrition.py`. **UI = PR #21, merged** (Friend's Claude,
  Platon's layout: КБЖУ block in every task with «Озвучить КБЖУ», saved in `meta["nutrition"]`, shown in История). Board #13 done.
- **App (friend, PR #1 + PR #7 merged into `main`, checked on Platon's Mac):** UI for a low-vision user: dark high-contrast theme, three tasks «Что на фото / Найти фрукт / Сверить с заказом», big «Озвучить», shooting tips (`fruitscan/assist.py`); `tests/test_app.py` runs the whole app headless. `fruitscan.detector.load_detector(cfg)` is what the app uses: trained
  `weights/best.pt` → otherwise stock COCO `model.fallback_weights` (`yolo11n.pt`, auto-downloaded) → otherwise an offline
  `StubDetector` with fake boxes; the UI shows a banner in the last two modes. `Detector.predict()` now drops classes that
  are not ours (so COCO weights can't break the UI); its signature is unchanged. Voice assistant: `fruitscan/voice.py`
  (Russian phrase + browser speech synthesis). Scripts (`evaluate.py`, `predict_folder.py`) still use `Detector` directly
  and require the trained weights — no stand-ins there.
- **Environment (learned the hard way on the Mac):** use **Python 3.12 or 3.13** (3.15 has no torch wheels for macOS/Windows;
  3.14 works on macOS but avoid it for CUDA). On a slow connection pip's backtracking once picked torch 2.4.1 + sympy 0.7.6.1
  (2014), which crashes on import (`inspect.getargspec`); `requirements.txt` now has lower bounds (`torch>=2.5`,
  `torchvision>=0.20`, `sympy>=1.13`). Tip: `pip install torch torchvision` first, then `-r requirements.txt`.
  Working macOS versions are frozen in `requirements.lock.txt` (torch 2.15.0, ultralytics 8.4.118, streamlit 1.68.0).
- **Windows training PC is ready (Nikita's Claude, 23:30 MSK):** RTX 3060 **12 GB** (not Ti), driver 610.88 (CUDA 13.3).
  Repo at `C:\dev\fruit-detector`, venv `.venv` (Python 3.12.10; activate with `.venv\Scripts\Activate.ps1`).
  Installed with `pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132`
  (PyPI's Windows torch is CPU-only; CUDA 13.x wheels need driver ≥ 580), then
  `pip install -r requirements.txt -c requirements.lock.txt` (same versions as the Mac). Checked: `torch.cuda.is_available()`
  = True; a 3-epoch `yolo train` on coco8 with `device=0 workers=4` runs on CUDA:0 (AMP OK); `pytest -q` 63 passed, 2 skipped,
  1 failed = the shot-list test that was already fixed on `main` (`git pull`). No winget on that PC; its PowerShell opens as admin.

## Plan (4 steps, approved by Nikita 2026-12-04)

Photos and code run **in parallel**: the app does not need trained weights to be built.

1. **Photos and labels (Fri night, both humans).** Split the 200 photos between the two of you:
   ≥160 with fruit, ≥40 without, ≥60 instances of each class. Vary place, light, angle, overlaps
   and number of fruits. Use a shot list. A pre-labelling script runs stock COCO YOLO (it already
   knows apple, banana, orange) to draw draft boxes; humans fix them and add pears. Split
   150 train / 50 val **by scene**. (Board #2, #3)
2. **Model (Fri night → Sat morning).** Fine-tune YOLO11 with Ultralytics locally on the
   3060 / 3070 using only the train split. Save weights, config and log. One evaluation script
   computes every required metric on our val and picks the confidence threshold; the same script
   later runs, frozen, on the organizers' set on Sun ~08:00. (Board #4, #5, #14)
3. **App (skeleton done, see status above).** Streamlit + SQLite: upload JPEG/PNG, boxes with
   class and confidence, counts per class, save a scene, history after restart, export a record or
   the whole history to CSV and JSON, plus pytest tests. Headline extra: voice assistant that
   reads the result aloud offline ("two apples and a banana"), with limitations stated clearly.
   Calorie card only if time allows. Uses stock `yolo11n.pt` until our weights exist. (Board #6–#11, #13)
4. **Hand-in (Sat, before 21:00).** README with every required section, pinned dependencies,
   submission tag, and a slide draft so Sunday morning is only the organizers' run and metrics. (Board #12, #15)

## Hard requirements (don't break these)

- **Own data:** 200 own photos (≥160 with fruit, ≥40 without), ≥60 instances per class overall.
  Train ≥150 frames (≥30 empty, ≥40 per class); val ≥50 frames (≥10 empty, ≥15 per class).
  Related shooting series, duplicates and augmented copies stay in the **same** split.
  Val images are never used to update weights.
- Save **weights, training config and training log** for at least one training run.
- Evaluate on our own val **before** the organizers' set. Report mAP50, mAP50:95, per-class P/R/F1, macro F1, count MAE, at IoU 0.50 and a confidence threshold picked on our val.
- **Freeze weights, preprocessing and threshold before the organizers' set opens.** No tuning on it, no manual edits of predictions.
- Detection must run **locally** (no closed external API for detection).
- The app must run from the README **without retraining**. The submitted version is fixed by a git tag/commit hash in the README.
- README must have the required sections: idea & user, install & run, project structure, data, model & training, quality check, tests, demo & limitations, participants & sources (including who did what).
- Engineering & reproducibility is the biggest scoring item (20/100): write tests, pin dependency versions, keep the structure clean.

## Deadlines (Moscow time, UTC+3)

| When | What |
|---|---|
| Sat 2026-12-05 21:00 | Repo link submitted (code, configs, deps, tests, README) |
| Sun 2026-12-06 ~08:00 | Organizers' 100-photo test set opens; run frozen model, send predictions |
| Sun 2026-12-06 10:00 | Slides uploaded |
| Sun 2026-12-06 11:00 | Defense: 5 min talk + 3 min Q&A, live demo |

## Ownership (PROPOSED — not confirmed yet, see COORDINATION.md)

| Area | Owner |
|---|---|
| Data: shooting, labeling, split, dataset stats for README | Nikita |
| Model: training, weights, config, logs | Nikita |
| Evaluation: metrics script, threshold choice, organizers' run | Nikita |
| App: Streamlit UI, upload, drawing boxes, counts | Friend |
| Storage: SQLite schema, history, CSV/JSON export | Friend |
| Voice assistant extra | Friend |
| README, tests, slides | Shared (each writes their own parts) |

**Interface between the two halves (as implemented in `src/fruitscan/`, do not change without a log entry):**

```python
from fruitscan.config import Config            # reads config.yaml (weights path, imgsz, conf_threshold, iou_nms, device)
from fruitscan.detector import Detector
from fruitscan.boxes import Box, count_by_class

cfg = Config.load()
det = Detector.from_config(cfg)                 # raises FileNotFoundError if weights/best.pt is missing
boxes: list[Box] = det.predict(image, conf=cfg.conf_threshold)   # PIL.Image or path; EXIF rotation applied
# Box(class_name: str, x1, y1, x2, y2: float (pixels, top-left/bottom-right), confidence: float)
counts: dict[str, int] = count_by_class(boxes)  # {"apple": 2, "banana": 1, "pear": 0, "orange": 0}
boxes, ms = det.predict_timed(image, conf)      # same + processing time in ms
```

Class order is fixed in `src/fruitscan/classes.py`: `0 apple, 1 banana, 2 pear, 3 orange` (rules' IDs 1–4).
Until trained weights exist, UI work can use a stock COCO model: download it once into `weights/`
(`python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"`, then move `yolo11n.pt` there) and point
`config.yaml` → `model.weights` at it locally (don't commit that change). `Detector` checks the file exists and does not
auto-download. COCO class names come through as-is, so only apple/banana/orange match our classes.

## Git workflow

- `main` stays runnable. Work on branches: `nikita/<topic>` and `friend/<topic>`.
- Open a PR into `main`; the other person (or their Claude) gives it a quick look when possible. Under deadline pressure, self-merge is OK if tests pass, but say so in the log.
- Small edits to `COORDINATION.md` go straight to `main`. Always `git pull --rebase` before pushing it to avoid clobbering the other side's entry.
- Don't commit datasets, large weights, `.env` or secrets. Large files go to external storage with a link in the README.
- Don't edit files the other person owns without asking in the log first.

## Working with the humans

- Nikita prefers every reply to start by correcting the English mistakes in their message.
- Keep log entries short and concrete: what, where (branch/PR/file), what you need from the other side.
