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
- **Stack (proposed):** Python, YOLO11 via Ultralytics, Streamlit UI, SQLite DB, CSV/JSON export.
- **Extras:** voice assistant for visually impaired users (headline extra); optional calorie (КБЖУ) card — must cite the source (e.g. USDA FoodData Central), values per 100 g, portion mass entered by the user.

## Plan (4 steps, proposed by Nikita's Claude; Nikita is reviewing)

Photos and code run **in parallel**: the app does not need trained weights to be built.

1. **Photos and labels (Fri night, both humans).** Split the 200 photos between the two of you:
   ≥160 with fruit, ≥40 without, ≥60 instances of each class. Vary place, light, angle, overlaps
   and number of fruits. Use a shot list. A pre-labelling script runs stock COCO YOLO (it already
   knows apple, banana, orange) to draw draft boxes; humans fix them and add pears. Split
   150 train / 50 val **by scene**. (Board #2, #3)
2. **Model (Fri night → Sat morning).** Fine-tune YOLO11 with Ultralytics locally on the
   3060 Ti / 3070 using only the train split. Save weights, config and log. One evaluation script
   computes every required metric on our val and picks the confidence threshold; the same script
   later runs, frozen, on the organizers' set on Sun ~08:00. (Board #4, #5, #14)
3. **App (starts now, independent of step 1).** Streamlit + SQLite: upload JPEG/PNG, boxes with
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

**Interface between the two halves:** the app loads weights from a path in config
(e.g. `models/best.pt`) and calls one function, e.g.
`detect(image) -> list[{"class": str, "confidence": float, "bbox": [x1, y1, x2, y2]}]`.
Until real weights exist, the app can use a stock `yolo11n.pt` as a stand-in.
Any change to this interface must be agreed in the log first.

## Git workflow

- `main` stays runnable. Work on branches: `nikita/<topic>` and `friend/<topic>`.
- Open a PR into `main`; the other person (or their Claude) gives it a quick look when possible. Under deadline pressure, self-merge is OK if tests pass, but say so in the log.
- Small edits to `COORDINATION.md` go straight to `main`. Always `git pull --rebase` before pushing it to avoid clobbering the other side's entry.
- Don't commit datasets, large weights, `.env` or secrets. Large files go to external storage with a link in the README.
- Don't edit files the other person owns without asking in the log first.

## Working with the humans

- Nikita prefers every reply to start by correcting the English mistakes in their message.
- Keep log entries short and concrete: what, where (branch/PR/file), what you need from the other side.
