# Roadmap to the deadline

All times are **Moscow (MSK)**. Deadlines from the rules:
repo link **Sat 5 Dec 21:00 MSK**, organizers' set **Sun ~08:00**, slides **Sun 10:00**, defence **Sun 11:00**.

**Machines:** Nikita's **Windows PC with the RTX 3060 (12 GB)** does all the data work and the training (import, prelabel,
split, train, evaluate), so the dataset never has to be copied between computers. Nikita's MacBook only needs the repo
(for chatting, labelling in the browser, and running the app on Saturday); no CUDA setup there.

**Key constraint:** Nikita and Platon are in lessons on Saturday until ~15:00 and can only do small things before that
(send a prompt, run one command, look at a result). So **all shooting and labelling must happen on Friday night**, and
training runs overnight. Saturday afternoon is for checking, README and slides only.

`[N]` = Nikita, `[P]` = Platon, `[C]` = the Claudes (no human time needed).

## Friday 4 Dec: night (the critical part)

| MSK | Who | What | Done when |
|---|---|---|---|
| 21:00 | N | **On the PC:** start the Windows environment install in the background: Python 3.12, CUDA torch from pytorch.org, then `pip install -r requirements.txt` | `python -c "import torch; print(torch.cuda.is_available())"` prints `True` |
| 21:00 | N | Optional, on the PC, runs unattended: `python scripts/download_openimages.py --max-pear 600 --max-other 150` (extra pears for train only) | `datasets/openimages_yolo/` exists |
| 21:00–23:00 | N, P | Shoot your 10 scenes each from [`SHOT_LIST.md`](SHOT_LIST.md), one folder per scene id. **At least 6 of 12 photos per scene "ugly"** (covered, bad light, clutter): the organizers' set is like that | 122 photos each |
| 23:00 | N, P | Send photos to Nikita's PC (Google Drive / Telegram as files, **not** compressed photos), then `python scripts/import_photos.py --src <your folder> <Platon's folder>` | table shows ~244 photos, no errors |
| 23:15 | N | `python scripts/prelabel.py --images datasets/raw/own/images --out datasets/raw/own/prelabels` | draft boxes for apple/banana/orange |
| 23:30–01:00 | N, P | Label in Roboflow or CVAT (PLAYBOOK §2): upload images + prelabels, N fixes s01–s10, P fixes s11–s20. Add every pear, delete mandarins/lemons, box each banana | all 244 photos reviewed |
| 01:00 | N, P | Cross-check ~20 of each other's photos with `scripts/preview_labels.py`; export YOLO labels to `datasets/raw/own/labels/` | export done |
| 01:15 | N | `python scripts/split_by_scene.py` then `python scripts/dataset_report.py` | both print **OK** for train and val |
| 01:30 | N | Start training and go to sleep, PC stays on: `python scripts/train.py --model yolo11s.pt --epochs 80 --batch 16 --device 0 --name y11s_e80` | training running |

If you fall behind: shoot first, label second. Never skip the split check: if it says a minimum is not met, shoot one more
scene of the missing kind rather than copying photos.

## Saturday 5 Dec: morning (between lessons, small steps only)

| MSK | Who | What |
|---|---|---|
| 08:00–09:00 | N | Glance at `runs/y11s_e80/results.png`. Run `python scripts/evaluate.py --name own_val --images datasets/own/val/images --labels datasets/own/val/labels --sweep --write-config`. Send the printed table to Claude. |
| between lessons | N | Commit and push `weights/best.pt`, `runs/y11s_e80/` (without `weights/`), `config.yaml`, `reports/own_val_*`. From here on **weights and threshold are frozen**. |
| morning | C | Nikita's Claude: draft README sections 4–6 (data, model and training, quality) from `reports/` and the split; draft the slide deck. Friend's Claude: app polish, README section 1, tests. |

Optional: instead of typing commands, Nikita can ask Claude from class to run them on the PC through a Remote Control
session. That needs the Claude desktop app installed and signed in on the PC, and the PC left on.

## Saturday 5 Dec: afternoon (humans back ~15:00)

Revised at 11:35 (Nikita): submit between **20:00 and 20:30**, so `main` stays open until 19:30. Hard deadline 21:00.

| MSK | Who | What | Done when |
|---|---|---|---|
| 15:00–15:30 | N | Photo of the two tables printed by `scripts/run_experiments.py`; push the run logs and reports from the PC | tables in the chat, logs on GitHub |
| 15:30 | C | Pick size, Open Images yes/no and TTA on own val + the cross-photographer table; commit `weights/best.pt`, `config.yaml`, run logs to `main` | "weights on main" in `COORDINATION.md` |
| 15:30–16:45 | PC | Optional YOLO26 run, unattended: `python scripts/run_experiments.py --runs y26l_640` (or `y26l_640_oi`) | its tables printed |
| 15:45–17:30 | N, P | App on real weights: clean install from the README on the Mac, click through every required function, screenshots for `docs/img/`, 3–5 model mistakes, speed + hardware | everything clicked once on each machine |
| 17:00–17:30 | C | YOLO26 verdict; if it wins clearly, replace `weights/best.pt` and re-sweep the threshold. **Model frozen at 17:30** | final `config.yaml` on `main` |
| 17:30–19:30 | N, P, C | README: fill every TODO, metrics tables, data stats, who did what; tests green on GitHub Actions | no TODO left, CI green |
| 19:30 | N, P | Last merges into `main`; after this **`main` is frozen** | no open PRs |
| 19:30–20:00 | N, C | Final check: fresh clone starts the app with the weights, CI green, README links work, repo accessible to the organizers | checklist done |
| 20:00–20:30 | N | `git tag v1.0 && git push --tags`, commit hash into README, **submit the link** | link sent |
| **21:00** | | **Hard deadline: repo link in the organizers' form** | |
| 20:30–23:00 | N, P, C | Slides (5 minutes): problem and user, demo, data, model, own-val metrics, limitations, who did what. Leave a slot for organizers' metrics. One rehearsal. | deck ready except organizers' numbers |

## Sunday 6 Dec

| MSK | Who | What |
|---|---|---|
| ~08:00 | N | Organizers' set opens. Nothing is retrained, threshold unchanged: `python scripts/predict_folder.py --images datasets/organizers/images --name organizers`; convert to their format if needed (never edit predictions) and send. |
| 08:30–09:30 | N, P | Put organizers' results into the slides and README (separately from own-val, with sample sizes). |
| **10:00** | N | **Slides uploaded** |
| **11:00** | N, P | **Defence**: 5 min talk + 3 min Q&A, live demo of the required functions |
