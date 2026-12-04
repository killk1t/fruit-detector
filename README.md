# Dataset branch (own photos)

This branch holds only our own photos and their labels, so `main` stays small. Nothing here is code.

- `datasets/raw/own/images/` — photos renamed `<scene_id>_<nn>.jpg` by `scripts/import_photos.py` (scene list: `docs/SHOT_LIST.md` on `main`; per-photo metadata: `data/scenes.csv` on `main`).
- `datasets/raw/own/prelabels/` — draft YOLO boxes from stock COCO `yolo11m.pt` (`scripts/prelabel.py`). **Drafts only:** pears are often marked as `banana`, mandarins as `orange`, banana bunches as one box. Every box is checked by a person.
- `datasets/raw/own/labels/` — checked labels (YOLO format), added after manual review.

## Getting it onto a computer

Into a clone of the repo (paths match what the scripts on `main` expect):

```bash
git fetch origin dataset
git archive origin/dataset datasets | tar -x        # Windows: use Git Bash, or download the ZIP below
```

Or download https://github.com/killk1t/fruit-detector/archive/refs/heads/dataset.zip (signed in to GitHub) and copy its
`datasets/` folder into the repo folder.
