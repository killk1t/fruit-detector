"""Import our own photos into the dataset.

Expected input: one folder per scene, named exactly like the scene id from data/shot_list.csv:

    my_photos/
      s01_kitchen_table_ceiling/IMG_0001.jpg ...
      s09_empty_lookalikes/IMG_0420.jpg ...

What it does:
  * copies photos to datasets/raw/own/images/<scene_id>_<nn>.jpg (both phones name files IMG_0001.jpg,
    so the scene prefix keeps them apart); the original bytes are kept, EXIF rotation is applied later by split_by_scene.py;
  * skips photos that were already imported (same bytes), so it is safe to run again after adding more photos;
  * refuses HEIC/HEIF and video files (iPhone: Settings -> Camera -> Formats -> Most Compatible);
  * warns about near-identical photos inside a scene (they do not count as separate photos under the rules);
  * fills data/scenes.csv (place / light / background from data/shot_list.csv) and drops rows of missing photos;
  * prints photos per scene vs the plan.

Example:
    python scripts/import_photos.py --src "D:/fruit_photos"            # Windows
    python scripts/import_photos.py --src ~/fruit_photos --dry-run      # only show what would happen
"""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitscan.photo_import import (  # noqa: E402
    file_sha256, list_scene_files, merge_scene_rows, near_duplicates, plan_scene, read_scene_rows, read_shot_list,
    scene_folders, scene_row, write_scene_rows,
)
from fruitscan.yolo_io import list_images  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, nargs="+", help="folder(s) that contain one subfolder per scene")
    ap.add_argument("--dest", default="datasets/raw/own/images")
    ap.add_argument("--scenes", default="data/scenes.csv")
    ap.add_argument("--shot-list", default="data/shot_list.csv")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, copy nothing")
    args = ap.parse_args(argv)

    dest = (ROOT / args.dest) if not Path(args.dest).is_absolute() else Path(args.dest)
    scenes_csv = (ROOT / args.scenes) if not Path(args.scenes).is_absolute() else Path(args.scenes)
    shot_list = read_shot_list(ROOT / args.shot_list if not Path(args.shot_list).is_absolute() else args.shot_list)

    known = {file_sha256(p) for p in list_images(dest)} if dest.exists() else set()
    plans, problems, warnings = [], [], []
    for src_root in args.src:
        src_root = Path(src_root).expanduser()
        if not src_root.is_dir():
            problems.append(f"Folder not found: {src_root}")
            continue
        for folder in scene_folders(src_root):
            if shot_list and folder.name not in shot_list:
                warnings.append(f"Folder '{folder.name}' is not a scene id from {args.shot_list}; imported anyway, "
                                "but place/light/background will be empty in scenes.csv.")
            _, rejected = list_scene_files(folder)
            for r in rejected:
                problems.append(f"Unsupported file (convert to JPEG first): {r}")
            plan, skipped = plan_scene(folder, dest, known)
            plans.extend(plan)
            if skipped:
                print(f"{folder.name}: {len(skipped)} photo(s) already imported, skipped")
            for a, b, d in near_duplicates([p.src for p in plan]):
                warnings.append(f"Near-duplicate photos in {folder.name}: {a.name} ~ {b.name} (distance {d}). "
                                "Keep one of them or change the scene between shots.")

    for w in warnings:
        print(f"[warning] {w}")
    if problems:
        for p in problems:
            print(f"[error] {p}")
        print("Nothing was copied. Fix the errors above and run again.")
        return 1

    print(f"\n{len(plans)} new photo(s) to import into {dest}")
    if args.dry_run:
        for p in plans:
            print(f"  {p.src} -> {p.dst_name}")
        return 0

    dest.mkdir(parents=True, exist_ok=True)
    for p in plans:
        shutil.copy2(p.src, dest / p.dst_name)

    present = {p.name for p in list_images(dest)}
    new_rows = [scene_row(p.dst_name, p.scene_id, shot_list) for p in plans]
    rows, dropped = merge_scene_rows(read_scene_rows(scenes_csv), new_rows, present)
    # photos that are in dest but have no row yet (copied by hand earlier) get a row from their name prefix
    have = {r["file"] for r in rows}
    for name in sorted(present - have):
        sid = name.rsplit("_", 1)[0]
        rows.append(scene_row(name, sid, shot_list))
        warnings.append(f"{name} had no row in scenes.csv; added with scene '{sid}' guessed from the name")
    write_scene_rows(scenes_csv, rows)
    if dropped:
        print(f"Removed {len(dropped)} row(s) from {args.scenes} whose photo does not exist: {', '.join(dropped[:5])}"
              f"{' ...' if len(dropped) > 5 else ''}")

    # summary vs plan
    per_scene: dict[str, int] = {}
    for r in rows:
        per_scene[r["scene_id"]] = per_scene.get(r["scene_id"], 0) + 1
    print(f"\n{'scene':32} {'photos':>6} {'plan':>5}")
    for sid in sorted(set(per_scene) | set(shot_list)):
        planned = shot_list.get(sid, {}).get("frames", "")
        print(f"{sid:32} {per_scene.get(sid, 0):>6} {planned:>5}")
    print(f"{'TOTAL':32} {sum(per_scene.values()):>6}")
    print(f"\nscenes.csv updated: {scenes_csv}. Next: python scripts/prelabel.py "
          f"--images {args.dest} --out datasets/raw/own/prelabels")
    return 0


if __name__ == "__main__":
    sys.exit(main())
