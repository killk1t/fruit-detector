# Shot list: 20 scenes, 244 photos

Split: **Nikita shoots s01–s10, the friend shoots s11–s20.** Each of you: 8 fruit scenes × 12 photos + 2 empty
scenes × 13 photos = **122 photos**. Together: 244 photos (rules minimum: 200, of them ≥160 with fruit, ≥40 empty).
Machine-readable version: [`data/shot_list.csv`](../data/shot_list.csv). Shooting rules: see the next section.

## Shooting rules (both of us)

- iPhone: Settings → Camera → Formats → «Most Compatible», so photos are JPEG, not HEIC.
- Change something between frames: set of fruit, position, angle or distance. No burst mode and no frames from video:
  near-identical frames do not count as own photos.
- Vary scenes: tables and backgrounds, daylight, lamp, evening, shadows; 1–8 fruits; overlaps; fruit cut by the frame edge;
  bowls, plates, bags, boxes. At least half of the photos in every fruit scene are «ugly» (occlusion, bad light, blur).
- Empty scenes are hard cases, not just an empty table: mandarins, lemons, fruit on a phone or laptop screen, packaging
  with drawn fruit, round and yellow objects, an empty bowl.
- One scene = one shooting series in one place under one light; the whole scene goes to one split (train or val).

## What to buy (each of you, reuse it for every scene)

- Apples ×3 of different colours (red, green, yellow), pears ×3 in two colours, bananas: a bunch of 3–4, oranges ×3.
- Look-alikes for the empty scenes: 2 mandarins, 1 lemon, and whatever you have: lime, tomato, peach, onion, ball.

## Nikita: s01–s10

| Scene | Photos | Where / light | What to vary |
|---|---|---|---|
| s01_kitchen_table_ceiling | 12 | kitchen table, ceiling light | all 4 fruits, from 1 up to 8 per photo; top-down and 45° |
| s02_wire_bowl_ceiling | 16 | wire fruit bowl, ceiling light (shot) | piles, overlaps, wires covering fruit, banana bunch |
| s03_cutting_board_warm_lamp | 16 | cutting board, warm lamp (shot) | close-ups, cut-offs, finger over the lens, kiwi/mandarin distractors |
| s04_dark_sofa_table | 19 | dark sofa table, low light (shot) | low light, noise, far shots, mandarin distractors |
| s05_kitchen_bag_jug | 13 | kitchen counter, plastic bags, water jug, pots | fruit inside bags and behind the jug; mandarin distractor |
| s06_hands | 12 | fruit in your hands | walls, floor tiles, fridge; mandarin decoy in hand; one fruit cut off at the edge |
| s07_fridge_shelf | 13 | fridge shelves and drawer | lots of other food around; potatoes next to pears; mandarin decoy |
| s08_pear_vs_apple | 12 | white table, textbook cover | green and brown pears next to green apples and bananas; overripe bananas; finger over the lens once |
| s09_empty_lookalikes | 14 | white table, stone counter | **no target fruit**: kiwis, mandarins, persimmons, plates with drawings, blue glass, gummy pack; finger over the lens once |
| s10_empty_screens_packaging | 16 | desk, kitchen, Christmas tree | **no target fruit**: fruit pictures on a laptop screen (juice packs, a box of apples), fruit prints on packaging, red and gold Christmas baubles, kiwis, plates, plastic bags |

## Friend: s11–s20

| Scene | Photos | Where / light | What to vary |
|---|---|---|---|
| s11_desk_lamp | 12 | desk, warm desk lamp | all 4 fruits, from 1 up to 8 per photo |
| s12_floor_flash | 12 | floor or rug, phone flash on | top-down from standing height |
| s13_windowsill | 12 | window sill (night now, or daylight tomorrow morning) | reflections in the glass, backlight |
| s14_dinner_table | 12 | table with plates, mugs, cutlery | fruit among dishes |
| s15_crowd_bunches | 12 | table | 6–10 fruits per photo, bunches, heavy overlaps |
| s16_far_small | 12 | whole room | fruit far away and small in the frame |
| s17_backpack_box | 12 | backpack, box, chair | fruit partly hidden |
| s18_pear_focus | 12 | table, warm lamp | pears of different colours, alone and mixed with apples and oranges |
| s19_empty_lookalikes | 13 | kitchen | **no target fruit**: mandarins, lemons, tomatoes, round yellow/orange objects |
| s20_empty_screens_kitchen | 13 | kitchen, desk | **no target fruit**: screens and packaging with fruit, empty plates and bowls |

## Rules for every fruit scene

- **Change at least two things between photos:** number of fruits, arrangement, angle, distance, light. No burst
  mode, Live Photo frames or video frames: near-identical photos do not count.
- **Every one of the four fruits should appear in at least 6 photos of each fruit scene** (pear scenes too). This
  lets the split put whole scenes into validation and still reach ≥15 of each fruit there.
- Mix portrait and landscape. Let some fruit be cut off by the frame edge and some hidden behind others.
- Mandarins and lemons may appear in fruit scenes too, as distractors (they are simply not labelled).

## Make half of every scene "ugly" (organizers' warning)

The organizers said their test set has many "ugly" photos: fruit partly covered, bad light, clutter. So **at least 6 of
the 12 photos in every fruit scene must be ugly**, the other 6 normal:

- **Covered:** fruit behind a mug, bottle, bag, a hand or other fruit; only a half or a third visible.
- **Bad light:** one weak lamp far away; a lamp shining into the camera from behind the fruit (backlight); a hard shadow
  across the fruit; flash on up close (glare); warm and cold lamps mixed.
- **Messy:** cluttered table, fruit among dishes, cables, packaging; a mandarin or persimmon right next to an orange.
- **Imperfect camera:** slight shake-blur in 1–2 photos, tilted horizon, fruit cut off by the frame edge, fruit far and small.

Limit: when labelling you must still be able to tell what each fruit is. Training adds more of this synthetically
(`scripts/train.py --aug hard`, the default).

## If you have only a few pears or oranges

Nikita has 2 pears and 2 oranges. That is enough: the rules count boxes per photo, so put **both pears and at least one
orange in 8 of the 12 photos of every fruit scene** (standing, lying, turned, half hidden, near and far). Pears are the
class COCO doesn't know, so they need the most examples. Mandarins, kiwis and persimmons can sit in fruit scenes as
distractors (they are not labelled) and are the main objects of the empty scenes; a persimmon is a great "not an orange".

## Fast way to keep scenes apart on the phone

Before each scene, photograph a sheet of paper with the scene number written big ("s01"). When you copy the photos to the
PC, cut the camera roll at those sheets into scene folders and **delete the sheet photos**.

## Saving the photos

Make **one folder per scene, named exactly like the scene id** (for example `s03_cutting_board_close/`) and put that
scene's photos in it. Both phones name files `IMG_0001.jpg`, so folders keep your photos and your friend's from
colliding. iPhone: Settings → Camera → Formats → **Most Compatible** (JPEG, not HEIC).

Then import them (safe to run again after adding more photos; already imported ones are skipped):

```bash
python scripts/import_photos.py --src "D:/fruit_photos" --dry-run   # show what would happen
python scripts/import_photos.py --src "D:/fruit_photos"             # copy + fill data/scenes.csv
```

It renames photos to `<scene_id>_<nn>.jpg` in `datasets/raw/own/images/`, fills `data/scenes.csv` (place, light,
background from `data/shot_list.csv`), refuses HEIC/video, warns about near-identical photos, and prints photos per
scene against the plan. You can pass both people's folders at once: `--src D:/nikita_photos D:/friend_photos`.
