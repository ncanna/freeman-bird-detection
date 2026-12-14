# Frame renaming notes
Convention: `<SITE>_<VIDEO>_<FRAME>.png`. Frames and COCO `file_name` entries were renamed together.

## Renamed
- h03, h23 (`frames/`, `annotations/h03_coco.json`, `h23_coco.json`, `h23_coco_subset.json`, `frame_map.csv` frame column)
- H37, H42, H56, H60 per-video folders (frames + per-video COCO JSON). Video from folder name.
- H60/IMG_0006: frames were `.PNG`; renamed to `.png` (JSON already said `.png`).
- H42 IMG_0001,0002,0005,0007,0009,0011,0013,0015: JSON updated only; no frames on disk.

- H51 (26 videos, 9,828 entries): COCO JSONs used `51_IMG_xxxx_frame_NNNNNN.png`; changed to `H51_IMG_xxxx_...` (video checked against folder). No frames on disk.
- H10_anno (1) (917 frames, tasks 0-2): site from folder, video from filename. `IMG_0018_frame_160.jpg` became `H10_IMG_0018_frame_000160.png` (decoded and re-encoded as PNG, pixel-checked, original .jpg removed); `data/manifest.jsonl` name/extension updated. The `frame` indices in `annotations.json` are task-local indices and were not touched.

- `splits/h23_split*.json`: video stems prefixed with `H23_` (e.g. `H23_IMG_0019`) so prefix matching against the new frame names still works. Code under `hlwdetector/` was not touched.

- H37 `frame_000206(1).png` (IMG_0010), `frame_000211(1).png`, `frame_000128(1).png` (IMG_0024): byte-identical copies of already-renamed frames with no JSON entry. Verified identical with cmp and deleted at the user's request (recoverable from the H37 zips).
- H10 `annotations.json` (task_0, task_1): each shape now has a `file_name` (e.g. `H10_IMG_0016_frame_000000.png`), looked up by its `frame` index in that task's `data/manifest.jsonl` order (CVAT's frame order; 35 and 84 shapes). task_2 has no annotations. The `frame` indices are unchanged.

- H44 IMG_0006 (139 labelme per-frame JSONs, no frames on disk): `00000031.json`/`imagePath 00000031.jpg` became `H44_IMG_0006_frame_000031.json`/`.png`. User-approved assumption: the 8-digit index is the video frame number (unverifiable, no frames on disk).

## Not changed / skipped
- H25: already compliant (`H25_IMG_2075_frame_NNNNNN.png`); folder has no video level, left as is.


## Frames moved into data/frames
All 11,357 convention-named PNGs outside `frames/` were moved (not copied) into per-site folders, matching the existing `h03/`, `h23/` layout: `frames/h10` (917), `h25` (303), `h37` (6,201), `h42` (1,818), `h56` (1,059), `h60` (1,059). No name collisions. The per-video/per-task JSONs were not edited, and they now sit away from their images: their `file_name` values resolve against `frames/<site>/`, not the old folders. H10's `data/manifest.jsonl` files now describe images that live in `frames/h10/`.

## Flattened
`data/frames/` is now flat, with no site subfolders: 66,835 PNGs, all already carrying a site prefix, so none needed relabelling. The two `frame_map.csv` files were merged into `frames/frame_map.csv` (55,478 rows, keyed by the unique frame filename). This supersedes the per-site folder layout described above, and the per-video JSON `file_name` values now resolve against `data/frames/`.

## Combined annotations (`annotations/`)
- `master_coco.json`: 79,221 images, 24,896 annotations, one category (`bird`, id 1). Ids renumbered globally; every `file_name` is unique and resolves against `data/frames/` (H42 and H51 entries point at frames that are not on disk yet, 4,237 + 9,828 images, included as requested; four H51 videos have no annotations).
- Per-site files `<site>_coco.json` for h03, h10, h23, h25, h37, h42, h44, h51, h56, h60. Per-video COCO JSONs (H25, H37, H42, H51, H56, H60) were merged per site, ids renumbered, and the originals deleted.
- `h23_coco_subset.json` is a subset of `h23_coco.json` (checked) so it is not in master; only its category name was normalised.
- Category name normalised to `bird` everywhere (h10 and several others used `Bird`), including `h23_coco.json` and `h23_coco_subset.json`.
- H10 was converted from CVAT (rectangles only, `points` -> `[x,y,w,h]`, all 917 task frames included, `file_name` from the manifest). H44 was converted from labelme (rectangles, `imagePath` -> `file_name`). The source CVAT/labelme files remain in `H10_anno (1)/` and `H44/`.
