"""
Pack extracted frames into uncompressed tar archives, one set per split, for sharing.

    python utilities/tar_frames_by_split.py \
        --split-json data/splits/split.json \
        --frames-dir data/frames \
        --out-dir $HOME/scratch/frame_tars \
        --max-gb 4

Streaming mode (no local tar files, for when disk quota is the constraint):
    python utilities/tar_frames_by_split.py --stream-to box:freeman-frames --split test
  Each part is tarred on the fly and piped into `rclone rcat`, so nothing is staged on disk.
  Parts already on the remote are skipped (rerun after a timeout to resume), and each upload's size
  is checked against the bytes streamed; a mismatch deletes the remote file and aborts.

Output (in --out-dir):
    train_part01.tar, train_part02.tar, val_part01.tar, test_part01.tar, ...
    manifest.json      # split -> parts -> {file, n_frames, n_videos, bytes}

Design notes:
  * PNGs are already compressed, so tars are NOT gzipped -- that is just wasted CPU time.
  * Frames are matched to splits by video-stem prefix (<stem>_frame_<n>.png), same as DatasetManager.
    The directory is scanned once, so it stays fast with tens of thousands of files.
  * A video's frames are never split across parts, and parts stay under --max-gb (default 4, safely
    below Box's 5 GB file limit). A single video larger than the cap gets its own part.
  * Part assignment is deterministic and each tar is written to *.partial then renamed, so a job that
    times out can simply be rerun: finished parts are skipped.
  * Archive member names are `frames/<file>`, so extracting every tar in the same directory
    reconstructs `frames/`. Use --split to build one split per job.
  * Without --stream-to, write --out-dir on scratch, not a quota-limited home/project directory.

Extract on the receiving side:
    for f in *.tar; do tar -xf "$f"; done
"""
import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path

FRAME_SEP = "_frame_"


def scan_frames(frames_dir):
    """One pass over frames_dir -> {video_stem: [(file_name, size), ...]}."""
    by_stem = defaultdict(list)
    with os.scandir(frames_dir) as it:
        for e in it:
            if not e.is_file():
                continue
            stem, sep, _ = e.name.rpartition(FRAME_SEP)
            if not sep:
                continue
            by_stem[stem].append((e.name, e.stat().st_size))
    for files in by_stem.values():
        files.sort()
    return by_stem


def plan_parts(stems, by_stem, max_bytes):
    """Greedy-pack whole videos (sorted) into parts of at most max_bytes."""
    parts, cur, cur_bytes = [], [], 0
    for stem in sorted(stems):
        vid_bytes = sum(s for _, s in by_stem[stem])
        if cur and cur_bytes + vid_bytes > max_bytes:
            parts.append(cur)
            cur, cur_bytes = [], 0
        cur.append(stem)
        cur_bytes += vid_bytes
    if cur:
        parts.append(cur)
    return parts


def write_tar(path, stems, by_stem, frames_dir):
    tmp = path.with_suffix(".tar.partial")
    with tarfile.open(tmp, "w") as tar:
        for stem in stems:
            for name, _ in by_stem[stem]:
                tar.add(frames_dir / name, arcname=f"frames/{name}", recursive=False)
    tmp.rename(path)


class CountingWriter:
    """File-like wrapper that counts bytes written (tarfile stream mode only needs write())."""

    def __init__(self, f):
        self.f, self.n = f, 0

    def write(self, b):
        self.n += len(b)
        return self.f.write(b)


def remote_sizes(rclone, remote):
    """{file_name: size} for files directly under `remote` ({} if the directory doesn't exist yet)."""
    r = subprocess.run([rclone, "lsjson", "--files-only", remote], capture_output=True, text=True)
    if r.returncode == 3:  # directory not found
        return {}
    if r.returncode != 0:
        sys.exit(f"rclone lsjson {remote} failed:\n{r.stderr}")
    return {e["Name"]: e["Size"] for e in json.loads(r.stdout)}


def stream_tar(rclone, remote, fname, stems, by_stem, frames_dir):
    """Tar `stems` straight into `rclone rcat remote/fname`; returns bytes streamed."""
    proc = subprocess.Popen([rclone, "rcat", f"{remote}/{fname}"], stdin=subprocess.PIPE)
    out = CountingWriter(proc.stdin)
    try:
        with tarfile.open(fileobj=out, mode="w|") as tar:
            for stem in stems:
                for name, _ in by_stem[stem]:
                    tar.add(frames_dir / name, arcname=f"frames/{name}", recursive=False)
    except BaseException:
        # Kill rather than close stdin: closing would let rcat commit a truncated file.
        proc.kill()
        proc.wait()
        raise
    proc.stdin.close()
    if proc.wait() != 0:
        sys.exit(f"rclone rcat failed for {fname} (exit {proc.returncode})")
    return out.n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-json", default="data/splits/split.json")
    ap.add_argument("--frames-dir", default="data/frames")
    ap.add_argument("--out-dir", help="Where to write the tars (use scratch). Required unless --stream-to")
    ap.add_argument("--stream-to", metavar="REMOTE:PATH",
                    help="Stream each tar to this rclone remote path instead of writing local files")
    ap.add_argument("--rclone", default="rclone", help="rclone binary (default: rclone on PATH)")
    ap.add_argument("--max-gb", type=float, default=4.0, help="Max size of each tar part in GiB")
    ap.add_argument("--split", action="append", help="Only build this split (repeatable); default all")
    ap.add_argument("--dry-run", action="store_true", help="Print the plan and sizes; write nothing")
    args = ap.parse_args()

    if not args.stream_to and not args.out_dir:
        sys.exit("Give --out-dir (local tars) or --stream-to REMOTE:PATH")
    frames_dir = Path(args.frames_dir)
    stream = args.stream_to.rstrip("/") if args.stream_to else None
    out_dir = Path(args.out_dir or tempfile.mkdtemp(prefix="frame_manifest_"))
    max_bytes = int(args.max_gb * 1024**3)
    split = json.loads(Path(args.split_json).read_text())

    print(f"Scanning {frames_dir} ...", flush=True)
    by_stem = scan_frames(frames_dir)
    total_frames = sum(len(v) for v in by_stem.values())
    print(f"Found {total_frames} frames across {len(by_stem)} videos")

    claimed = set()
    for name, stems in split.items():
        claimed.update(stems)
    orphans = sorted(set(by_stem) - claimed)
    if orphans:
        print(f"WARNING: {len(orphans)} videos on disk are in no split and will NOT be archived "
              f"(e.g. {orphans[:3]})", file=sys.stderr)

    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
    on_remote = remote_sizes(args.rclone, stream) if stream and not args.dry_run else {}
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    for name in (args.split or list(split)):
        if name not in split:
            sys.exit(f"Split '{name}' not in {args.split_json} (has: {list(split)})")
        missing = [s for s in split[name] if s not in by_stem]
        if missing:
            print(f"WARNING [{name}]: {len(missing)} stems have no frames (e.g. {missing[:3]})", file=sys.stderr)
        stems = [s for s in split[name] if s in by_stem]
        parts = plan_parts(stems, by_stem, max_bytes)
        entries = []
        for i, part_stems in enumerate(parts, 1):
            fname = f"{name}_part{i:02d}.tar"
            n_frames = sum(len(by_stem[s]) for s in part_stems)
            nbytes = sum(sz for s in part_stems for _, sz in by_stem[s])
            entries.append({"file": fname, "n_videos": len(part_stems), "n_frames": n_frames,
                            "bytes": nbytes, "videos": sorted(part_stems)})
            print(f"[{name}] {fname}: {len(part_stems)} videos, {n_frames} frames, {nbytes / 1024**3:.2f} GiB")
            if args.dry_run:
                continue
            if stream:
                if fname in on_remote:
                    print("  already on remote, skipping")
                    continue
                n = stream_tar(args.rclone, stream, fname, part_stems, by_stem, frames_dir)
                got = remote_sizes(args.rclone, stream).get(fname)
                if got != n:
                    subprocess.run([args.rclone, "deletefile", f"{stream}/{fname}"])
                    sys.exit(f"Size mismatch for {fname}: streamed {n} bytes, remote has {got}. Deleted; rerun.")
                print(f"  uploaded and verified ({n / 1024**3:.2f} GiB)")
                continue
            path = out_dir / fname
            if path.exists():
                print("  exists, skipping")
                continue
            write_tar(path, part_stems, by_stem, frames_dir)
        manifest[name] = entries
        if not args.dry_run:
            manifest_path.write_text(json.dumps(manifest, indent=2))

    if not args.dry_run:
        if stream:
            subprocess.run([args.rclone, "copyto", str(manifest_path), f"{stream}/manifest.json"], check=True)
            print(f"Done. Manifest uploaded to {stream}/manifest.json")
        else:
            print(f"Done. Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
