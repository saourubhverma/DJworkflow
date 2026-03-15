#!/usr/bin/env python
import argparse
import os
from pydub import AudioSegment
from rich import print as rprint


def parse_args():
    ap = argparse.ArgumentParser(description="Create audio previews for tracks")
    ap.add_argument("--input-dir", default="audio/")
    ap.add_argument("--out-dir", default="cache/previews/")
    ap.add_argument("--start-sec", type=int, default=60)
    ap.add_argument("--duration-sec", type=int, default=30)
    ap.add_argument("--ext", default="mp3")
    return ap.parse_args()


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def convert_file(src_path: str, dst_path: str, start_ms: int, duration_ms: int):
    audio = AudioSegment.from_file(src_path)
    end_ms = min(len(audio), start_ms + duration_ms)
    clip = audio[start_ms:end_ms]
    clip.export(dst_path, format=os.path.splitext(dst_path)[1].lstrip("."))


def main():
    args = parse_args()
    ensure_dir(args.out_dir)
    start_ms = args.start_sec * 1000
    duration_ms = args.duration_sec * 1000

    count = 0
    for root, _, files in os.walk(args.input_dir):
        for fn in files:
            if fn.startswith('.'):
                continue
            src = os.path.join(root, fn)
            base, _ = os.path.splitext(fn)
            dst = os.path.join(args.out_dir, f"{base}.{args.ext}")
            try:
                convert_file(src, dst, start_ms, duration_ms)
                count += 1
            except Exception as e:
                rprint(f"[yellow]Skip {src}: {e}")
    rprint(f"[bold green]Previews created:[/] {count} -> {args.out_dir}")


if __name__ == "__main__":
    main()
