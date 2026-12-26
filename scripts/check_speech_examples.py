#!/usr/bin/env python3
"""Verify the published speech tracks without loading a model or downloading data."""
import argparse
import hashlib
import json
from pathlib import Path
import wave


ROOT = Path(__file__).resolve().parents[1]
TRACKS = ("gt", "llmcodec", "auv", "bigcodec", "unicodec", "wavtok")


def check_clip(root, row):
    sample = row["sample"]
    files = {"gt": row["ground_truth"], **row["reconstructions"]}
    if set(files) != set(TRACKS):
        raise ValueError(f"{sample} has an incomplete or unexpected set of tracks")
    reference = row["reference"]
    for track in TRACKS:
        relative = f"webpage/audio/speech/{sample}_{track}.wav"
        if files[track] != relative:
            raise ValueError(f"{sample} {track} does not point to {relative}")
        path = root / relative
        with wave.open(str(path), "rb") as audio:
            if (audio.getnchannels(), audio.getframerate(), audio.getnframes()) != (
                    1, reference["rate_hz"], reference["frames"]):
                raise ValueError(f"mismatched audio format in {relative}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != row["sha256"][track]:
            raise ValueError(f"{relative} differs from the published file")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", choices=[f"s{i}" for i in range(1, 6)], help="limit the check to one sample")
    parser.add_argument("--parquet", type=Path, help="also compare a local copy of the referenced Speech split")
    args = parser.parse_args()
    try:
        data = json.loads((ROOT / "webpage/audio/metadata.json").read_text(encoding="utf-8"))
        examples = data["speech"]
        if [row["sample"] for row in examples] != [f"s{i}" for i in range(1, 6)]:
            raise ValueError("expected the published speech examples s1 through s5")
        if args.parquet:
            import io
            import numpy as np
            import pyarrow.parquet as pq
            import soundfile as sf
            source = next(pq.ParquetFile(args.parquet).iter_batches(batch_size=5)).to_pylist()
        for row in examples:
            if args.sample and args.sample != row["sample"]:
                continue
            files = check_clip(ROOT, row)
            reference = row["reference"]
            if args.parquet:
                example = source[reference["row"]]
                wav, rate = sf.read(io.BytesIO(example["audio"]["bytes"]), dtype="float32")
                actual, actual_rate = sf.read(ROOT / files["gt"], dtype="float32")
                if wav.ndim == 2:
                    wav = wav.mean(axis=1)
                peak = np.max(np.abs(wav))
                if peak > 1.0:
                    wav = wav / peak
                # Match the page exporter, including trailing silence on short inputs.
                target = np.zeros_like(actual)
                count = min(len(wav), len(actual))
                target[:count] = wav[:count]
                print(f"{row['sample']} source {len(wav)} frames, kept {count}, zero padded {len(actual) - count}")
                if (example["source"] != row["source"] or rate != actual_rate or
                        not np.array_equal(target, actual)):
                    raise ValueError(f"source audio does not match {row['sample']}")
            print(row["sample"], row["source"], f"Speech[{reference['row']}]",
                  reference["rate_hz"], "Hz", len(files), "matched tracks")
    except (OSError, ValueError, ImportError, KeyError, IndexError, StopIteration, wave.Error, EOFError) as exc:
        parser.error(f"speech example check failed: {exc}")


if __name__ == "__main__":
    main()
