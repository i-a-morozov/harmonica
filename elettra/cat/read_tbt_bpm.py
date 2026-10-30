#!/usr/bin/env python3
"""Read synchronized horizontal and vertical TbT data from Elettra 2.0 BPMs.

When this file is run as a program, the acquired data are
saved in a compressed csv file.
"""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tango


RIG = "tango://192.168.190.66:20002/"
POOL = "pool=sr/diagnostics/ebpm/tcbuf_base"
PLANES = {"x": "HorPosTbt", "y": "VerPosTbt"}

ALL_BPMS = [
    f"sr/diagnostics/rtbpm_s{sector:02d}.{number:02d}"
    for sector in range(1, 13)
    for number in range(1, 15)
]


def _device(bpm):
    dev = tango.DeviceProxy(RIG + bpm)
    dev.set_timeout_millis(60000)
    return dev


def _newest_counter(bpm, plane="HorPosTbt"):
    values = _device(bpm).GetSamplesF64([
        "target=tcbuf",
        POOL,
        f"attr0={bpm}/{plane}@counter",
        "mode=last_n",
        "n=1",
    ])
    return int(values[0])


def _read_one(bpm, plane, first, last):
    values = _device(bpm).GetSamplesI32([
        "target=tcbuf",
        POOL,
        f"attr0={bpm}/{plane}",
        "mode=counter_range",
        f"counter_start={first}",
        f"counter_end={last}",
    ])
    return np.asarray(values, dtype=np.int32)


def _read_bpm(bpm, first, last, expected):
    """Read both planes, returning the error instead of aborting all BPMs."""
    try:
        x = _read_one(bpm, PLANES["x"], first, last)
        y = _read_one(bpm, PLANES["y"], first, last)
        if x.size != expected or y.size != expected:
            raise RuntimeError(
                f"expected {expected} samples, received x={x.size}, y={y.size}"
            )
        return bpm, x, y, None
    except Exception as exc:
        return bpm, None, None, str(exc)


def read_tbt(bpms, turns=256, workers=4):
    """Return synchronized TbT data from the requested BPMs.

    Parameters
    ----------
    bpms : sequence of str
        Tango BPM device names in the desired ring order.
    turns : int
        Number of common turns to acquire.
    workers : int
        Maximum number of simultaneous Tango requests.

    Returns
    -------
    dict
        ``x`` and ``y`` have shape ``(number_of_bpms, turns)``. ``turns`` is
        the common 64-bit turn-counter array and ``bpms`` contains the names.
    """
    bpms = list(bpms)
    if not bpms:
        raise ValueError("At least one BPM must be requested")
    if turns < 1:
        raise ValueError("turns must be positive")

    last = _newest_counter(bpms[0])
    first = last - turns + 1

    with ThreadPoolExecutor(max_workers=min(workers, len(bpms))) as pool:
        results = list(pool.map(
            lambda bpm: _read_bpm(bpm, first, last, turns), bpms
        ))

    good = [(bpm, x, y) for bpm, x, y, error in results if error is None]
    errors = [(bpm, error) for bpm, _, _, error in results if error is not None]
    if not good:
        raise RuntimeError("No BPM returned complete synchronized x/y data")

    kept, x_arrays, y_arrays = zip(*good)
    x = np.stack(x_arrays)
    y = np.stack(y_arrays)
    return {
        "bpms": np.asarray(kept),
        "turns": np.arange(first, last + 1, dtype=np.int64),
        "x": x,
        "y": y,
        "errors": errors,
    }


def save_csv(filename, data):
    """Save one row per turn with clear x/y columns for every BPM."""
    short_names = [
        name.rsplit("/", 1)[-1].replace("rtbpm_", "").upper()
        for name in data["bpms"]
    ]
    header = ["turn"]
    for name in short_names:
        header.extend([f"{name}_x", f"{name}_y"])

    with open(filename, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for turn_index, turn in enumerate(data["turns"]):
            row = [int(turn)]
            for bpm_index in range(len(data["bpms"])):
                row.extend([
                    int(data["x"][bpm_index, turn_index]),
                    int(data["y"][bpm_index, turn_index]),
                ])
            writer.writerow(row)


def save_data(filename, data):
    """CSV by default; NPZ remains available for large acquisitions."""
    if Path(filename).suffix.lower() == ".npz":
        np.savez_compressed(
            filename,
            bpms=data["bpms"],
            turns=data["turns"],
            x=data["x"],
            y=data["y"],
        )
    else:
        save_csv(filename, data)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Read synchronized x/y turn-by-turn BPM data"
    )
    parser.add_argument(
        "--bpm",
        action="append",
        dest="bpms",
        help=("BPM Tango name; repeat for multiple BPMs. "
              "Default: sr/diagnostics/rtbpm_s01.01"),
    )
    parser.add_argument(
        "--all", action="store_true", help="read all 168 BPMs"
    )
    parser.add_argument("--turns", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", default="tbt_bpm_data.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.all and args.bpms:
        raise SystemExit("Use either --all or --bpm, not both")

    bpms = ALL_BPMS if args.all else (
        args.bpms or ["sr/diagnostics/rtbpm_s01.01"]
    )
    data = read_tbt(bpms, turns=args.turns, workers=args.workers)
    save_data(args.output, data)

    print(f"Saved {len(data['bpms'])} BPM(s) x {args.turns} turns")
    print(f"Array shapes: x={data['x'].shape}, y={data['y'].shape}")
    print(f"Turn range: {data['turns'][0]} .. {data['turns'][-1]}")
    print(f"Output: {args.output}")
    if data["errors"]:
        print(f"Skipped {len(data['errors'])} BPM(s):")
        for bpm, error in data["errors"]:
            first_line = error.splitlines()[0] if error else "unknown error"
            print(f"  {bpm}: {first_line}")


if __name__ == "__main__":
    main()
