#!/bin/env python

"""
Copy synchronized Elettra 2.0 twin TbT data to a local control system

"""

from __future__ import annotations

import argparse
import time

from typing import Any
from typing import Callable
from typing import Protocol
from typing import Sequence

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

import epics
import tango

SOURCE_URL = "tango://192.168.190.66:20002/"
SOURCE_POOL = "pool=sr/diagnostics/ebpm/tcbuf_base"
SOURCE_PLANES = {"x": "HorPosTbt", "y": "VerPosTbt"}
LOCAL_TANGO_URL = "tango://127.0.0.1:12345/{device}#dbase=no"
MAX_TURNS = 8192
SECTORS_COUNT = 12
BPMS_PER_SECTOR = 14
BPM_NAMES = [f"sr/diagnostics/rtbpm_s{sector:02d}.{number:02d}" for sector in range(1, SECTORS_COUNT + 1) for number in range(1, BPMS_PER_SECTOR + 1)]


def convert_name(bpm: str) -> str:
    *_, leaf = str(bpm).strip().lower().rsplit("/", 1)
    if not leaf.startswith("rtbpm_s") or "." not in leaf:
        raise ValueError(f"invalid BPM name: {bpm!r}")
    return ("BPM_" + leaf.removeprefix("rtbpm_").replace(".", "_").upper())


def source_device(source_url: str, bpm: str) -> Any:
    device = tango.DeviceProxy(source_url.rstrip("/") + "/" + bpm)
    device.ping()
    device.set_timeout_millis(50_000)
    return device


def get_counter(device: Any) -> int:
    return int(device.read_attribute("rt_seq").value)


def read_bpm(device: Any, bpm: str, counter_start: int, counter_end: int, count: int) -> tuple[str, np.ndarray | None, np.ndarray | None, str | None,]:
    try:
        values = device.GetSamplesI32(["target=tcbuf", SOURCE_POOL, f"attr0={bpm}/{SOURCE_PLANES['x']}", f"attr1={bpm}/{SOURCE_PLANES['y']}", "mode=counter_range", f"counter_start={counter_start}", f"counter_end={counter_end}"])
        values = np.asarray(values, dtype=np.float64)
        if values.size != 2 * count:
            raise RuntimeError(f"expected {2 * count} samples, received {values.size}")
        x = values[:count]
        y = values[count:]
        return bpm, x, y, None
    except Exception as exception:
        return bpm, None, None, str(exception)


@dataclass
class LoadResult:
    loaded: list[str]
    skipped: list[tuple[str, str]]
    counter_start: int
    counter_end: int

        
class Destination(Protocol):
    def write(self, name: str, plane: str, value: np.ndarray) -> None:
        ...


class TangoDestination:
    def __init__(self, url:str = LOCAL_TANGO_URL) -> None:
        self.url = url
        self.proxies: dict[str, Any] = {}
    def write(self, name: str, plane: str, value: np.ndarray) -> None:
        device = f"bpm/{name.lower()}/tbt"
        link = self.url.format(device=device)
        if link not in self.proxies:
            self.proxies[link] = tango.DeviceProxy(link)
        self.proxies[link].write_attribute(f"data_{plane}", value)


class EpicsDestination:
    def __init__(self, prefix: str = "BPM") -> None:
        self.prefix = prefix
    def write(self, name: str, plane: str, value: np.ndarray) -> None:
        pv = f"{self.prefix}:{name}:DATA:{plane.upper()}"
        if epics.caput(pv, value, wait=True) != 1:
            raise RuntimeError(f"failed to write {pv}")


def load_tbt(
    destination: Destination,
    *,
    count: int = 1024,
    workers: int = 16,
    scale: float = 1.0e-9,
    source_url: str = SOURCE_URL,
    bpms: Sequence[str] = BPM_NAMES,
    progress: Callable[[int, int, str], None] | None = None,
) -> LoadResult:
    """
    Acquire one synchronized snapshot and copy it to a local cs

    """
    names = list(bpms)
    if not names:
        raise ValueError("at least one BPM is required")
    if not 1 <= count <= MAX_TURNS:
        raise ValueError(f"count must be between 1 and {MAX_TURNS}")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    devices = {bpm: source_device(source_url, bpm) for bpm in names}
    counter_end = get_counter(devices[names[0]])
    time.sleep(0.001)
    counter_start = counter_end - count + 1
    with ThreadPoolExecutor(max_workers=min(workers, len(names))) as pool:
        rows = list(pool.map(lambda bpm: read_bpm(devices[bpm], bpm, counter_start, counter_end, count), names))
    loaded: list[str] = []
    skipped: list[tuple[str, str]] = []
    good = [(bpm, x, y) for bpm, x, y, error in rows if error is None]
    skipped.extend((bpm, error or "unknown error") for bpm, _, _, error in rows if error is not None)
    if not good:
        raise RuntimeError("no BPM returned complete synchronized x/y data")
    total = len(good)
    for index, (bpm, x, y) in enumerate(good, start=1):
        name = convert_name(bpm)
        try:
            assert x is not None and y is not None
            destination.write(name, "x", x * scale)
            destination.write(name, "y", y * scale)
            loaded.append(name)
            if progress is not None:
                progress(index, total, name)
        except Exception as exception:
            skipped.append((bpm, f"destination write failed: {exception}"))
    if not loaded:
        raise RuntimeError("acquisition succeeded, but no BPM could be written")
    return LoadResult(loaded, skipped, counter_start, counter_end)


def parse(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load synchronized Elettra 2.0 twin TbT data into a fake control system")
    parser.add_argument("--count", type=int, default=1024, help=f"number of common turns to load (default: 1024, maximum: {MAX_TURNS})")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--tango", action="store_true", help="write to the fake Tango server")
    destination.add_argument("--epics", action="store_true", help="write to the fake EPICS IOC")
    parser.add_argument("--workers", type=int, default=16, help="parallel twin reads (default: 16)")
    parser.add_argument("--source-url", default=SOURCE_URL, help=f"digital-twin Tango URL (default: {SOURCE_URL})")
    parser.add_argument("--scale", type=float, default=1.0e-9, help="source position to metre conversion (default: 1e-9)")
    parser.add_argument("--prefix", default="BPM", help="EPICS PV prefix (default: BPM)")
    parser.add_argument("--tango-url", default=LOCAL_TANGO_URL, help="fake Tango URL template; must contain {device}")
    return parser.parse_args(argv)


def destination(args: argparse.Namespace) -> Destination:
    if args.tango:
        if "{device}" not in args.tango_url:
            raise ValueError("--tango-url must contain {device}")
        return TangoDestination(args.tango_url)
    return EpicsDestination(args.prefix)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse(argv)
    result = load_tbt(destination(args), count=args.count, workers=args.workers, scale=args.scale, source_url=args.source_url)
    target = "Tango" if args.tango else "EPICS"
    print(f"Loaded {len(result.loaded)} BPM(s) x {args.count} turns into {target} (counters {result.counter_start}..{result.counter_end})")
    if result.skipped:
        print(f"Skipped {len(result.skipped)} BPM(s):")
        for bpm, error in result.skipped:
            error, *_ = error.splitlines()
            print(f"  {bpm}: {error}")
    return 0


if __name__ == "__main__":
    main()