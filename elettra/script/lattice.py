#!/bin/env python

"""
Convert a pyAT mat lattice to an m file and load it into a CatDS simulator

"""

from __future__ import annotations

import argparse
import time

from pathlib import Path
from typing import Sequence

import at
import numpy as np
import tango


CAT_TANGO_HOST = "srv-tango-ctrl-01:20000"
ENERGY = 2_400_000_000.0
TIMEOUT = 30_000
START_WAIT = 5.0


def make_url(tango_host: str, device: str) -> str:
    if device.startswith("tango://"):
        return device
    return f"tango://{tango_host.rstrip('/')}/{device.lstrip('/')}"


def make_m_file(input_mat: str | Path, output: str | Path | None = None, *, use: str = "RING", energy: float = ENERGY) -> Path:
    input_mat = Path(input_mat)
    if not input_mat.is_file():
        raise FileNotFoundError(input_mat)
    if input_mat.suffix.lower() != ".mat":
        raise ValueError(f"input lattice must be a .mat file: {input_mat}")
    output = Path(output) if output is not None else input_mat.with_name(f"{input_mat.stem}_ring.m")
    if output.suffix.lower() != ".m":
        raise ValueError(f"output lattice must be an .m file: {output}")
    ring = at.load_lattice(input_mat, use=use, energy=energy)
    at.save_lattice(ring, output)
    return output


def load_lattice(
    input_mat: str | Path,
    device: str,
    *,
    output: str | Path | None = None,
    tango_host: str = CAT_TANGO_HOST,
    use: str = "RING",
    energy: float = ENERGY,
    timeout: int = TIMEOUT,
    start_wait: float = START_WAIT,
) -> Path:
    output = make_m_file(input_mat, output, use=use, energy=energy)
    lattice_lines = output.read_text(encoding="utf-8").splitlines()
    if not lattice_lines:
        raise RuntimeError(f"generated lattice is empty: {output}")

    proxy = tango.DeviceProxy(make_url(tango_host, device))
    proxy.set_timeout_millis(timeout)
    proxy.ping()
    proxy.write_attribute("lattice_m_configuration", lattice_lines)
    proxy.command_inout("Start")
    time.sleep(start_wait)
    proxy.write_attribute("energy", energy)
    proxy.write_attribute("enable_chromaticity", np.uint8(1))
    proxy.write_attribute("enable_optics", np.uint8(1))
    proxy.write_attribute("enable_ohmienvelope", np.uint8(1))
    return output


def parse(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert a pyAT mat lattice and load it into a CatDS simulator")
    parser.add_argument("input", type=Path, help="input pyAT .mat lattice")
    parser.add_argument("--device", required=True, help="CatDS device name or full Tango URL")
    parser.add_argument("--output", type=Path, help="generated .m file (default: INPUT_ring.m)")
    parser.add_argument("--tango-host", default=CAT_TANGO_HOST, help=f"CatDS Tango host (default: {CAT_TANGO_HOST})")
    parser.add_argument("--use", default="RING", help="lattice variable in the mat file (default: RING)")
    parser.add_argument("--energy", type=float, default=ENERGY, help="beam energy in eV (default: 2.4e9)")
    parser.add_argument("--timeout", type=int, default=TIMEOUT, help="Tango timeout in milliseconds (default: 30000)")
    parser.add_argument("--start-wait", type=float, default=START_WAIT, help="seconds to wait after Start (default: 5)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse(argv)
    output = load_lattice(args.input, args.device, output=args.output, tango_host=args.tango_host, use=args.use, energy=args.energy, timeout=args.timeout, start_wait=args.start_wait)
    print(f"Loaded {output} into {make_url(args.tango_host, args.device)}")
    return 0


if __name__ == "__main__":
    main()
