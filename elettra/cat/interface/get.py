#!/usr/bin/env python3

"""Read one element value from the Elettra 2.0 digital twin."""

import argparse

from interface import DEFAULT_DEVICE_URL, Interface


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "name",
        nargs="?",
        default="QF_S01.01/B2L",
        help="pySC control, bare element, or exact Tango attribute",
    )
    parser.add_argument("--device", default=DEFAULT_DEVICE_URL)
    args = parser.parse_args()

    interface = Interface(args.device)
    value = interface.get(args.name)
    print(f"{args.name} = {value:.16g}")


if __name__ == "__main__":
    main()
