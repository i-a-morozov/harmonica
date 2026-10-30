#!/usr/bin/env python3

"""Set one element value on the Elettra 2.0 digital twin."""

import argparse

from interface import DEFAULT_DEVICE_URL, Interface


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "name",
        help="pySC control, bare element, or exact Tango attribute",
    )
    parser.add_argument("value", type=float)
    parser.add_argument("--device", default=DEFAULT_DEVICE_URL)
    args = parser.parse_args()

    interface = Interface(args.device)
    before = interface.get(args.name)
    interface.set(args.name, args.value)
    after = interface.get(args.name)

    print(f"{args.name}: {before:.16g} -> {after:.16g}")


if __name__ == "__main__":
    main()
