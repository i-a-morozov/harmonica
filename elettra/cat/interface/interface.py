"""pySC-compatible Tango interface for the Elettra 2.0 CAT digital twin."""

from __future__ import annotations

import re
import time

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import tango


DEFAULT_DEVICE_URL = "tango://srv-tango-ctrl-01:20000/sr/sim/fast02-tbt"

ORBIT_X_ATTRIBUTE = "SR__DIAGNOSTICS__BPM__horpos_values"
ORBIT_Y_ATTRIBUTE = "SR__DIAGNOSTICS__BPM__verpos_values"
ORBIT_X_NAMES_ATTRIBUTE = "SR__DIAGNOSTICS__BPM__horpos_names"
ORBIT_Y_NAMES_ATTRIBUTE = "SR__DIAGNOSTICS__BPM__verpos_names"

COMPONENT = re.compile(r"^(.+)/([AB])(\d+)(L?)$", re.IGNORECASE)


class Interface:
    """Connect pySC controls to one full CAT simulator instance.

    A pySC control name has the form ``ELEMENT/COMPONENT``, for example
    ``QF_S01.01/B2L`` or ``CH_S01.01/B1L``.  Components ending in ``L`` are
    integrated.  Normal and skew components are read from ``PolynomB`` and
    ``PolynomA`` respectively.  For AT corrector elements, ``B1L`` and
    ``A1L`` are converted to and from ``KickAngle`` using the pyAT sign
    convention.

    A bare element name uses the CAT dynamic ``strength`` or ``kick``
    attribute.  An exact Tango attribute name can also be supplied.
    """

    def __init__(
        self,
        device_url: str = DEFAULT_DEVICE_URL,
        *,
        timeout: int = 30_000,
        wait_after_set: float = 0.1,
        orbit_wait_time: float = 0.05,
        device: Any | None = None,
    ) -> None:
        self.device_url = device_url
        self.wait_after_set = wait_after_set
        self.orbit_wait_time = orbit_wait_time
        self.device = device if device is not None else tango.DeviceProxy(device_url)
        self.device.set_timeout_millis(timeout)
        self.device.ping()

        attributes = self.device.get_attribute_list()
        self._attributes = {name.lower(): name for name in attributes}
        self._indices: dict[str, int] = {}

    def get_ref_orbit(self) -> tuple[np.ndarray, np.ndarray]:
        """Return a zero reference orbit in metres."""
        x, y = self.get_orbit()
        return np.zeros_like(x), np.zeros_like(y)

    def get_orbit(self) -> tuple[np.ndarray, np.ndarray]:
        """Return horizontal and vertical closed orbit arrays in metres."""
        if self.orbit_wait_time:
            time.sleep(self.orbit_wait_time)
        x = self.device.read_attribute(ORBIT_X_ATTRIBUTE).value
        y = self.device.read_attribute(ORBIT_Y_ATTRIBUTE).value
        return np.asarray(x, dtype=float), np.asarray(y, dtype=float)

    def get_bpm_names(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the horizontal and vertical BPM names in orbit order."""
        x = self.device.read_attribute(ORBIT_X_NAMES_ATTRIBUTE).value
        y = self.device.read_attribute(ORBIT_Y_NAMES_ATTRIBUTE).value
        return np.asarray(x, dtype=str), np.asarray(y, dtype=str)

    def get_rf_main_frequency(self) -> float:
        """Return the main RF frequency in Hz."""
        return float(self.device.read_attribute("frequency").value)

    def set_rf_main_frequency(self, frequency: float) -> None:
        """Set the main RF frequency in Hz."""
        self.device.write_attribute("frequency", float(frequency))
        self._wait()

    def get(self, name: str) -> float:
        """Return one pySC component, CAT knob, or scalar element field."""
        component = self._component(name)
        if component is not None:
            return self._get_component(*component)

        element_field = self._element_field(name)
        if element_field is not None:
            value = self.get_field(*element_field)
            if value.size != 1:
                raise ValueError(
                    f"{name!r} is not scalar; use get_field() to read the array"
                )
            return float(value.flat[0])

        attribute = self._attribute(name)
        value = np.asarray(self.device.read_attribute(attribute).value)
        if value.size != 1:
            raise ValueError(f"Tango attribute {attribute!r} is not scalar")
        return float(value.flat[0])

    def set(self, name: str, value: float) -> None:
        """Set one pySC component, CAT knob, or scalar element field."""
        self._set(name, value)
        self._wait()

    def get_many(self, names: Sequence[str]) -> dict[str, float]:
        """Return values keyed by the requested control names."""
        return {name: self.get(name) for name in names}

    def set_many(self, data: Mapping[str, float]) -> None:
        """Set several controls and wait once after all writes."""
        for name, value in data.items():
            self._set(name, value)
        self._wait()

    def get_field(self, element: str, field: str) -> np.ndarray:
        """Return an arbitrary numeric AT element field as a two-dimensional array."""
        index = self._element_index(element)
        result = self.device.command_inout(
            "GetElemField", ([float(index)], [field])
        )
        return self._decode_field(result, element, field)

    def set_field(self, element: str, field: str, value: Any) -> None:
        """Set an arbitrary numeric AT element field and wait for CAT to update."""
        self._set_field(element, field, value)
        self._wait()

    def _set(self, name: str, value: float) -> None:
        component = self._component(name)
        if component is not None:
            self._set_component(*component, float(value))
            return

        element_field = self._element_field(name)
        if element_field is not None:
            self._set_field(*element_field, float(value))
            return

        self.device.write_attribute(self._attribute(name), float(value))

    def _get_component(
        self, element: str, family: str, order: int, integrated: bool
    ) -> float:
        length = float(self.get_field(element, "Length").flat[0])

        if order == 0:
            try:
                kick = self.get_field(element, "KickAngle").reshape(-1)
            except Exception:
                kick = None
            if kick is not None:
                value = float(kick[1] if family == "A" else -kick[0])
                if integrated:
                    return value
                if length == 0.0:
                    raise ValueError(
                        f"{element} is a zero-length corrector; use {family}1L"
                    )
                return value / length

        polynomial = self.get_field(element, f"Polynom{family}").reshape(-1)
        if order >= polynomial.size:
            raise ValueError(
                f"{element} Polynom{family} has {polynomial.size} component(s); "
                f"cannot read {family}{order + 1}"
            )
        value = float(polynomial[order])
        return value * length if integrated and length != 0.0 else value

    def _set_component(
        self, element: str, family: str, order: int, integrated: bool, value: float
    ) -> None:
        length = float(self.get_field(element, "Length").flat[0])

        if order == 0:
            try:
                kick = self.get_field(element, "KickAngle").reshape(-1)
            except Exception:
                kick = None
            if kick is not None:
                if not integrated:
                    if length == 0.0:
                        raise ValueError(
                            f"{element} is a zero-length corrector; use {family}1L"
                        )
                    value *= length
                kick[1 if family == "A" else 0] = value if family == "A" else -value
                self._set_field(element, "KickAngle", kick)
                return

        polynomial = self.get_field(element, f"Polynom{family}").reshape(-1)
        if order >= polynomial.size:
            polynomial = np.pad(polynomial, (0, order + 1 - polynomial.size))
        if integrated and length != 0.0:
            value /= length
        polynomial[order] = value
        self._set_field(element, f"Polynom{family}", polynomial)

    def _set_field(self, element: str, field: str, value: Any) -> None:
        index = self._element_index(element)
        array = np.asarray(value, dtype=float)
        if array.ndim == 0:
            array = array.reshape(1, 1)
        elif array.ndim == 1:
            array = array.reshape(1, -1)
        elif array.ndim != 2:
            raise ValueError("CAT element fields must be scalar, vector, or matrix")

        rows, columns = array.shape
        payload = [float(index), float(rows), float(columns), *array.reshape(-1)]
        self.device.command_inout("SetElemField", (payload, [field]))

    def _element_index(self, element: str) -> int:
        element = str(element).strip()
        if element.lstrip("+-").isdigit():
            return int(element)

        key = element.upper()
        if key not in self._indices:
            result = self.device.command_inout("GetElemIndex", [key])
            indices = np.asarray(result[0], dtype=int).reshape(-1)
            if indices.size != 1:
                raise ValueError(
                    f"element {element!r} matched {indices.size} lattice elements"
                )
            self._indices[key] = int(indices[0])
        return self._indices[key]

    def _attribute(self, name: str) -> str:
        name = str(name).strip()
        exact = self._attributes.get(name.lower())
        if exact is not None:
            return exact

        element = name.upper()
        candidates = [
            f"SR__MAGNET__{element}__strength",
            f"SR__MAGNET__{element}__kick",
        ]
        matches = [self._attributes[item.lower()] for item in candidates
                   if item.lower() in self._attributes]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(
                f"element {name!r} has more than one CAT knob; use an exact "
                "Tango attribute name"
            )
        raise KeyError(
            f"no writable CAT knob found for {name!r}; use a pySC component "
            "such as 'QF_S01.01/B2L' or an exact Tango attribute name"
        )

    @staticmethod
    def _component(name: str) -> tuple[str, str, int, bool] | None:
        match = COMPONENT.fullmatch(str(name).strip())
        if match is None:
            return None
        element, family, number, integrated = match.groups()
        number = int(number)
        if number < 1:
            raise ValueError(f"invalid pySC component in {name!r}")
        return element, family.upper(), number - 1, bool(integrated)

    @staticmethod
    def _element_field(name: str) -> tuple[str, str] | None:
        name = str(name).strip()
        if name.count("/") != 1:
            return None
        element, field = name.split("/", 1)
        if not element or not field:
            return None
        return element, field

    @staticmethod
    def _decode_field(
        result: Any, element: str, field: str
    ) -> np.ndarray:
        values = np.asarray(result, dtype=float).reshape(-1)
        if values.size < 2:
            raise RuntimeError(f"invalid {element}/{field} response from CAT")
        rows, columns = int(values[0]), int(values[1])
        if rows < 1 or columns < 1 or values.size != rows * columns + 2:
            raise RuntimeError(f"invalid {element}/{field} dimensions from CAT")
        return values[2:].reshape(rows, columns)

    def _wait(self) -> None:
        if self.wait_after_set:
            time.sleep(self.wait_after_set)
