"""
TbT data from the DT

"""

from __future__ import annotations

import sys

from pathlib import Path

import pandas as pd
import streamlit as st

from configuration import AppConfig, WidgetDefaults, load_app_config

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "script"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from load import (
    LOCAL_TANGO_URL,
    MAX_TURNS,
    SOURCE_URL,
    EpicsDestination,
    TangoDestination,
    load_tbt
)


def main() -> None:
    st.set_page_config(page_title="Load", layout="wide")

    st.title("Load TbT from the digital twin")

    st.caption(
        "Acquire one synchronized x/y snapshot from the Elettra 2.0 twin and "
        "copy it into the running local Tango or EPICS control system."
    )

    try:
        app_config: AppConfig = load_app_config("load")
    except Exception as exception:
        st.error(str(exception))
        return

    ui = WidgetDefaults(app_config.script)

    st.sidebar.header("Controls")

    with st.sidebar.form("load_form", enter_to_submit=False):
        count = ui.number_input(
            "Count", min_value=1, max_value=MAX_TURNS, value=1024, step=1,
            help="Number of common turns copied for every BPM.",
        )

        target = ui.radio(
            "Destination",
            options=["tango", "epics"],
            index=0,
            horizontal=True,
        )

        with st.expander("Connection", expanded=False):
            source_url = ui.text_input("Source URL", value=SOURCE_URL)

            workers = ui.number_input(
                "Workers", min_value=1, max_value=64, value=16, step=1,
            )

            scale = ui.number_input(
                "Position scale",
                min_value=1.0e-15,
                value=1.0e-9,
                format="%.3e",
                help="Converts the twin integer position samples to metres.",
            )

            if target == "tango":
                tango_url = ui.text_input(
                    "Local Tango URL", value=LOCAL_TANGO_URL,
                )
                prefix = app_config.global_.prefix
            else:
                prefix = ui.text_input(
                    "EPICS prefix", value=app_config.global_.prefix,
                )
                tango_url = LOCAL_TANGO_URL

        submitted = st.form_submit_button("Load snapshot", type="primary")

    if not submitted:
        return

    progress = st.progress(0.0, text="Reading synchronized twin buffers…")

    def update(index: int, total: int, name: str) -> None:
        progress.progress(index / total, text=f"Writing {name} ({index}/{total})")

    try:
        if target == "tango":
            if "{device}" not in tango_url:
                raise ValueError("Local Tango URL must contain {device}")
            destination = TangoDestination(tango_url)
        else:
            destination = EpicsDestination(prefix)

        result = load_tbt(
            destination,
            count=int(count),
            workers=int(workers),
            scale=float(scale),
            source_url=source_url,
            progress=update,
        )

    except Exception as exception:  # depends on the external twin and fake CS
        progress.empty()
        st.error(str(exception))
        return

    progress.progress(1.0, text="Snapshot loaded")

    st.success(
        f"Loaded {len(result.loaded)} BPMs × {int(count)} turns into "
        f"{target.upper()} (counters {result.counter_start}–{result.counter_end})."
    )

    if result.skipped:
        st.warning(f"Skipped {len(result.skipped)} BPMs.")

        st.dataframe(
            pd.DataFrame(result.skipped, columns=["Twin BPM", "Error"]),
            use_container_width=True,
            hide_index=True,
        )


if __name__ == "__main__":
    main()

