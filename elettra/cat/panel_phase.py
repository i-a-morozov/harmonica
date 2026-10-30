#!/usr/bin/env python3
"""
panel_phase.py -- betatron phase round the ring, model against measurement.

Six panels, two rows (horizontal, vertical) by three columns:

    model only        what the lattice says the phase does
    measured only     the same thing, out of the turn-by-turn data
    the two together  red is the model, blue the pickups

The line is straight because betatron phase accumulates round the ring at a
rate set by the tune. Any departure from straight is a place where the machine
is not doing what the model thinks -- which is the reason to look at it.

The measurement needs one thing said out loud: an FFT gives phase MODULO 360,
one number per pickup, going nowhere. What rises is the SUM of the advances
between consecutive pickups, so the blue curve is built by accumulating those
differences. That is also why all the pickups have to be read over the SAME
TURNS: two pickups read a few milliseconds apart give two good tunes and two
meaningless phases, because nobody knows how many turns happened in between.

Refreshes in a loop. Ctrl-C, or close the window, to stop.
"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tango
import matplotlib
# Do not steal the focus on every refresh. A panel that jumps to the front
# every five seconds is a panel nobody leaves running.
matplotlib.rcParams["figure.raise_window"] = False
import matplotlib.pyplot as plt

TURNS  = 16384
PERIOD = 5.0          # seconds between refreshes
POOL   = "pool=sr/diagnostics/ebpm/tcbuf_base"
RIG    = "tango://192.168.190.66:20002/"
SIM    = "tango://srv-tango-ctrl-01:20000/sr/sim/fast02-tbt"

PLANES = [("HorPosTbt", "SR__MUFIT__BPM_S__mux", "horizontal"),
          ("VerPosTbt", "SR__MUFIT__BPM_S__muy", "vertical")]

BPMS = ["sr/diagnostics/rtbpm_s%02d.%02d" % (s, b)
        for s in range(1, 13) for b in range(1, 15)]


def read_turns(bpm, plane, first, last):
    dev = tango.DeviceProxy(RIG + bpm)
    dev.set_timeout_millis(60000)
    return np.asarray(dev.GetSamplesI32(
        ["target=tcbuf", POOL, "attr0=%s/%s" % (bpm, plane),
         "mode=counter_range",
         "counter_start=%d" % first, "counter_end=%d" % last]), dtype=float)


def measure(plane):
    """Cumulative phase of every pickup, all read over one common turn range."""
    dev0 = tango.DeviceProxy(RIG + BPMS[0])
    dev0.set_timeout_millis(30000)
    newest = int(dev0.GetSamplesF64(
        ["target=tcbuf", POOL, "attr0=%s/%s@counter" % (BPMS[0], plane),
         "mode=last_n", "n=1"])[0])
    first, last = newest - TURNS + 1, newest

    with ThreadPoolExecutor(max_workers=16) as pool:
        raw = list(pool.map(lambda b: read_turns(b, plane, first, last), BPMS))

    sig, kept = [], []
    for bpm, x in zip(BPMS, raw):
        if x.size == TURNS:
            sig.append(x - x.mean())
            kept.append(bpm)
    if len(kept) < 3:
        return kept, 0.0, np.zeros(len(kept))

    spectra = np.fft.rfft(np.array(sig) * np.hanning(TURNS), axis=1)
    freqs = np.fft.rfftfreq(TURNS, d=1.0)
    band = (freqs > 0.05) & (freqs < 0.45)
    k = int(np.argmax(np.where(band, np.abs(spectra).sum(axis=0), 0.0)))

    # One bin for every pickup, never one bin each: two pickups landing on
    # neighbouring bins would differ in phase mostly by arithmetic.
    wrapped = np.degrees(np.angle(spectra[:, k]))

    # An FFT phase goes nowhere -- it is modulo 360. What rises round the ring
    # is the running total of the advances between consecutive pickups.
    steps = np.diff(wrapped) % 360.0
    cumulative = np.concatenate([[0.0], np.cumsum(steps)])
    return kept, freqs[k], cumulative


sim = tango.DeviceProxy(SIM)
sim.set_timeout_millis(30000)
names = [str(n) for n in sim.read_attribute("SR__MUFIT__BPM_S__mux_names").value]

plt.ion()
fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
fig.canvas.manager.set_window_title("betatron phase: model against the pickups")

try:
    while plt.fignum_exists(fig.number):
        for row, (plane, mu_attr, label) in enumerate(PLANES):
            kept, tune, meas = measure(plane)
            mu = dict(zip(names, np.atleast_1d(sim.read_attribute(mu_attr).value)))

            pairs = [(b, "BPM_" + b.split("rtbpm_")[-1].upper()) for b in kept]
            pairs = [(b, m) for b, m in pairs if m in mu]
            idx = [kept.index(b) for b, _ in pairs]

            model = np.degrees(np.array([mu[m] for _, m in pairs]))
            model -= model[0]
            meas = meas[idx] - meas[idx[0]]

            # Both sides sample the same lattice, so a constant sense
            # difference is a convention, not a disagreement.
            if np.sum(model * meas) < 0:
                meas = -meas

            x = np.arange(len(pairs))
            for col, (what, title) in enumerate(
                    [("model", "model only"), ("meas", "measured only"),
                     ("both", "the two together")]):
                ax = axes[row][col]
                ax.clear()
                if what in ("model", "both"):
                    ax.plot(x, model / 360.0, color="tab:red", lw=1.4,
                            label="model")
                if what in ("meas", "both"):
                    ax.plot(x, meas / 360.0, color="tab:blue", lw=1.0,
                            label="pickups")
                ax.set_title("%s -- %s" % (label, title))
                ax.set_xlabel("pickup, ring order")
                ax.set_ylabel("phase [turns of 2*pi]")
                ax.grid(alpha=0.3)
                if what == "both":
                    ax.legend(loc="upper left")

            resid = meas - model
            axes[row][2].set_title("%s -- together, rms difference %.3f deg"
                                   % (label, resid.std()))
            print("%-11s tune %.6f   %d pickups   rms model-measured %.3f deg"
                  % (label, tune, len(pairs), resid.std()))

        fig.suptitle("betatron phase round the ring, %d turns  --  "
                     "red: model    blue: measured from the BPM spectra" % TURNS)
        fig.tight_layout()
        fig.canvas.draw_idle()
        # start_event_loop rather than plt.pause: pause re-activates the
        # window, which raises it above whatever you were reading.
        fig.canvas.flush_events()
        fig.canvas.start_event_loop(PERIOD)
except KeyboardInterrupt:
    print("stopped")
