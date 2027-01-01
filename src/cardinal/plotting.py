"""Plots of array processing results."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from obspy.geodetics import gps2dist_azimuth
from scipy.ndimage import binary_closing

from .data import array_centre

VELOCITY_RANGE = {"infrasound": (0.25, 0.5), "seismic": (1.5, 8.0)}

# Outlines of detections, used in turn: colours that stand out from the colour maps
OUTLINES = ["#e6194b", "#000000", "#f58231", "#4363d8", "#f032e6", "#8b4513"]


def _edges(centres):
    middle = (centres[1:] + centres[:-1]) / 2
    return np.concatenate([[2 * centres[0] - middle[0]], middle, [2 * centres[-1] - middle[-1]]])


def _outline(labels, number, days, freqs):
    """Line segments round the pixels of one detection, bridging small gaps between them."""
    member = labels == number
    shape = np.pad(member, ((3, 3), (5, 5)))
    shape = binary_closing(shape, np.ones((3, 7)))[3:-3, 5:-5]
    shape = (shape | member) & ((labels == number) | (labels < 0))  # not over other detections
    padded = np.pad(shape, 1)
    f, t = np.nonzero(padded[1:, 1:-1] != padded[:-1, 1:-1])        # edges along time
    along = [((days[j], freqs[i]), (days[j + 1], freqs[i])) for i, j in zip(f, t)]
    f, t = np.nonzero(padded[1:-1, 1:] != padded[1:-1, :-1])        # edges along frequency
    return along + [((days[j], freqs[i]), (days[j], freqs[i + 1])) for i, j in zip(f, t)]


def plot(result, show_all=False, outline=True, source=None, bandpass=None, baz_range=None, velocity_range=None,
         units=None, title=None, filename=None, show=True, **settings):
    """Plot the waveform with back azimuth, velocity and semblance against time and frequency.

    show_all : by default only pixels that belong to a detection are drawn, and each detection
        is numbered to match its row in the table. True draws every pixel above min_semblance.
    outline : draw a line round each detection, in the colour of its number. Pieces with the
        same colour and number belong together.
    source : (latitude, longitude) of a known source. Its back azimuth is marked on the
        colour bar, and colours are centred on it.
    bandpass : (low, high) in Hz for the waveform. Default: the range processed.
    baz_range : (low, high) in degrees. May cross north, such as (330, 30).
    velocity_range : (low, high) in km/s.
    units : label for the waveform, such as "Pa".
    filename : save the figure here.
    show : False returns the figure without opening a window.
    Other settings are passed to `find_families`, as for `Result.detections`.

    Returns the Matplotlib figure.
    """
    table, labels = result.families(**settings)
    if show_all:
        visible = (result.semblance >= settings.get("min_semblance", 0.6)) & np.isfinite(result.baz)
    else:
        visible = labels >= 0

    expected = None
    if source is not None:
        expected = gps2dist_azimuth(*array_centre(result.st), *source)[1]
    if baz_range is None:
        baz_range = (0, 360) if expected is None else (expected - 45, expected + 45)
    low, high = baz_range
    if high <= low:
        high += 360
    full_circle = high - low >= 360
    if expected is not None:
        expected = low + (expected - low) % 360
    middle = (low + high) / 2
    baz = (result.baz - middle + 180) % 360 - 180 + middle

    edges = _edges(result.time)
    days = mdates.date2num(result.start.datetime) + edges / 86400
    freqs = np.append(result.bands.fmin, result.bands.fmax.iloc[-1])

    fig, axes = plt.subplots(4, 2, figsize=(10, 8.5), sharex="col", layout="constrained",
                             gridspec_kw=dict(width_ratios=[1, 0.02], height_ratios=[1, 1.3, 1.3, 1.3]))
    left, bars = axes[:, 0], axes[:, 1]
    bars[0].axis("off")

    trace = result.st[0].copy()
    if bandpass is None:
        bandpass = result.bands.fmin.min(), result.bands.fmax.max()
    trace.detrend("linear").taper(0.05)
    nyquist = trace.stats.sampling_rate / 2
    if bandpass[1] < 0.99 * nyquist:
        trace.filter("bandpass", freqmin=bandpass[0], freqmax=bandpass[1], zerophase=True)
    else:
        trace.filter("highpass", freq=bandpass[0], zerophase=True)
    left[0].plot(mdates.date2num(result.start.datetime) + trace.times() / 86400, trace.data,
                 color="k", lw=0.5)
    left[0].set_ylabel(units or trace.stats.get("units") or "Amplitude")
    left[0].text(0.005, 0.95, f"{trace.stats.station}, {bandpass[0]:.3g}-{bandpass[1]:.3g} Hz",
                 transform=left[0].transAxes, va="top", fontsize=9)

    panels = [
        (baz, "twilight" if full_circle else "viridis", (low, high), "Back azimuth (°)"),
        (result.velocity, "viridis", velocity_range or VELOCITY_RANGE[result.signal],
         "Trace velocity (km/s)"),
        (result.semblance, "magma_r", (0, 1), "Semblance"),
    ]
    for ax, bar, (values, colours, limits, label) in zip(left[1:], bars[1:], panels):
        # Values beyond the colour scale are grey, not the end colour
        colours = plt.get_cmap(colours).with_extremes(under="0.75", over="0.75")
        shown = np.where(visible, values, np.nan)
        image = ax.pcolormesh(days, freqs, shown, cmap=colours, vmin=limits[0], vmax=limits[1],
                              rasterized=True)
        ax.set_yscale("log")
        ax.set_ylabel("Frequency (Hz)")
        below, above = np.nanmin(shown, initial=limits[0]), np.nanmax(shown, initial=limits[1])
        fig.colorbar(image, cax=bar, label=label, extend={
            (True, True): "both", (True, False): "min", (False, True): "max"}.get(
            (below < limits[0], above > limits[1]), "neither"))
    ticks = [t for t in bars[1].get_yticks() if low <= t <= high]
    bars[1].set_yticks(ticks, [f"{t % 360 if t != 360 else 360:.0f}" for t in ticks])
    if expected is not None and low <= expected <= high:
        bars[1].axhline(expected, color="r", lw=2)

    for number, row in table.iterrows():
        colour = OUTLINES[number % len(OUTLINES)] if outline else "k"
        segments = _outline(labels, number, days, freqs) if outline else []
        for ax in left[1:]:
            ax.add_collection(LineCollection(segments, colors=colour, linewidths=1.3,
                                             capstyle="projecting"), autolim=False)
            # Number the detection above its first pixels
            first = np.flatnonzero((labels == number).any(axis=0))[0]
            top = np.flatnonzero((labels == number)[:, first:first + 8].any(axis=1))[-1]
            ax.annotate(str(number), (days[first], freqs[top + 1]), xytext=(0, 3),
                        textcoords="offset points", fontsize=11, fontweight="bold", color=colour)
    if table.empty and not show_all:
        left[2].text(0.5, 0.5, "No detections with these settings", ha="center", va="center",
                     transform=left[2].transAxes)

    left[0].set_xlim(days[0], days[-1])
    left[-1].xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=10))
    left[-1].xaxis.set_major_formatter(
        mdates.DateFormatter("%H:%M" if edges[-1] - edges[0] > 300 else "%H:%M:%S"))
    left[-1].set_xlabel(f"Time (UTC) on {result.start.strftime('%Y-%m-%d')}")
    if title:
        fig.suptitle(title)
    if filename:
        fig.savefig(filename, dpi=200)
    if show:
        plt.show()
    return fig
