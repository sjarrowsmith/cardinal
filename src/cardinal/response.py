"""Array response: how well an array can tell directions and velocities apart."""

import numpy as np

from .data import array_coordinates
from .result import GRIDS


def array_response(st, fmin, fmax=None, smax=None, points=201):
    """Response of an array to a wave from directly below, averaged from fmin to fmax.

    For any other wave the pattern is the same, moved to the slowness of that wave. A narrow
    central peak means directions are well resolved; other peaks near 1 are directions that
    could be mistaken for the true one.

    Returns the slowness axis (s/km, the same east and north) and the response, 0 to 1, with
    shape (north, east).
    """
    x, y = array_coordinates(st)
    axis = np.linspace(-1, 1, points) * (smax or GRIDS["infrasound"][0])
    delay = (x[:, None, None] * axis[None, None, :] + y[:, None, None] * axis[None, :, None])
    freqs = [fmin] if fmax is None else np.linspace(fmin, fmax, 30)
    power = [np.abs(np.exp(2j * np.pi * f * delay).mean(axis=0)) ** 2 for f in freqs]
    return axis, np.mean(power, axis=0)


def plot_array_response(st, fmin, fmax=None, signal="infrasound", smax=None, filename=None,
                        show=True):
    """Plot the layout of an array beside its response (see `array_response`).

    The dashed circle marks the slowness of sound in air (0.34 km/s), or of a 4 km/s seismic
    wave. Returns the Matplotlib figure.
    """
    import matplotlib.pyplot as plt

    x, y = array_coordinates(st)
    axis, response = array_response(st, fmin, fmax, smax or GRIDS[signal][0])
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    left.plot(x, y, "k^", ms=8)
    for tr, a, b in zip(st, x, y):
        left.annotate(tr.stats.station, (a, b), xytext=(5, 5), textcoords="offset points",
                      fontsize=9)
    left.set(xlabel="East (km)", ylabel="North (km)", aspect="equal")
    left.margins(0.2)
    image = right.pcolormesh(axis, axis, response, cmap="magma_r", vmin=0, vmax=1, rasterized=True)
    velocity = 0.34 if signal == "infrasound" else 4.0
    angle = np.linspace(0, 2 * np.pi, 200)
    right.plot(np.cos(angle) / velocity, np.sin(angle) / velocity, "--", color="0.4", lw=1)
    band = f"{fmin:g} Hz" if fmax is None else f"{fmin:g}-{fmax:g} Hz"
    right.set(xlabel="Slowness east (s/km)", ylabel="Slowness north (s/km)", aspect="equal",
              title=f"{band} (circle: {velocity:g} km/s)")
    fig.colorbar(image, ax=right, label="Response")
    if filename:
        fig.savefig(filename, dpi=200)
    if show:
        plt.show()
    return fig
