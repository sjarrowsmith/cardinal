"""Sliding-window frequency-wavenumber (F-K) analysis.

In each time window, every slowness on a grid is tried in turn. The traces are lined up for
that slowness and summed, and the slowness that gives the strongest sum (the beam) gives the
back azimuth and trace velocity. Semblance is the power of the beam divided by the mean power
of the traces: 1 if they are identical once aligned, about 1/N if they have nothing in common.
"""

import numba
import numpy as np
from obspy.signal.invsim import cosine_taper


def form_beam(data, x, y, rate, baz, velocity):
    """Line up the traces for a wave from baz (degrees) at velocity (km/s), and average them.

    data : array (elements, samples); x, y : positions in km. Times in the beam are those at
    the array centre (x = y = 0).
    """
    east, north = -np.sin(np.radians(baz)) / velocity, -np.cos(np.radians(baz)) / velocity
    delay = np.asarray(x) * east + np.asarray(y) * north
    n = data.shape[1]
    n_fft = 2 ** int(np.ceil(np.log2(n + 2 * np.abs(delay).max() * rate + 1)))  # no wrap-around
    shift = np.exp(2j * np.pi * np.outer(delay, np.fft.rfftfreq(n_fft, 1 / rate)))
    return np.fft.irfft((np.fft.rfft(data, n_fft, axis=1) * shift).mean(axis=0), n_fft)[:n]


@numba.njit(parallel=True, cache=True, fastmath=True)
def _strongest_beam(spectra, f0, df, delays):
    """Power and grid index of the strongest beam in each window.

    spectra : (windows, elements, frequencies); delays : (elements, grid points), seconds.
    Phases are stepped from one frequency to the next, so there is no table of steering
    vectors to hold in memory.
    """
    n_windows, n_elements, n_freqs = spectra.shape
    n_grid = delays.shape[1]
    first = np.exp(2j * np.pi * f0 * delays)
    step = np.exp(2j * np.pi * df * delays)
    power = np.zeros(n_windows)
    index = np.zeros(n_windows, np.int64)
    for w in numba.prange(n_windows):
        best, best_index = -1.0, 0
        re = np.empty(n_freqs)
        im = np.empty(n_freqs)
        for g in range(n_grid):
            re[:] = 0.0
            im[:] = 0.0
            for e in range(n_elements):
                pr, pi = first[e, g].real, first[e, g].imag
                sr, si = step[e, g].real, step[e, g].imag
                for k in range(n_freqs):
                    ur, ui = spectra[w, e, k].real, spectra[w, e, k].imag
                    re[k] += ur * pr - ui * pi
                    im[k] += ur * pi + ui * pr
                    pr, pi = pr * sr - pi * si, pr * si + pi * sr
            total = 0.0
            for k in range(n_freqs):
                total += re[k] * re[k] + im[k] * im[k]
            if total > best:
                best, best_index = total, g
        power[w] = best
        index[w] = best_index
    return power, index


def sliding_fk(data, x, y, rate, fmin, fmax, window, step, smax=3.6, sstep=0.072,
               normalize=True):
    """F-K analysis of one frequency band in overlapping time windows.

    data : array of shape (elements, samples).
    x, y : element positions east and north, in km.
    rate : sampling rate in Hz.
    fmin, fmax : frequency band in Hz.
    window, step : window length and the time between windows, in seconds.
    smax, sstep : the slowness grid runs from -smax to smax in steps of sstep (s/km).
    normalize : give every trace the same peak amplitude within each window.

    Returns time (window centre, in seconds after the first sample), back azimuth (degrees),
    trace velocity (km/s) and semblance, one value per window. Where the strongest beam has
    zero slowness there is no direction, and back azimuth and velocity are NaN.
    """
    data = np.asarray(data, float)
    n_elements, n_samples = data.shape
    n_window = int(window * rate + 1e-6)
    n_step = max(1, int(step * rate + 1e-6))
    if n_window > n_samples:
        raise ValueError(f"the {window:.0f} s window for {fmin:.3g}-{fmax:.3g} Hz is longer "
                         f"than the data ({n_samples / rate:.0f} s): use more data, "
                         "shorter windows or a higher fmin")
    starts = np.arange(0, n_samples - n_window + 1, n_step)

    # Mean removal, 22% cosine taper, zero padding and choice of frequencies follow Cardinal v1
    # (and ObsPy), so that results can be compared
    n_fft = 2 ** int(np.ceil(np.log2(n_window)))
    df = rate / n_fft
    low = max(1, int(fmin / df + 0.5))
    high = min(n_fft // 2 - 1, int(fmax / df + 0.5))
    taper = cosine_taper(n_window, p=0.22)
    spectra = np.empty((len(starts), n_elements, high - low + 1), complex)
    for i, s in enumerate(starts):
        part = data[:, s:s + n_window]
        part = (part - part.mean(axis=1, keepdims=True)) * taper
        if normalize:
            peak = np.abs(part).max(axis=1, keepdims=True)
            part = part / np.where(peak > 0, peak, 1.0)
        spectra[i] = np.fft.rfft(part, n_fft, axis=1)[:, low:high + 1]

    half = int(round(smax / sstep))
    axis = np.arange(-half, half + 1) * sstep
    sx, sy = (grid.ravel() for grid in np.meshgrid(axis, axis))
    delays = np.outer(x, sx) + np.outer(y, sy)
    beam, index = _strongest_beam(spectra, low * df, df, delays)

    incoherent = n_elements * (np.abs(spectra) ** 2).sum(axis=(1, 2))
    semblance = np.divide(beam, incoherent, out=np.zeros(len(starts)), where=incoherent > 0)
    sx, sy = sx[index], sy[index]
    slowness = np.hypot(sx, sy)
    moving = slowness > sstep / 2
    velocity = np.divide(1.0, slowness, out=np.full(len(starts), np.nan), where=moving)
    baz = np.where(moving, np.degrees(np.arctan2(-sx, -sy)) % 360, np.nan)
    return (starts + n_window / 2) / rate, baz, velocity, semblance
