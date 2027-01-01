"""`process` runs array processing in many bands; `Result` holds what comes out."""

import numba
import numpy as np
import pandas as pd
from obspy.core import AttribDict

from .bands import make_bands
from .data import array_centre, array_coordinates
from .families import find_families, median_direction
from .fk import form_beam, sliding_fk

# Slowness grids in s/km: half-width and step
GRIDS = {"infrasound": (3.6, 0.072), "seismic": (0.5, 0.01)}


def process(st, fmin=None, fmax=None, signal="infrasound", bands=None, windows=None,
            sstep=None, smax=None, threads=None):
    """Find the back azimuth, trace velocity and semblance in every band and time window.

    st : an array recording from `cardinal.download` or `cardinal.load`.
    fmin, fmax : frequency range in Hz, split into third-octave bands.
    signal : "infrasound" (trace velocities above about 0.2 km/s) or "seismic" (above about
        1.4 km/s). Sets the range of slownesses tried and the default window lengths.
    bands : a table from `make_bands` or `pmcc_bands`, to use instead of fmin and fmax.
    windows : (shortest, longest) time window in seconds, at fmax and fmin.
    sstep, smax : step and half-width of the slowness grid in s/km. At 0.34 km/s, the default
        step of 0.072 s/km is about 1.4 degrees in back azimuth.
    threads : processor cores to use (default: half of them).

    Returns a `Result`, with `.detections()` and `.plot()`.
    """
    if signal not in GRIDS:
        raise ValueError(f"signal must be 'infrasound' or 'seismic', not {signal!r}")
    if len(st) < 3:
        raise ValueError(f"array processing needs at least 3 elements, got {len(st)}")
    if bands is None:
        if fmin is None or fmax is None:
            raise ValueError("give a frequency range, such as fmin=0.1, fmax=9")
        bands = make_bands(fmin, fmax, windows=windows, signal=signal)
    elif fmin is not None or fmax is not None or windows is not None:
        raise ValueError("give either bands, or fmin, fmax and windows, not both")
    rate = st[0].stats.sampling_rate
    nyquist = rate / 2
    if bands["fmin"].max() >= nyquist:
        raise ValueError(f"the bands reach {bands['fmax'].max():.3g} Hz, but data sampled at "
                         f"{rate:g} Hz only go up to {nyquist:g} Hz")
    bands = bands.assign(fmax=bands["fmax"].clip(upper=nyquist))  # trim a band that runs over
    if len({tr.stats.npts for tr in st}) > 1:
        raise ValueError("elements have different lengths: read the data with cardinal.load")

    x, y = array_coordinates(st)
    data = np.array([tr.data for tr in st], float)
    grid_max, grid_step = GRIDS[signal]
    grid = dict(smax=smax or grid_max, sstep=sstep or grid_step)

    before = numba.get_num_threads()
    numba.set_num_threads(min(threads or max(1, before // 2), numba.config.NUMBA_NUM_THREADS))
    try:
        each = [sliding_fk(data, x, y, rate, b.fmin, b.fmax, b.win, b.step, **grid)
                for b in bands.itertuples()]
    finally:
        numba.set_num_threads(before)

    # Put every band on the time steps of the band with the most windows
    time = max((band[0] for band in each), key=len)
    nearest = [np.abs(time[:, None] - band[0]).argmin(axis=1) for band in each]
    baz, velocity, semblance = (np.array([band[k][i] for band, i in zip(each, nearest)])
                                for k in (1, 2, 3))
    return Result(st, bands.reset_index(drop=True), signal, time, baz, velocity, semblance)


class Result:
    """Array processing results. The arrays have shape (bands, times).

    st : the recording; bands : table of frequency bands; time : seconds after `start`;
    baz : back azimuth (degrees); velocity : trace velocity (km/s); semblance : 0 to 1.
    """

    def __init__(self, st, bands, signal, time, baz, velocity, semblance):
        self.st, self.bands, self.signal = st, bands, signal
        self.time, self.baz, self.velocity, self.semblance = time, baz, velocity, semblance
        self.start = st[0].stats.starttime

    def __repr__(self):
        return (f"<cardinal.Result: {len(self.st)} elements, {len(self.bands)} bands "
                f"({self.bands.fmin.min():.3g}-{self.bands.fmax.max():.3g} Hz), "
                f"{len(self.time)} time steps from {self.start}>")

    def families(self, **settings):
        """The detections table and the family number of every pixel (see `find_families`)."""
        return find_families(self.time, self.baz, self.velocity, self.semblance, self.bands,
                             **settings)

    def detections(self, **settings):
        """Table of detections, one row per arrival.

        Takes the settings of `find_families`; the ones to try first are min_semblance, core
        and min_pixels. Columns: start and end (UTC, centres of the first and last windows), fmin
        and fmax (Hz), baz and baz_std (degrees), velocity and velocity_std (km/s), semblance
        (largest) and pixels. baz and velocity are medians, so a few stray pixels hardly move
        them, but the standard deviations do feel them.
        """
        table, _ = self.families(**settings)
        for column in ("start", "end"):
            table[column] = pd.to_datetime(
                [(self.start + t).datetime for t in table[column]]).round("ms")
        return table

    def beam(self, detection=None, baz=None, velocity=None, **settings):
        """Line up the traces for one direction and average them, which brings out the signal.

        detection : row number in the table from `detections`. Give it the same settings as
            that table, since they change the numbering. The beam uses the baz and velocity
            in the table.
        baz, velocity : a direction (degrees) and trace velocity (km/s), instead of a detection.

        Returns an ObsPy Trace covering the whole recording, unfiltered apart from removing the
        mean, in the units of the data. Times are those at the array centre. Its stats.beam
        holds the baz and velocity used.
        """
        if detection is not None:
            if baz is not None or velocity is not None:
                raise ValueError("give either a detection, or baz and velocity, not both")
            table, labels = self.families(**settings)
            if detection not in table.index:
                raise ValueError(f"no detection {detection}: there are {len(table)}, "
                                 "numbered from 0")
            pixels = labels == detection
            baz, velocity = median_direction(self.baz[pixels], self.velocity[pixels])
        elif baz is None or velocity is None:
            raise ValueError("give a detection number, or both baz and velocity")
        elif settings:
            raise ValueError(f"unknown options: {', '.join(settings)}")
        data = np.array([tr.data for tr in self.st], float)
        data -= data.mean(axis=1, keepdims=True)
        trace = self.st[0].copy()
        trace.data = form_beam(data, *array_coordinates(self.st), trace.stats.sampling_rate,
                               baz, velocity)
        latitude, longitude = array_centre(self.st)
        trace.stats.station = "BEAM"
        trace.stats.pop("sac", None)
        trace.stats.coordinates = AttribDict(latitude=latitude, longitude=longitude)
        trace.stats.beam = AttribDict(baz=baz, velocity=velocity)
        return trace

    def plot(self, **options):
        """Plot waveform, back azimuth, velocity and semblance (see `cardinal.plotting.plot`)."""
        from .plotting import plot
        return plot(self, **options)
