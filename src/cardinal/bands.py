"""Frequency bands, each with its own time window (the Segmentor in Cardinal v1)."""

import numpy as np
import pandas as pd

# Width of one band: fmax / fmin
RATIOS = {"third_octave": 2 ** (1 / 3), "octave": 2.0, "decade": 10.0}

# Default window lengths, window = a + b / frequency, in seconds. Infrasound follows the
# PMCC settings of Matoza et al. (2013); seismic is the Cardinal v1 example for Pinon Flat.
WINDOW_RULE = {"infrasound": (29.5, 2.15), "seismic": (4.5, 9.5)}


def make_bands(fmin, fmax, windows=None, kind="third_octave", signal="infrasound", overlap=0.9):
    """Split fmin to fmax into bands, with longer windows at lower frequencies.

    fmin, fmax : frequency range in Hz. Only whole bands are made, so the last one may
        stop short of fmax.
    windows : (shortest, longest) window in seconds, used at fmax and fmin. By default
        they are chosen for the type of signal.
    kind : "third_octave", "octave" or "decade".
    signal : "infrasound" or "seismic". Only sets the default windows.
    overlap : fraction by which successive windows overlap.

    Returns a table with columns band, fmin, fcenter, fmax, win and step.
    """
    if kind not in RATIOS:
        raise ValueError(f"kind must be one of {', '.join(RATIOS)}, not {kind!r}")
    if signal not in WINDOW_RULE:
        raise ValueError(f"signal must be 'infrasound' or 'seismic', not {signal!r}")
    if not 0 < fmin < fmax:
        raise ValueError(f"need 0 < fmin < fmax, got fmin={fmin}, fmax={fmax}")
    if not 0 <= overlap < 1:
        raise ValueError(f"overlap must be at least 0 and less than 1, got {overlap}")

    if windows is None:
        a, b = WINDOW_RULE[signal]
    else:
        short, long = windows
        if not 0 < short <= long:
            raise ValueError(f"windows must be (shortest, longest) in seconds, got {windows}")
        b = (long - short) / (1 / fmin - 1 / fmax)
        a = short - b / fmax

    ratio = RATIOS[kind]
    n = int(np.floor(np.log(fmax / fmin) / np.log(ratio) + 1e-9))
    if n < 1:
        raise ValueError(f"{fmin} to {fmax} Hz is narrower than one {kind} band")
    edges = fmin * ratio ** np.arange(n + 1)
    centre = (edges[:-1] + edges[1:]) / 2
    win = a + b / centre
    return pd.DataFrame({"band": np.arange(1, n + 1), "fmin": edges[:-1], "fcenter": centre,
                         "fmax": edges[1:], "win": win, "step": win * (1 - overlap)})


def pmcc_bands():
    """The 15 PMCC bands (0.01 to 5 Hz) and windows of Matoza et al. (2013)."""
    fmin = [0.0100, 0.0151, 0.0229, 0.0347, 0.0524, 0.0794, 0.1201, 0.1818, 0.2751,
            0.4163, 0.6300, 0.9533, 1.4427, 2.1833, 3.3040]
    centre = [0.0126, 0.0190, 0.0288, 0.0436, 0.0659, 0.0997, 0.1509, 0.2284, 0.3457,
              0.5231, 0.7916, 1.1980, 1.8130, 2.7436, 4.1520]
    win = np.array([200.0000, 142.1606, 103.9404, 78.6846, 61.9956, 50.9676, 43.6803, 38.8648,
                    35.6828, 33.5801, 32.1907, 31.2725, 30.6658, 30.2649, 30.0000])
    return pd.DataFrame({"band": np.arange(1, 16), "fmin": fmin, "fcenter": centre,
                         "fmax": fmin[1:] + [5.0], "win": win, "step": win / 10})
