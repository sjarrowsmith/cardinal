"""Grouping neighbouring pixels into detections (the Aggregator in Cardinal v1).

A pixel is one time window in one frequency band. Pixels with high semblance are linked when
they are close in time, frequency and back azimuth, and each large enough group is a detection.
Arrivals joined only by weaker pixels are then separated: if a group holds several strong cores,
each core becomes a detection, and the weaker pixels go to the core they are most closely linked to.
"""

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

COLUMNS = ["start", "end", "fmin", "fmax", "baz", "baz_std", "velocity", "velocity_std",
           "semblance", "pixels"]


def _circular_std(angles):
    """Standard deviation of angles in degrees, safe across north."""
    mean = np.abs(np.exp(1j * np.radians(angles)).mean())
    return np.degrees(np.sqrt(-2 * np.log(np.clip(mean, 1e-12, 1))))


def median_direction(baz, velocity):
    """Back azimuth and velocity of the median slowness, which stray values barely affect."""
    angle = np.radians(baz)
    east, north = np.median(np.sin(angle) / velocity), np.median(np.cos(angle) / velocity)
    return float(np.degrees(np.arctan2(east, north)) % 360), float(1 / np.hypot(east, north))


def _top_fraction(values, top):
    """Semblance exceeded by roughly the fraction `top` of values (smoothed by 0.01)."""
    x = np.linspace(0, 1, 1000)
    density = np.exp(-0.5 * ((x[:, None] - values) / 0.01) ** 2).sum(axis=1)
    density /= len(values) * 0.01 * np.sqrt(2 * np.pi)
    cdf = np.concatenate([[0], np.cumsum((density[1:] + density[:-1]) / 2 * np.diff(x))])
    return np.interp(1 - top, cdf, x)


def _groups(members, pairs, size, min_pixels):
    """Linked groups of more than min_pixels among the pixels listed in members."""
    chosen = np.zeros(size, bool)
    chosen[members] = True
    pairs = pairs[chosen[pairs].all(axis=1)]
    links = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(size, size))
    _, group = connected_components(links, directed=False)
    large = np.flatnonzero(np.bincount(group[members], minlength=size) > min_pixels)
    return [members[group[members] == g] for g in large]


def _separate(family, cores, links):
    """Share out the pixels of a family between its cores, by distance along the links."""
    distance = [dijkstra(links, directed=False, indices=core, min_only=True)[family]
                for core in cores]
    nearest = np.argmin(distance, axis=0)
    return [family[nearest == n] for n in range(len(cores))]


def find_families(time, baz, velocity, semblance, bands, min_semblance=0.6, core=0.8, top=None,
                  min_pixels=50, distance=2.0, sigma_time=2.0, sigma_freq=2.0, sigma_baz=5.0,
                  segment=3600.0):
    """Group coherent pixels into families.

    time : window times in seconds; baz, velocity, semblance : arrays (bands, times).
    bands : table from `make_bands`.
    min_semblance : pixels below this are ignored. Sets how far a detection extends.
    core : separate arrivals that each have a core of more than min_pixels above this semblance.
        A family with one such core, or none, is left whole. None never separates, as in v1.
    top : use instead of min_semblance to keep this fraction of the pixels in each band (such
        as 0.1 for the top 10%), worked out separately for every `segment` seconds of data.
    min_pixels : a family needs more pixels than this.
    distance, sigma_time, sigma_freq, sigma_baz : two pixels are linked if they are closer than
        `distance`, where time is measured in units of sigma_time windows, frequency in
        sigma_freq bands and back azimuth in sigma_baz degrees. Larger sigmas link more.

    Returns (table, labels). The table has one row per family, in order of start time, and
    labels has the shape of semblance: the row number of each pixel's family, or -1. baz and
    velocity are those of the family's median slowness; baz_std and velocity_std are the
    standard deviations of its pixels.
    """
    labels = np.full(semblance.shape, -1)
    since = time - time.min()
    if top is None:
        keep = semblance >= min_semblance
    else:
        if not 0 < top < 1:
            raise ValueError(f"top is a fraction between 0 and 1, got {top}")
        keep = np.zeros(semblance.shape, bool)
        number = (since // segment).astype(int)
        for n in np.unique(number):
            columns = number == n
            for band in range(len(semblance)):
                part = semblance[band, columns]
                keep[band, columns] = part >= _top_fraction(part, top)
    f, t = np.nonzero(keep & np.isfinite(baz))
    if len(f) == 0:
        return pd.DataFrame(columns=COLUMNS), labels

    # Back azimuth wraps round, so that 359 and 1 degrees are 2 degrees apart
    wrap = 360 / sigma_baz
    points = np.column_stack([f / sigma_freq, t / sigma_time, (baz[f, t] % 360) / sigma_baz])
    points[points[:, 2] >= wrap, 2] = 0
    pairs = cKDTree(points, boxsize=[0, 0, wrap]).query_pairs(distance, output_type="ndarray")
    families = _groups(np.arange(len(f)), pairs, len(f), min_pixels)
    if core is not None:
        gap = points[pairs[:, 0]] - points[pairs[:, 1]]
        gap[:, 2] = (gap[:, 2] + wrap / 2) % wrap - wrap / 2
        links = coo_matrix((np.linalg.norm(gap, axis=1) + 1e-9, pairs.T),
                           shape=(len(f), len(f))).tocsr()
        whole, families = families, []
        for family in whole:
            strong = family[semblance[f[family], t[family]] >= core]
            cores = _groups(strong, pairs, len(f), min_pixels)
            families += _separate(family, cores, links) if len(cores) > 1 else [family]

    rows = []
    for family in families:
        i, j = f[family], t[family]
        direction, speed = median_direction(baz[i, j], velocity[i, j])
        rows.append(([time[j].min(), time[j].max(), bands["fcenter"].values[i].min(),
                      bands["fcenter"].values[i].max(), direction, _circular_std(baz[i, j]), speed,
                      velocity[i, j].std(), semblance[i, j].max(), len(i)], (i, j)))
    rows.sort(key=lambda row: row[0][0])
    for n, (_, pixel) in enumerate(rows):
        labels[pixel] = n
    table = pd.DataFrame([row for row, _ in rows], columns=COLUMNS)
    return table.astype({"pixels": int}), labels
