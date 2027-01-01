"""Run with: pytest"""

from pathlib import Path

import numpy as np
import obspy
import pytest
from obspy import UTCDateTime
from obspy.core import AttribDict

import cardinal
from cardinal.data import array_coordinates

HERE = Path(__file__).parent
BOLIDES = HERE.parent / "examples" / "data"
V1 = {  # site file and the time range processed with v1
    "I57US": ("is57.site", "2016-06-02T11:14:59", "2016-06-02T11:44:59"),
    "I53US": ("is53.site", "2015-02-26T22:20:00", "2015-02-26T22:40:00"),
}


def plane_wave(baz, velocity, band=(0.5, 2.0), noise=0.1, seconds=200, rate=20.0):
    """A noise burst from 80 to 120 s crossing a 2 km array from a known direction."""
    rng = np.random.default_rng(0)
    lat = 40 + np.array([0, 0.009, -0.006, -0.004, 0.003])
    lon = -110 + np.array([0, 0.002, 0.010, -0.009, 0.004])
    st = obspy.Stream()
    for i in range(5):
        tr = obspy.Trace(np.zeros(int(seconds * rate)))
        tr.stats.update(dict(station=f"E{i}", sampling_rate=rate, channel="BDF",
                             starttime=UTCDateTime("2020-01-01")))
        tr.stats.coordinates = AttribDict(latitude=lat[i], longitude=lon[i])
        st.append(tr)
    x, y = array_coordinates(st)
    delay = -(x * np.sin(np.radians(baz)) + y * np.cos(np.radians(baz))) / velocity
    f = np.linspace(*band, 60)
    phase, t = rng.uniform(0, 2 * np.pi, 60), st[0].times()
    for tr, d in zip(st, delay):
        wave = np.cos(2 * np.pi * np.outer(t - d, f) + phase).sum(axis=1) / 8
        tr.data = wave * (np.abs(t - d - 100) < 20) + noise * rng.standard_normal(len(t))
    return st


def v1_reference(name):
    ref = dict(np.load(HERE / "data" / f"{name}_v1.npz"))
    still = ref["V"] > 1e6  # v1 gave zero slowness a huge velocity; v2 uses NaN
    ref["B"][still] = ref["V"][still] = np.nan
    return ref


@pytest.mark.parametrize("baz, velocity", [(0, 0.34), (77, 0.34), (200, 0.45), (359, 0.34)])
def test_plane_wave_is_recovered(baz, velocity):
    result = cardinal.process(plane_wave(baz, velocity), fmin=0.5, fmax=2)
    table = result.detections(min_pixels=20)
    assert len(table) == 1
    assert abs((table.baz[0] - baz + 180) % 360 - 180) < 2
    assert abs(table.velocity[0] - velocity) < 0.02
    assert result.start + 60 < UTCDateTime(table.start[0]) < UTCDateTime(table.end[0]) < result.start + 140


def test_seismic_plane_wave():
    result = cardinal.process(plane_wave(77, 4.0, band=(3, 8)), fmin=3, fmax=8, signal="seismic")
    table = result.detections(min_pixels=20)
    assert len(table) == 1
    assert abs(table.baz[0] - 77) < 5 and abs(table.velocity[0] - 4) < 0.4


def test_beam_recovers_the_wave():
    clean, noisy = plane_wave(77, 0.34, noise=0), plane_wave(77, 0.34, noise=0.5)
    x, y = array_coordinates(clean)
    centre = plane_wave(77, 0.34, noise=0)[0]       # same wave, moved from element 0
    truth = cardinal.fk.form_beam(centre.data[None], x[:1], y[:1], 20.0, 77, 0.34)
    result = cardinal.process(noisy, fmin=0.5, fmax=2)
    beam = result.beam(0, min_pixels=20)
    assert abs(beam.stats.beam.baz - 77) < 2 and abs(beam.stats.beam.velocity - 0.34) < 0.01
    same = result.beam(baz=77, velocity=0.34).data
    middle = slice(1700, 2300)
    assert np.std((same - truth)[middle]) < 0.5 / np.sqrt(5) * 1.15     # noise falls by sqrt(N)
    assert 0.9 < np.dot(same[middle], truth[middle]) / np.dot(truth[middle], truth[middle]) < 1.1
    with pytest.raises(ValueError, match="no detection 9"):
        result.beam(9)
    with pytest.raises(ValueError, match="both baz and velocity"):
        result.beam(baz=77)


def test_array_response(tmp_path):
    st = plane_wave(0, 0.34)
    axis, response = cardinal.array_response(st, 1.0)
    assert response[100, 100] == pytest.approx(1) and response.max() <= 1 + 1e-9
    assert np.allclose(response, response[::-1, ::-1])
    _, low = cardinal.array_response(st, 0.1)
    assert (low > 0.5).sum() > (response > 0.5).sum()      # wider peak at low frequency
    import matplotlib
    matplotlib.use("Agg")
    cardinal.plot_array_response(st, 0.5, 2, show=False, filename=tmp_path / "r.png")
    assert (tmp_path / "r.png").exists()


def test_noise_gives_no_detections():
    st = plane_wave(0, 0.34)
    for tr in st:
        tr.data = np.random.default_rng(int(tr.stats.station[1])).standard_normal(len(tr.data))
    assert cardinal.process(st, fmin=0.5, fmax=4).detections().empty


def test_dead_element_and_silence():
    st = plane_wave(77, 0.34)
    st[2].data[:] = 0
    result = cardinal.process(st, fmin=0.5, fmax=2)
    assert np.isfinite(result.semblance).all()
    for tr in st:
        tr.data[:] = 0
    assert (cardinal.process(st, fmin=0.5, fmax=2).semblance == 0).all()


@pytest.mark.parametrize("name", V1)
def test_bands_match_v1(name):
    bands = cardinal.make_bands(0.02, 11, windows=(30, 335.4)).values
    v1 = v1_reference(name)["bands"]
    v1[-1, 3] = bands[-1, 3]  # v1 notebooks rounded the last edge to Nyquist by hand
    assert np.allclose(bands, v1)


@pytest.mark.parametrize("name", V1)
def test_fk_matches_v1(name):
    ref = v1_reference(name)
    site, start, end = V1[name]
    st = cardinal.load(BOLIDES / name / f"{name}.mseed", BOLIDES / name / site, channel="BDF",
                       start=UTCDateTime(start) + 1, end=end)  # v1 skips the first second
    result = cardinal.process(st, bands=cardinal.make_bands(0.02, 11, windows=(30, 335.4)),
                              sstep=0.18)
    assert result.semblance.shape == ref["S"].shape
    assert np.median(np.abs(result.semblance - ref["S"])) < 0.001
    coherent = (ref["S"] > 0.6) & np.isfinite(result.baz) & np.isfinite(ref["B"])
    difference = np.abs((result.baz - ref["B"] + 180) % 360 - 180)[coherent]
    assert (difference < 1).mean() > 0.97


@pytest.mark.parametrize("v1_name, settings", [
    ("det_default", dict(core=None)),
    ("det_percentile", dict(core=None, distance=1, min_pixels=100, sigma_baz=10, top=0.075)),
])
def test_families_match_v1(v1_name, settings):
    ref = v1_reference("I57US")
    bands = cardinal.make_bands(0.02, 11, windows=(30, 335.4))
    table, labels = cardinal.find_families(ref["T"], ref["B"], ref["V"], ref["S"], bands, **settings)
    v1 = ref[v1_name][np.argsort(ref[v1_name][:, 0])]
    compare = [0, 1, 2, 3, 5, 8, 9]  # v1 gives the mean baz and velocity, v2 the median
    assert np.allclose(table.values[:, compare], v1[:, compare], atol=1e-3)
    assert (np.abs(table.baz - v1[:, 4]) < table.baz_std / 2).all()
    assert [(labels == n).sum() for n in table.index] == list(table.pixels)


def test_arrival_from_north_is_one_family():
    """v1 split the 2015 Alaska bolide in two, at 356 and 1 degrees."""
    ref = v1_reference("I53US")
    bands = cardinal.make_bands(0.02, 11, windows=(30, 335.4))
    table, _ = cardinal.find_families(ref["T"], ref["B"], ref["V"], ref["S"], bands, core=None)
    north = (table.baz > 350) | (table.baz < 10)
    assert north.sum() == 1


def test_phases_are_separated_but_kept_whole():
    """The three main arrivals of the 2016 bolide, which v1's settings join into one."""
    data = BOLIDES / "I57US"
    st = cardinal.load(data / "I57US.mseed", data / "is57.site", channel="BDF",
                       start="2016-06-02T11:15", end="2016-06-02T11:45")
    result = cardinal.process(st, fmin=0.1, fmax=9)
    joined, labels = result.families(core=None)
    table, separated = result.families()
    assert ((labels >= 0) == (separated >= 0)).all()        # no pixels gained or lost
    for clock in ("11:23:25", "11:25:35", "11:27:30"):
        t = UTCDateTime(f"2016-06-02T{clock}") - result.start
        assert ((joined.start < t) & (joined.end > t)).tolist() == [True, False]
        assert ((table.start < t) & (table.end > t)).sum() == 1
    assert len(table) == len(joined) + 2


def test_stray_pixels_hardly_move_the_velocity():
    bands = cardinal.make_bands(0.5, 4)
    shape = (len(bands), 30)
    baz, velocity = np.full(shape, 359.0), np.full(shape, 0.35)
    velocity[::3, ::3] = 2.0
    table, _ = cardinal.find_families(np.arange(30.0), baz, velocity, np.ones(shape), bands)
    assert table.velocity[0] == pytest.approx(0.35) and table.baz[0] == pytest.approx(359)


def test_load_checks(tmp_path):
    data = BOLIDES / "I57US"
    with pytest.raises(ValueError, match="several channels"):
        cardinal.load(data / "I57US.mseed", data / "is57.site")
    with pytest.raises(ValueError, match="no coordinates"):
        cardinal.load(data / "I57US.mseed", channel="BDF")
    with pytest.raises(ValueError, match="cannot remove XX"):
        cardinal.load(data / "I57US.mseed", data / "is57.site", channel="BDF", remove="XX")
    short = tmp_path / "short.site"
    short.write_text("I57H1 33.6 -116.4\n")
    with pytest.raises(ValueError, match="no coordinates given for I57H2"):
        cardinal.load(data / "I57US.mseed", short, channel="BDF")
    st = cardinal.load(data / "I57US.mseed", data / "is57.site", channel="BDF", remove="I57H1")
    assert len(st) == 7


def test_coordinates_from_a_dictionary_or_stationxml(tmp_path):
    from obspy.core.inventory import Inventory, Network, Station
    st = plane_wave(77, 0.34)
    places = {}
    for tr in st:
        c = tr.stats.pop("coordinates")
        tr.stats.network = "XX"
        places[tr.stats.station] = (c.latitude, c.longitude)
    inventory = Inventory([Network("XX", [Station(n, *p, 100.0) for n, p in places.items()])])
    inventory.write(str(tmp_path / "stations.xml"), format="STATIONXML")
    for sites in (places, inventory, tmp_path / "stations.xml"):
        out = cardinal.load(st, sites)
        assert [(tr.stats.coordinates.latitude, tr.stats.coordinates.longitude)
                for tr in out] == list(places.values())


def test_elements_told_apart_by_location_code():
    st = plane_wave(77, 0.34)
    for n, tr in enumerate(st):
        tr.stats.station, tr.stats.location = "WHT", f"{n + 1:02d}"
    out = cardinal.load(st, remove="WHT.02")
    assert [tr.stats.station for tr in out] == ["WHT.01", "WHT.03", "WHT.04", "WHT.05"]
    places = {f"WHT.{n:02d}": (40 + n / 100, -110) for n in range(1, 6)}
    assert cardinal.load(st, places)[2].stats.coordinates.latitude == pytest.approx(40.03)
    st[1].stats.coordinates = st[0].stats.coordinates
    with pytest.raises(ValueError, match="same place"):
        cardinal.load(st)


def test_gap_is_filled_and_sac_headers_kept():
    st = plane_wave(77, 0.34)
    for tr in st:
        c = tr.stats.pop("coordinates")
        tr.stats.sac = AttribDict(stla=c.latitude, stlo=c.longitude)
    first, last = st[1].copy(), st[1].copy()
    first.trim(endtime=first.stats.starttime + 10)
    last.trim(starttime=last.stats.starttime + 15)
    st = obspy.Stream([st[0], first, last, *st[2:]])
    with pytest.warns(UserWarning, match="gaps filled with zeros at E1"):
        out = cardinal.load(st)
    assert len(out) == 5 and len({len(tr.data) for tr in out}) == 1


def test_helpful_errors():
    st = plane_wave(77, 0.34)
    with pytest.raises(ValueError, match="kind must be one of"):
        cardinal.make_bands(0.1, 10, kind="decadal")
    with pytest.raises(ValueError, match="signal must be"):
        cardinal.process(st, 0.5, 2, signal="ocean")
    with pytest.raises(ValueError, match="only go up to 10 Hz"):
        cardinal.process(st, 0.5, 20)
    with pytest.raises(ValueError, match="longer than the data"):
        cardinal.process(st, 0.005, 2)
    with pytest.raises(ValueError, match="at least 3 elements"):
        cardinal.process(st[:2], 0.5, 2)


def test_plot(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    result = cardinal.process(plane_wave(359, 0.34), fmin=0.5, fmax=2)
    for n, options in enumerate([{}, dict(show_all=True), dict(outline=False), dict(source=(45, -110)),
                                 dict(baz_range=(330, 30)), dict(min_pixels=10**6)]):
        result.plot(show=False, filename=tmp_path / f"{n}.png", **options)
        assert (tmp_path / f"{n}.png").stat().st_size > 10000
