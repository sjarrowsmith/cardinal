# Cardinal

Seismic and infrasound array processing in Python. Give it a recording from an array, and it
finds the signals that crossed it: when they arrived, from which direction and how fast.

> **Version 2 is in development on this branch.** Version 1 is on the
> [`v1`](https://github.com/sjarrowsmith/cardinal/tree/v1) branch, and its code is in
> [`legacy/`](legacy) here until everything has been carried over.

![The 2016 Arizona bolide recorded at I57US](docs/bolide.png)

## Install

Python 3.10 or later:

```bash
git clone -b v2 https://github.com/sjarrowsmith/cardinal.git
cd cardinal
pip install .
```

## Quick start

This downloads a recording of the 2014 Antares rocket explosion from IRIS and finds its arrivals
on Bermuda, 1155 km away:

```python
import cardinal

st = cardinal.download("IM", "I51*", "BDF", "2014-10-28T23:15:00", "2014-10-28T23:45:00",
                       remove="I51H1")     # a noisy element
result = cardinal.process(st, fmin=0.1, fmax=9)

print(result.detections())                 # table of arrivals
result.plot(source=(37.83, -75.49))        # with the direction of the launch pad marked
```

The same lines are in [`examples/antares.py`](examples/antares.py). The figure above is from
[`examples/bolide.py`](examples/bolide.py), which uses data that come with Cardinal.

## Using your own data

If you already have the data, use `load` in place of `download`. The first argument is a file that
ObsPy can read (`"day1/*.sac"` works too) or an ObsPy Stream. The second says where the elements are:

```python
st = cardinal.load("waveforms.mseed", "stations.xml")            # StationXML
st = cardinal.load("waveforms.mseed", {"S0": (35.10, -97.50),    # latitude, longitude
                                       "S1": (35.11, -97.51),
                                       "S2": (35.10, -97.52)})
st = cardinal.load("waveforms.mseed", "array.site")              # text: name, lat, lon, elevation
st = cardinal.load("*.sac")                                      # already in the SAC headers
```

If a file holds more than one channel, choose one with `channel="BDF"`. `load` leaves the data in
their own units; use `scale` to convert them.

**Seismic arrays.** Add `signal="seismic"` to `process`.

## How it works

1. **Frequency bands.** The recording is split into third-octave bands, with longer time windows
   at lower frequencies.
2. **F-K analysis.** In each band and time window, Cardinal finds the slowness that best lines up
   the traces. This gives back azimuth, trace velocity and semblance (how alike the aligned
   traces are, from 0 to 1).
3. **Detections.** Neighbouring windows and bands with high semblance and similar back azimuth
   are grouped, and each large enough group is a detection. Arrivals that each have a strongly
   coherent core are kept apart, even if weaker sound joins them.

## Adjusting it

| To... | use |
|---|---|
| keep more, or less, of the weak signal | `result.detections(min_semblance=0.5)` |
| separate arrivals more, or less, readily | `result.detections(core=0.75)` (default 0.8; `None` never separates) |
| adapt the threshold to the noise in each band | `result.detections(top=0.1)` (keeps the top 10%) |
| drop small detections, or keep them | `result.detections(min_pixels=100)` |
| see every coherent window, grouped or not | `result.plot(show_all=True)` |
| leave out the outlines round detections | `result.plot(outline=False)` |
| mark the direction of a known source | `result.plot(source=(33.8, -110.9))` |
| choose your own windows | `cardinal.process(st, 0.1, 9, windows=(20, 100))` |
| use the PMCC bands | `cardinal.process(st, bands=cardinal.pmcc_bands())` |
| sum the traces for detection 1 into a beam | `result.beam(1)` (an ObsPy Trace) |
| see how well the array resolves direction | `cardinal.plot_array_response(st, 0.5, 2)` |

`result.plot` takes the same settings as `result.detections`. The arrays behind the figure are
`result.time`, `result.baz`, `result.velocity` and `result.semblance`. For all the options, see
`help(cardinal.process)` and `help(cardinal.find_families)`.

At the lowest frequencies a window holds only a few cycles, and semblance can be high by chance.
Treat detections that appear only there with care.

## Changes from version 1

- The slowness grid for infrasound is finer: 0.072 s/km instead of 0.18 s/km.
- Arrivals from due north are no longer split in two where back azimuth jumps from 360° to 0°.
- Arrivals with strong cores are kept apart (`core=None` gives the version 1 grouping).
- The direction and velocity of a detection are medians, not means, so a few stray windows do
  not shift them.
- Windows with zero slowness, which have no direction, are left out of detections.
- TensorFlow and Dask are not needed.

Otherwise the bands, F-K analysis and grouping follow version 1, and the tests check them against it.

| Version 1 | Version 2 |
|---|---|
| `get_waveforms(...)`, `get_stream_with_coords(...)` in the notebooks | `cardinal.download(...)` |
| `plot_array_data(...)`, `append_location_info(...)` | `cardinal.load(...)` |
| `make_custom_fbands(...)`, `sliding_time_array_fk_multifreq(...)` | `cardinal.process(...)` |
| `make_families(...)`, `df_families(...)` | `result.detections(...)` |
| `plot_sliding_window_multifreq(...)` | `result.plot(...)` |
| `beamform(...)` | `result.beam(...)` |
| `cardinal_fk.plot_arf(...)` | `cardinal.plot_array_response(...)` |
| `semblance_threshold`, `p_threshold` | `min_semblance`, `top` |
| `dist_threshold`, `sigma_t`, `sigma_f`, `sigma_b` | `distance`, `sigma_time`, `sigma_freq`, `sigma_baz` |

Not carried over yet: the adaptive array, spectra, the
Oracle and Korean data servers, and the command line.

## Authors

Stephen Arrowsmith, Miro Ronac Giannone and Jonathan Reiter.
