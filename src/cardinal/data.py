"""Getting array data, with element coordinates."""

import warnings

import numpy as np
import obspy
import pandas as pd
from obspy import UTCDateTime
from obspy.core import AttribDict

EARTH_RADIUS = 6371.0  # km


def download(network, station, channel, start, end, provider="IRIS", location="*", remove=(),
             counts=False):
    """Download an array recording from an FDSN data centre, ready for `process`.

    network, station, channel : codes, with wildcards, such as "IM", "I51*", "BDF".
    start, end : time range (UTC, such as "2014-10-28T23:15:00").
    provider : data centre, by any name ObsPy knows, or its web address.
    location : location code.
    remove : names of elements to leave out, such as noisy ones.
    counts : False divides by the sensitivity in the station metadata, to give pascals for a
        microbarometer or m/s for most seismometers. True keeps the raw counts.

    Returns an ObsPy Stream with one trace per element and coordinates attached.
    """
    from obspy.clients.fdsn import Client

    client, start, end = Client(provider), UTCDateTime(start), UTCDateTime(end)
    request = dict(network=network, station=station, location=location, channel=channel,
                   starttime=start, endtime=end)
    inventory = client.get_stations(level="response", **request)
    st = client.get_waveforms(**request)
    units = set()
    if not counts:
        for tr in st:
            sensitivity = inventory.get_response(tr.id, tr.stats.starttime).instrument_sensitivity
            if sensitivity is None or not sensitivity.value:
                raise ValueError(f"no sensitivity for {tr.id} in the metadata: use counts=True")
            tr.data = tr.data / sensitivity.value
            units.add({"PA": "Pa", "M/S": "m/s"}.get(str(sensitivity.input_units).upper(),
                                                     sensitivity.input_units))
    st = load(st, inventory, start=start, end=end, remove=remove)
    for tr in st:
        tr.stats.units = units.pop() if len(units) == 1 else tr.stats.get("units")
    return st


def _coordinates(sites, st):
    """Coordinates of the elements of st, as a table, from any form that `load` accepts."""
    if isinstance(sites, dict):
        rows = {name: list(place) + [0.0] * (3 - len(place)) for name, place in sites.items()}
        return pd.DataFrame.from_dict(rows, orient="index",
                                      columns=["latitude", "longitude", "elevation"])
    if not isinstance(sites, obspy.Inventory):
        if not str(sites).lower().endswith(".xml"):
            return read_sites(sites)
        sites = obspy.read_inventory(str(sites))
    rows = {}
    for tr in st:
        try:
            place = sites.get_coordinates(tr.id, tr.stats.starttime)
        except Exception:  # metadata without channels: use the station's own coordinates
            stations = [s for network in sites.select(station=tr.stats.station) for s in network]
            if not stations:
                continue
            place = dict(latitude=stations[0].latitude, longitude=stations[0].longitude,
                         elevation=stations[0].elevation)
        rows[tr.stats.station] = {"latitude": place["latitude"], "longitude": place["longitude"],
                                  "elevation": (place["elevation"] or 0.0) / 1000}
    return pd.DataFrame.from_dict(rows, orient="index")


def read_sites(path):
    """Read a site file: name, latitude, longitude and (optionally) elevation (km) per line."""
    table = pd.read_csv(path, sep=r"\s+", header=None, comment="#", dtype={0: str})
    if table.shape[1] not in (3, 4):
        raise ValueError(f"{path}: expected name, latitude, longitude[, elevation] on each line")
    table.columns = ["name", "latitude", "longitude", "elevation"][:table.shape[1]]
    return table.drop_duplicates("name").set_index("name")


def load(data, sites=None, channel=None, start=None, end=None, remove=(), scale=1.0):
    """Load an array recording, ready for `process`.

    data : a file that ObsPy can read (wildcards allowed), or an ObsPy Stream.
    sites : where the elements are. Any of: a StationXML file (.xml) or ObsPy Inventory; a
        dictionary, {"S0": (latitude, longitude), ...}; or a text file with a line for each
        element, giving name, latitude, longitude and, optionally, elevation. Leave out if the
        data already carry coordinates (SAC headers or stats.coordinates).
    channel : keep only this channel, such as "BDF". Needed if the file holds several.
    start, end : keep only this time range (UTC, such as "2016-06-02T11:15:00").
    remove : names of elements to leave out.
    scale : multiply the data by this, such as 1/32527 to turn counts into pascals.

    Returns an ObsPy Stream with one trace per element and coordinates attached.
    """
    st = data.copy() if isinstance(data, obspy.Stream) else obspy.read(str(data))
    if channel is not None:
        st = st.select(channel=channel)
    unwanted = {remove} if isinstance(remove, str) else set(remove)
    unknown = unwanted - {tr.stats.station for tr in st}
    if unknown:
        raise ValueError(f"cannot remove {', '.join(sorted(unknown))}: not in the data")
    st.traces = [tr for tr in st if tr.stats.station not in unwanted]
    if not st:
        raise ValueError("no data left" + (f" for channel {channel!r}" if channel else ""))
    channels = sorted({tr.stats.channel for tr in st})
    if len(channels) > 1:
        raise ValueError(f"the data hold several channels ({', '.join(channels)}): "
                         "choose one with channel=...")

    if sites is not None:
        table = _coordinates(sites, st)
        missing = sorted({tr.stats.station for tr in st} - set(table.index))
        if missing:
            raise ValueError(f"no coordinates given for {', '.join(missing)}")
        for tr in st:
            tr.stats.coordinates = AttribDict(
                {key: float(value) for key, value in table.loc[tr.stats.station].items()})
    for tr in st:
        latitude_longitude(tr)  # raises an error if a trace has no coordinates

    rates = sorted({tr.stats.sampling_rate for tr in st})
    if len(rates) > 1:
        raise ValueError(f"elements have different sampling rates ({rates} Hz): resample them first")

    coordinates = {tr.id: tr.stats.get("coordinates") for tr in st}
    sac = {tr.id: tr.stats.get("sac") for tr in st}
    for tr in st:
        tr.data = tr.data.astype(float)
    st.merge()
    for tr in st:
        if coordinates[tr.id] is not None:
            tr.stats.coordinates = coordinates[tr.id]
        if sac[tr.id] is not None:
            tr.stats.sac = sac[tr.id]
    names = [tr.stats.station for tr in st]
    if len(set(names)) < len(names):
        raise ValueError("some elements appear more than once (different networks or locations)")

    # The time range that every element covers
    t0 = max([tr.stats.starttime for tr in st] + ([UTCDateTime(start)] if start else []))
    t1 = min([tr.stats.endtime for tr in st] + ([UTCDateTime(end)] if end else []))
    if t1 <= t0:
        raise ValueError("no time range is covered by every element"
                         + (" between start and end" if start or end else ""))
    st.trim(t0, t1)
    gaps = [tr.stats.station for tr in st if np.ma.is_masked(tr.data)]
    if gaps:
        warnings.warn(f"gaps filled with zeros at {', '.join(gaps)}")
    n = min(tr.stats.npts for tr in st)
    for tr in st:
        if np.ma.isMaskedArray(tr.data):
            tr.data = tr.data.filled(0.0)
        tr.data = np.ascontiguousarray(tr.data[:n]) * scale
    return st


def latitude_longitude(tr):
    """Latitude and longitude of a trace, from stats.coordinates or SAC headers."""
    if "coordinates" in tr.stats:
        return float(tr.stats.coordinates.latitude), float(tr.stats.coordinates.longitude)
    if "sac" in tr.stats and "stla" in tr.stats.sac and "stlo" in tr.stats.sac:
        return float(tr.stats.sac.stla), float(tr.stats.sac.stlo)
    raise ValueError(f"no coordinates for {tr.id}: give them with cardinal.load(data, sites)")


def array_centre(st):
    """Mean latitude and longitude of the elements."""
    lat, lon = np.array([latitude_longitude(tr) for tr in st]).T
    return lat.mean(), lon.mean()


def array_coordinates(st):
    """Positions of the elements east (x) and north (y) of the array centre, in km."""
    lat, lon = np.array([latitude_longitude(tr) for tr in st]).T
    x = EARTH_RADIUS * np.cos(np.radians(lat.mean())) * np.radians(lon - lon.mean())
    y = EARTH_RADIUS * np.radians(lat - lat.mean())
    return x, y
