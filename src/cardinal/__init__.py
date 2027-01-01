"""Cardinal: seismic and infrasound array processing.

    import cardinal

    st = cardinal.download("IM", "I57*", "BDF", "2016-06-02T11:15", "2016-06-02T11:45")
    result = cardinal.process(st, fmin=0.1, fmax=9)
    result.detections()     # table of arrivals
    result.plot()
"""

from .bands import make_bands, pmcc_bands
from .data import array_coordinates, download, load
from .families import find_families
from .fk import sliding_fk
from .response import array_response, plot_array_response
from .result import Result, process

__version__ = "2.0.0.dev0"

__all__ = [
    "download", "load", "process", "Result",
    "make_bands", "pmcc_bands", "sliding_fk", "find_families", "array_coordinates",
    "array_response", "plot_array_response",
]
