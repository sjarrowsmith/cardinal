"""A bolide over Arizona on 2 June 2016, recorded by infrasound array I57US in California."""

from pathlib import Path

import cardinal

data = Path(__file__).parent / "data" / "I57US"

st = cardinal.load(data / "I57US.mseed", data / "is57.site", channel="BDF",
                   start="2016-06-02T11:15:00", end="2016-06-02T11:45:00",
                   scale=1 / 32527.3312)                # counts to pascals

result = cardinal.process(st, fmin=0.1, fmax=9)

print(result.detections().round(2).to_string())
result.plot(source=(33.8, -110.9), units="Pa")          # where the bolide was
