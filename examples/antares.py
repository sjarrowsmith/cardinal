"""The Antares rocket explosion of 28 October 2014, recorded 1155 km away on Bermuda (I51GB).

Downloads the data from IRIS, so it needs an internet connection but no files.
"""

import cardinal

st = cardinal.download("IM", "I51*", "BDF", "2014-10-28T23:15:00", "2014-10-28T23:45:00",
                       remove="I51H1")                  # a noisy element

result = cardinal.process(st, fmin=0.1, fmax=9)

print(result.detections().round(2).to_string())
result.plot(source=(37.83, -75.49))                     # the launch pad
