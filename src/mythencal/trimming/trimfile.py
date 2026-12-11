"""Trimbit file of one Mythen3 module, as slsdet loads it: the gain
capacitor bits, the dacs and one trimbit per counter of every channel
(3 x 1280), all as 32 bit integers."""

import numpy as np

NCHAN = 1280
NDAC = 16
# order of the dacs in the file
DACNAMES = [
    "vcassh",
    "vth2",
    "vrshaper",
    "vrshaper_n",
    "vipre_out",
    "vth3",
    "vth1",
    "vicin",
    "vcas",
    "vrpreamp",
    "vcal_n",
    "vipre",
    "vishaper",
    "vcal_p",
    "vtrim",
    "vdcsh",
]


def dac_index(name):
    return DACNAMES.index(name)


def write_trimbits(fname, gaincaps, dacs, trimbits):
    with open(fname, "wb") as f:
        np.int32(gaincaps).tofile(f)
        np.asarray(dacs, dtype=np.int32).tofile(f)
        np.asarray(trimbits, dtype=np.int32).tofile(f)


def read_trimbits(fname):
    """gaincaps, dacs (16) and trimbits (3 x 1280) of a trimbit file."""
    data = np.fromfile(fname, dtype=np.int32)
    return int(data[0]), data[1 : 1 + NDAC], data[1 + NDAC : 1 + NDAC + 3 * NCHAN]
