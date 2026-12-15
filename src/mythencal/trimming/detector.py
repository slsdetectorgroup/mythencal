"""The Mythen3 as the trimming uses it.

This is the only module that imports slsdet. Everything that goes in or out
is a plain number, string or array, so the rest of the package does not
depend on the slsdet version; a difference between versions is handled here.
"""

import numpy as np

# capacitors switched on in each gain mode, names of slsdet.M3_GainCaps
GAIN_CAPS = {
    "defaultGain": ("M3_C30sh", "M3_C10pre"),
    "highestGain": ("M3_C15sh", "M3_C10pre"),
    "lowGain": ("M3_C30sh", "M3_C15pre"),
    "superHighGain": (),
    "lowestGain": ("M3_C15pre", "M3_C50sh"),
}
COUNTER_DAC = ("vth1", "vth2", "vth3")
PARKED = 2800  # threshold of a counter that is not used


class SlsdetError(ImportError):
    """slsdet, which talks to the detector, cannot be imported."""


def import_slsdet():
    """The slsdet module. It is imported here, when a detector is first
    needed, and not with the package: slsdet is not installed with mythencal,
    and analysing and plotting recorded runs works without it."""
    try:
        import slsdet
    except ModuleNotFoundError as e:
        if e.name != "slsdet":  # slsdet is there, a module it needs is not
            raise SlsdetError(f"slsdet is installed but cannot be imported: {e}") from e
        raise SlsdetError(
            "talking to the detector needs slsdet, the Python module of the slsDetectorPackage"
            " (version 9.2 or later, below 11), which is not in this Python environment; it is"
            " not installed with mythencal. Recorded runs can be analysed and plotted without it:"
            " mythencal trim CONFIG.toml -a, mythencal plot"
        ) from e
    except ImportError as e:  # as a build for another Python version
        raise SlsdetError(f"slsdet is installed but cannot be imported: {e}") from e
    return slsdet


class Detector:
    def __init__(self, det=None, sls=None):
        """``det`` is a slsdet.Mythen3 (a new one by default) and ``sls`` the
        module its enums come from (slsdet by default)."""
        if sls is None:
            sls = import_slsdet()
        self._sls = sls
        self.d = sls.Mythen3() if det is None else det

    # ---------------------------------------------------------------- state
    @property
    def nmod(self):
        return len(self.d.hostname)

    @property
    def serials(self):
        return [int(s) for s in self.d.getModuleId()]

    @property
    def gaincaps(self):
        return int(self.d.getGainCaps()[0])

    @property
    def dr(self):
        return int(self.d.dr)

    @property
    def exptime(self):
        return float(self.d.exptime)

    @property
    def findex(self):
        return int(self.d.findex)

    @property
    def fpath(self):
        return str(self.d.fpath)

    @property
    def counters(self):
        return list(self.d.counters)

    def dacs(self):
        """All dacs as an (ndac, nmod) array."""
        return np.asarray(self.d.dacs.to_array())

    def state(self):
        """The settings a run file records, as they are on the detector."""

        def one(value):  # a property that is the same for all modules
            try:
                return value[0]
            except (TypeError, IndexError):
                return value

        settings = one(self.d.settings)
        return dict(
            gaincaps=self.gaincaps,
            settings=str(getattr(settings, "name", settings)).split(".")[-1],
            exptime=self.exptime,
            highvoltage=int(one(self.d.highvoltage)),
            vicin=int(self.d.dacs.vicin[0]),
            dr=self.dr,
            findex=self.findex,
        )

    # ------------------------------------------------------------- settings
    def gain_caps(self, gain):
        """The gain capacitor bits of a gain mode (a key of GAIN_CAPS)."""
        bits = 0
        for name in GAIN_CAPS[gain]:
            bits |= int(getattr(self._sls.M3_GainCaps, name))
        return bits

    def configure(self, exptime, highvoltage, vicin, gaincaps, settings, write_raw=False, dacs=None):
        """``settings`` is the name of a slsdet.detectorSettings. Loading the
        settings may reset the thresholds and vtrim: set those afterwards.
        It sets vrpreamp and vrshaper; ``dacs`` ({name: value}) are set
        after it and so replace the values of the settings."""
        d = self.d
        d.rx_zmqstream = 1
        d.rx_zmqfreq = 1
        d.fwrite = 1 if write_raw else 0
        d.exptime = exptime
        d.highvoltage = highvoltage
        d.dacs.vicin = vicin
        self.set_gain(gaincaps, settings)
        for name, value in (dacs or {}).items():
            self.set_dac(name, value)

    def set_gain(self, gaincaps, settings):
        self.d.setGainCaps(int(gaincaps))
        self.d.settings = getattr(self._sls.detectorSettings, settings)

    def set_file(self, fname, findex=None, fpath=None):
        """Name, index and folder of the raw files of the receiver."""
        self.d.fname = fname
        if findex is not None:
            self.d.findex = findex
        if fpath is not None:
            self.d.fpath = str(fpath)

    def set_counters(self, counters):
        self.d.counters = list(counters)

    def set_dac(self, name, value):
        """One value for all modules, or a list with one value per module."""
        if np.ndim(value) == 0:
            setattr(self.d.dacs, name, int(value))
        else:
            dac = getattr(self.d.dacs, name)
            for imod, v in enumerate(value):
                dac[imod] = int(v)

    def set_thresholds(self, vth, counter=None):
        """``vth`` per module on the three counters. With ``counter`` only on
        that one, the other two parked; ``vth`` None parks that one too."""
        for ic, name in enumerate(COUNTER_DAC):
            if counter is None:
                self.set_dac(name, vth)
            else:
                self.set_dac(name, PARKED)
                if ic == counter and vth is not None:
                    self.set_dac(name, vth)

    def set_trimval(self, value):
        """The same trimbit for all channels."""
        self.d.trimval = int(value)

    def load_trimbits(self, base):
        """Load the trimbit files <base>.sn<serial>."""
        self.d.trimbits = str(base)

    # ---------------------------------------------------------- acquisition
    def zmq_endpoints(self):
        ports = self.d.zmqport if self.nmod > 1 else [self.d.zmqport]
        return [f"tcp://{self.d.zmqip}:{port}" for port in ports]

    def start_receiver(self):
        """Stream every frame; the scan of the detector itself is off."""
        d = self.d
        d.rx_zmqstream = 1
        d.rx_zmqfreq = 1
        sp = self._sls.scanParameters()
        sp.enable = 0
        d.setScan(sp)
        d.startReceiver()

    def stop_receiver(self):
        self.d.stopReceiver()

    def expose(self, wait):
        """Take one frame, ``wait(seconds)`` being the sleep to use. Returns
        the number of frames the receiver has caught."""
        d = self.d
        d.startDetector()
        wait(self.exptime)
        while d.status != self._sls.runStatus.IDLE:
            wait(0.01)
        return int(np.min(d.rx_framescaught))
