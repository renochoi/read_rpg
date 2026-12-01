#!/usr/bin/env python3
'''
Created on 1 Dec 2026

@author: Reno Choi (renochoi@korea.kr)

HISTORY:
        0.1 (01-Dec-2026): Convert HATPRO binary products to the netCDF-3
                classic files written by the HATPRO software (.NC). The
                variable names, types, dimensions and attributes follow
                the exports for 12 June 2022 and 14 June 2023. SPC uses
                the BRT layout (file code 666667) and ATS uses the ATN
                layout (file code 7757565).

DESCRIPTION: Write one HATPRO binary file as netCDF with the extension .NC.
        The 2015 manual (section 4.18) names the .NC suffix and the Local
        Settings dialog, but it does not list the netCDF variables. The
        layout here is taken from the files that the HATPRO software
        wrote for the two sample days. Each product has the same variable
        order, names, types, dimensions and attribute text as those
        files. Attribute text is written in Latin-1, so the degree sign is
        one byte, as in the HATPRO export.

        Values come from the binary header and records. Times are integer
        seconds since 1 January 2001. The rain flag is bit 0 of the
        one-byte flag (r in 000yyxxr), which is what the HATPRO export
        writes. Elevation and azimuth are decoded from the RPG angle
        code; a plain elevation such as 90 or 4.2 stays that elevation
        with azimuth 0. LV0 gain stays in V/K, as stored.

        The binary does not hold everything in the export:
        - The global attributes are the Local Settings strings (station
          name, system, serial number, altitude, longitude, latitude,
          comments, software versions). They are set with the options
          below or a settings file. Unset strings are written blank.
        - integration_time_per_sample, number_integrated_samples and the
          STA integrated_samples are written with the values the HATPRO
          software wrote on both sample days: 1, except 0 for LWP and
          LPR. The BLH value is left unset, as in the export.
        - The LV0 station altitude is left unset, as in the export.
        - The per-scan BLB azimuth is the azimuth of the first scan angle.
        - time_reference is the binary value. The BRT export of both
          sample days holds 67 and 192 there, while the binary holds 1.

        HKD writes the groups enabled in its selection word. The sample
        files enable temperatures, stability, quality and status. GPS and
        flash-disk variables are written with the names GPS_longitude,
        GPS_latitude and flash_disk_capacity when those bits are set;
        no HATPRO export of those groups was available to check the names.

HOW TO USE:
        From this directory, or with the script path:

        python rpg_to_netcdf.py /path/to/220612.BRT
        python rpg_to_netcdf.py /path/to/230614.SPC /path/to/230614.ATS
        python rpg_to_netcdf.py /path/to/day_directory
        python rpg_to_netcdf.py -o /path/to/output /path/to/day_directory

        Global attributes (Local Settings):

        python rpg_to_netcdf.py --station "Station name" \\
            --serial "R-DPR-00/000" --altitude 10 \\
            --longitude "126°19'48'' East" --latitude "36°32'19'' North" \\
            /path/to/day_directory
        python rpg_to_netcdf.py --settings local_settings.txt /path/to/day

        A settings file has one "key = value" per line. Keys: station,
        system, serial, altitude, longitude, latitude, comments,
        radiometer_software, host_software, convention. Lines starting
        with # are ignored. Options given on the command line replace the
        file values.

        A directory is scanned one level deep. Existing .ASC, .NC and .BUF
        files are left alone. Each binary name gains the suffix .NC, so
        220612.BRT becomes 220612.BRT.NC and 220612.CMP.TPC becomes
        220612.CMP.TPC.NC. Without -o the netCDF file is written next to
        the binary. An existing .NC at that path is replaced.

        Supported names: BRT, SPC, ATN, ATS, IWV, LWP, MET, TPC, CMP.TPC,
        TPB, HPC, LPR, IRT, BLB, STA, CBH, BLH, HKD, LV0.

        Requires numpy and netCDF4.

REFERENCE: RPG_MWR_STD_Software_Manual 2015, Appendix A (binary) and
        section 4.18 (.NC files and Local Settings).

'''
import argparse
import os
import sys

import numpy as np
import netCDF4


# File code from the first four bytes. SPC shares the BRT writer.
# ATS shares the ATN writer.
_CODE_WRITER = {
    934501978: "lwp",
    594811068: "iwv",
    7757564: "atn",
    7757565: "atn",
    666666: "brt",
    666667: "brt",
    599658943: "met",
    599658944: "met",
    780798065: "tpc",
    459769847: "tpb",
    117343672: "hpc",
    117343673: "hpc",
    4567: "lpr",
    671112495: "irt",
    671112496: "irt",
    567845848: "blb",
    454532: "sta",
    67777499: "cbh",
    1777786: "blh",
    837854832: "hkd",
    111112: "lv0",
}

_SKIP_SUFFIXES = (".ASC", ".NC", ".BUF", ".BAK", ".PNG", ".MD", ".TXT")

# Values the HATPRO software writes for fields that are not in the binary.
_INTEGRATED_SAMPLES = {
    "iwv": 1,
    "lwp": 0,
    "cbh": 1,
    "irt": 1,
    "met": 1,
    "tpc": 1,
    "tpb": 1,
    "hpc": 1,
    "lpr": 0,
}
_INTEGRATION_TIME = 1

# Local Settings keys, global attribute names, and whether the HATPRO
# export puts a space in front of the value.
_GLOBAL_ATTRS = [
    ("convention", "netCDF_convention", True),
    ("station", "radiometer_location", True),
    ("system", "radiometer_system", True),
    ("serial", "serial_number", True),
    ("altitude", "station_altitude", True),
    ("longitude", "station_longitude", True),
    ("latitude", "station_latitude", True),
    ("comments", "comments", True),
    ("radiometer_software", "radiometer_software_version", False),
    ("host_software", "host_PC_software_version", False),
]
_DEFAULT_SETTINGS = {
    "convention": "CF-1.0",
    "system": "RPG-HATPRO",
}

# Attribute text shared by several products.
_A_TIMEREF = [
    ("long_name", "flag indicating the time zone reference"),
    ("units", "unitless"),
    ("comment", "0 = local time, 1 = UTC"),
]
_A_TIME = [
    ("long_name", "sample time"),
    ("units", "seconds since 1.1.2001, 00:00:00"),
    ("comment", "reference time zone indicated in field time_reference"),
]
_A_ELEV = [
    ("long_name", "viewing_elevation angle"),
    ("comment", "-90 is blackbody view, 0 is horizontal view (red arrow), "
                "90 is zenith view, 180 is horizontal view (2nd quadrant)"),
    ("units", "degrees (-90 - 180)"),
]
_A_AZIM = [("units", "DEG (0\u00b0-360\u00b0)")]
_A_RAIN_LOWER = [("Info", "0 = no rain, 1 = raining")]
_A_RAIN = [("Info", "0 = No Rain, 1 = Raining")]
_A_RETRIEVAL = [
    ("Info", "0 = Linear Regr., 1 = Quadr. Regr., 2 = Neural Network"),
]
_A_RETRIEVAL_ATN = [
    ("Info", "0 = Linear Regr., 1 = Quadr. Regr., 2 = Neural Network, "
             "3 = Tmr based retrieval"),
]
_A_FREQ = [("long_name", "channel center frequency"), ("units", "GHz")]
_A_STATUS = [
    ("long_name", "radiometer status flags"),
    ("units", "unitless"),
    ("comment", "meaning of the status flags can be found in appendix A17 "
                "of the operational manual"),
]


class BinaryFile(object):
    '''Little-endian reader over the whole file held in memory.'''

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            self.buf = f.read()
        self.pos = 0

    def _need(self, nbytes):
        if self.pos + nbytes > len(self.buf):
            raise EOFError("%s ended early" % self.path)

    def scalar(self, fmt):
        dt = np.dtype(fmt)
        self._need(dt.itemsize)
        value = np.frombuffer(self.buf, dt, 1, self.pos)[0]
        self.pos += dt.itemsize
        return value

    def u32(self):
        return int(self.scalar("<u4"))

    def i32(self):
        return int(self.scalar("<i4"))

    def f32(self):
        return self.scalar("<f4")

    def u8(self):
        return int(self.scalar("u1"))

    def array(self, fmt, count):
        dt = np.dtype(fmt)
        self._need(dt.itemsize * count)
        out = np.frombuffer(self.buf, dt, count, self.pos).copy()
        self.pos += dt.itemsize * count
        return out

    def records(self, dtype, count):
        '''Read count packed records described by a numpy dtype.'''
        dt = np.dtype(dtype)
        self._need(dt.itemsize * count)
        out = np.frombuffer(self.buf, dt, count, self.pos)
        self.pos += dt.itemsize * count
        return out


class Variable(object):
    def __init__(self, name, dtype, dims=(), attrs=None, data=None):
        self.name = name
        self.dtype = dtype
        self.dims = dims
        self.attrs = attrs or []
        self.data = data


def decode_elevation_azimuth(ang):
    '''Split RPG angles into elevation and azimuth, in degrees.

    A plain elevation, with absolute value below 1000, is that elevation
    and azimuth 0. Larger values use Ang = sign(El) * (|El| + 1000*Az).
    When the elevation is at least 100 degrees the stored value is
    increased by 1000000 and the elevation inside the formula is El - 100.
    '''
    x = np.asarray(ang, dtype=np.float64).copy()
    offset = np.zeros_like(x)
    high = x >= 1000000.0
    low = x <= -1000000.0
    offset[high] = 100.0
    offset[low] = -100.0
    x[high] -= 1000000.0
    x[low] += 1000000.0
    sign = np.where(x >= 0.0, 1.0, -1.0)
    azimuth = np.floor(np.abs(x) / 100.0) / 10.0
    elevation = x - sign * azimuth * 1000.0 + offset
    return elevation.astype(np.float32), azimuth.astype(np.float32)


def rain_bit(flags):
    '''Least significant bit of the manual rain flag 000yyxxr.'''
    return (np.asarray(flags).astype(np.int32) & 1)


def as_int32(values):
    '''Store unsigned 32-bit words in a netCDF int with the same bits.'''
    return np.asarray(values, dtype=np.uint32).view(np.int32)


def scalar_i4(name, value, attrs=None):
    return Variable(name, "i4", (), attrs, np.int32(value))


def scalar_f4(name, value, attrs=None):
    return Variable(name, "f4", (), attrs, np.float32(value))


def write_brt(src, kind):
    src.u32()
    n = src.u32()
    timeref = src.u32()
    nfreq = src.u32()
    freq = src.array("<f4", nfreq)
    src.array("<f4", nfreq)  # minimum, not in the export
    src.array("<f4", nfreq)  # maximum, not in the export
    rec = src.records([("t", "<i4"), ("rf", "u1"), ("tb", "<f4", (nfreq,)),
                       ("ang", "<f4")], n)
    el, az = decode_elevation_azimuth(rec["ang"])
    dims = [("time", None), ("number_frequencies", nfreq)]
    variables = [
        scalar_i4("time_reference", timeref, _A_TIMEREF),
        scalar_i4("integration_time_per_sample", _INTEGRATION_TIME, [
            ("long_name", "integration time for each sample"),
            ("units", "seconds")]),
        Variable("frequencies", "f4", ("number_frequencies",), _A_FREQ, freq),
        Variable("time", "i4", ("time",), _A_TIME, rec["t"]),
        Variable("rain_flag", "i4", ("time",), _A_RAIN_LOWER,
                 rain_bit(rec["rf"])),
        Variable("elevation_angle", "f4", ("time",), _A_ELEV, el),
        Variable("azimuth_angle", "f4", ("time",), _A_AZIM, az),
        Variable("TBs", "f4", ("time", "number_frequencies"),
                 [("units", "K")], rec["tb"]),
    ]
    return dims, variables


def write_atn(src, kind):
    src.u32()
    n = src.u32()
    timeref = src.u32()
    retrieval = src.u32()
    nfreq = src.u32()
    freq = src.array("<f4", nfreq)
    amin = src.array("<f4", nfreq)
    amax = src.array("<f4", nfreq)
    rec = src.records([("t", "<i4"), ("rf", "u1"), ("att", "<f4", (nfreq,)),
                       ("ang", "<f4")], n)
    el, az = decode_elevation_azimuth(rec["ang"])
    dims = [("time", None), ("number_frequencies", nfreq)]
    variables = [
        scalar_i4("time_reference", timeref, _A_TIMEREF),
        scalar_i4("retrieval", retrieval, _A_RETRIEVAL_ATN),
        scalar_i4("integration_time_per_sample", _INTEGRATION_TIME, [
            ("long_name", "integration time for each sample"),
            ("units", "seconds")]),
        Variable("frequencies", "f4", ("number_frequencies",), _A_FREQ, freq),
        Variable("minimum_attenuations", "f4", ("number_frequencies",),
                 [("units", "dB")], amin),
        Variable("maximum_attenuations", "f4", ("number_frequencies",),
                 [("units", "dB")], amax),
        Variable("time", "i4", ("time",), _A_TIME, rec["t"]),
        Variable("rain_flag", "i4", ("time",), _A_RAIN_LOWER,
                 rain_bit(rec["rf"])),
        Variable("elevation_angle", "f4", ("time",), _A_ELEV, el),
        Variable("azimuth_angle", "f4", ("time",), _A_AZIM, az),
        # The HATPRO export names the attenuation array TBs.
        Variable("TBs", "f4", ("time", "number_frequencies"),
                 [("units", "dB")], rec["att"]),
    ]
    return dims, variables


def _scalar_angle_product(src, kind, data_name, unit):
    src.u32()
    n = src.u32()
    vmin = src.f32()
    vmax = src.f32()
    timeref = src.u32()
    retrieval = src.u32()
    rec = src.records([("t", "<i4"), ("rf", "u1"), ("v", "<f4"),
                       ("ang", "<f4")], n)
    el, az = decode_elevation_azimuth(rec["ang"])
    dims = [("time", None)]
    head = [
        scalar_i4("time_reference", timeref, _A_TIMEREF),
        scalar_i4("number_integrated_samples", _INTEGRATED_SAMPLES[kind]),
        scalar_f4("minimum", vmin, [("units", unit)]),
        scalar_f4("maximum", vmax, [("units", unit)]),
        Variable("time", "i4", ("time",), _A_TIME, rec["t"]),
        Variable("rain_flag", "i4", ("time",), _A_RAIN, rain_bit(rec["rf"])),
        Variable("elevation_angle", "f4", ("time",), _A_ELEV, el),
        Variable("azimuth_angle", "f4", ("time",), _A_AZIM, az),
    ]
    data = Variable(data_name, "f4", ("time",), [("units", unit)], rec["v"])
    retr = scalar_i4("retrieval", retrieval, _A_RETRIEVAL)
    return dims, head, data, retr


def write_iwv(src, kind):
    dims, head, data, retr = _scalar_angle_product(
        src, kind, "IWV_data", "kg / m^2")
    return dims, head + [data, retr]


def write_lwp(src, kind):
    dims, head, data, retr = _scalar_angle_product(
        src, kind, "LWP_data", "g / m^2")
    return dims, head + [retr, data]


def _profile_header(src):
    code = src.u32()
    n = src.u32()
    vmin = src.f32()
    vmax = src.f32()
    timeref = src.u32()
    retrieval = src.u32()
    nalt = src.u32()
    alts = src.array("<i4", nalt)
    return code, n, vmin, vmax, timeref, retrieval, nalt, alts


def _profile_records(src, n, nalt):
    return src.records([("t", "<i4"), ("rf", "u1"), ("p", "<f4", (nalt,))], n)


def _profile_head(kind, n, timeref, retrieval, nalt, alts, rec):
    return [
        scalar_i4("time_reference", timeref, _A_TIMEREF),
        scalar_i4("number_integrated_samples", _INTEGRATED_SAMPLES[kind]),
        scalar_i4("retrieval", retrieval, _A_RETRIEVAL),
        Variable("time", "i4", ("time",), _A_TIME, rec["t"]),
        Variable("rain_flag", "i4", ("time",), _A_RAIN, rain_bit(rec["rf"])),
        Variable("altitude_layers", "i4", ("number_altitude_layers",),
                 [("units", "m")], alts),
    ]


def write_temperature_profile(src, kind):
    _code, n, vmin, vmax, timeref, retrieval, nalt, alts = _profile_header(src)
    rec = _profile_records(src, n, nalt)
    dims = [("time", None), ("number_altitude_layers", nalt)]
    variables = _profile_head(kind, n, timeref, retrieval, nalt, alts, rec)
    variables += [
        scalar_f4("minimum_T", vmin, [("units", "K")]),
        scalar_f4("maximum_T", vmax, [("units", "K")]),
        Variable("temperature_profiles", "f4",
                 ("time", "number_altitude_layers"), [("units", "K")],
                 rec["p"]),
    ]
    return dims, variables


def write_tpc(src, kind):
    return write_temperature_profile(src, "tpc")


def write_tpb(src, kind):
    return write_temperature_profile(src, "tpb")


def write_lpr(src, kind):
    _code, n, vmin, vmax, timeref, retrieval, nalt, alts = _profile_header(src)
    rec = _profile_records(src, n, nalt)
    dims = [("time", None), ("number_altitude_layers", nalt)]
    variables = _profile_head(kind, n, timeref, retrieval, nalt, alts, rec)
    variables += [
        scalar_f4("minimum_LW_Density", vmin, [("units", "g/m^3")]),
        scalar_f4("maximum_LW_Density", vmax, [("units", "g/m^3")]),
        Variable("liquid_water_profiles", "f4",
                 ("time", "number_altitude_layers"), [("units", "g/m^3")],
                 rec["p"]),
    ]
    return dims, variables


def write_hpc(src, kind):
    code, n, vmin, vmax, timeref, retrieval, nalt, alts = _profile_header(src)
    rec = _profile_records(src, n, nalt)
    dims = [("time", None), ("number_altitude_layers", nalt)]
    variables = _profile_head(kind, n, timeref, retrieval, nalt, alts, rec)
    variables += [
        scalar_f4("minimum_abs_humidity", vmin, [("units", "g/m^3")]),
        scalar_f4("maximum_abs_humidity", vmax, [("units", "g/m^3")]),
        Variable("Absolute_Humidity_Profiles", "f4",
                 ("time", "number_altitude_layers"), [("units", "g/m^3")],
                 rec["p"]),
    ]
    if code == 117343673:
        rhmin = src.f32()
        rhmax = src.f32()
        rh = _profile_records(src, n, nalt)
        variables += [
            scalar_f4("minimum_rel_humidity", rhmin, [("units", "%")]),
            scalar_f4("maximum_rel_humidity", rhmax, [("units", "%")]),
            Variable("relative_humidity_profiles", "f4",
                     ("time", "number_altitude_layers"), [("units", "%")],
                     rh["p"]),
        ]
    return dims, variables


def _height_product(src, kind, data_name):
    src.u32()
    n = src.u32()
    vmin = src.f32()
    vmax = src.f32()
    timeref = src.u32()
    rec = src.records([("t", "<i4"), ("rf", "u1"), ("v", "<f4")], n)
    dims = [("time", None)]
    if kind == "blh":
        # The HATPRO export leaves this value unset.
        samples = Variable("number_integrated_samples", "i4", ())
    else:
        samples = scalar_i4("number_integrated_samples",
                            _INTEGRATED_SAMPLES[kind])
    variables = [
        scalar_i4("time_reference", timeref, _A_TIMEREF),
        samples,
        scalar_f4("minimum", vmin, [("units", "m")]),
        scalar_f4("maximum", vmax, [("units", "m")]),
        Variable("time", "i4", ("time",), _A_TIME, rec["t"]),
        Variable("rain_flag", "i4", ("time",), _A_RAIN, rain_bit(rec["rf"])),
        Variable(data_name, "f4", ("time",), [("units", "m")], rec["v"]),
    ]
    return dims, variables


def write_cbh(src, kind):
    return _height_product(src, "cbh", "CBH_data")


def write_blh(src, kind):
    return _height_product(src, "blh", "BLH_data")


def write_irt(src, kind):
    code = src.u32()
    n = src.u32()
    vmin = src.f32()
    vmax = src.f32()
    timeref = src.u32()
    old = code == 671112495
    if old:
        nwave = 1
        waves = None
        rec = src.records([("t", "<i4"), ("rf", "u1"),
                           ("irt", "<f4", (nwave,))], n)
    else:
        nwave = src.u32()
        waves = src.array("<f4", nwave)
        rec = src.records([("t", "<i4"), ("rf", "u1"),
                           ("irt", "<f4", (nwave,)), ("ang", "<f4")], n)
    dims = [("number_wavelength", nwave), ("time", None)]
    variables = [
        scalar_i4("time_reference", timeref, _A_TIMEREF),
        scalar_i4("number_integrated_samples", _INTEGRATED_SAMPLES["irt"]),
        scalar_f4("minimum", vmin, [("units", "\u00b0C")]),
        scalar_f4("maximum", vmax, [("units", "\u00b0C")]),
    ]
    if waves is not None:
        variables.append(Variable(
            "frequencies", "f4", ("number_wavelength",),
            [("units", "um"), ("long_name", "channel center wavelength")],
            waves))
    variables.append(Variable("time", "i4", ("time",), _A_TIME, rec["t"]))
    if not old:
        el, az = decode_elevation_azimuth(rec["ang"])
        variables.append(Variable("elevation_angle", "f4", ("time",),
                                  _A_ELEV, el))
        variables.append(Variable("azimuth_angle", "f4", ("time",),
                                  _A_AZIM, az))
    variables.append(Variable("rain_flag", "i4", ("time",), _A_RAIN,
                              rain_bit(rec["rf"])))
    variables.append(Variable("IRR_data", "f4", ("time", "number_wavelength"),
                              [], rec["irt"]))
    return dims, variables


def write_met(src, kind):
    code = src.u32()
    n = src.u32()
    nsen = src.u8() if code == 599658944 else 0
    bounds = src.array("<f4", 6)
    extra = []
    fields = [("t", "<i4"), ("rf", "u1"), ("p", "<f4"), ("ta", "<f4"),
              ("rh", "<f4")]
    if nsen & 0x1:
        extra.append(("ws", src.array("<f4", 2)))
        fields.append(("ws", "<f4"))
    if nsen & 0x2:
        extra.append(("wd", src.array("<f4", 2)))
        fields.append(("wd", "<f4"))
    if nsen & 0x4:
        extra.append(("rr", src.array("<f4", 2)))
        fields.append(("rr", "<f4"))
    timeref = src.u32()
    rec = src.records(fields, n)
    limits = dict(extra)
    dims = [("time", None)]
    variables = [
        scalar_i4("number_integrated_samples", _INTEGRATED_SAMPLES["met"]),
        scalar_i4("time_reference", timeref, _A_TIMEREF),
        scalar_f4("minimum_P", bounds[0], [("units", "hPa")]),
        scalar_f4("maximum_P", bounds[1], [("units", "hPa")]),
        scalar_f4("minimum_T", bounds[2], [("units", "K")]),
        scalar_f4("maximum_T", bounds[3], [("units", "K")]),
        scalar_f4("minimum_H", bounds[4], [("units", "%")]),
        scalar_f4("maximum_H", bounds[5], [("units", "%")]),
    ]
    if "ws" in limits:
        variables += [
            scalar_f4("minimum_WS", limits["ws"][0], [("units", "km/h")]),
            scalar_f4("maximum_WS", limits["ws"][1], [("units", "km/h")]),
        ]
    if "wd" in limits:
        variables += [
            scalar_f4("minimum_WD", limits["wd"][0], [("units", "Deg")]),
            scalar_f4("maximum_WD", limits["wd"][1], [("units", "Deg")]),
        ]
    if "ws" in limits:
        variables.append(Variable("surface_wind_speed", "f4", ("time",),
                                  [("units", "km/h")], rec["ws"]))
    if "wd" in limits:
        variables.append(Variable("surface_wind_direction", "f4", ("time",),
                                  [("units", "Deg")], rec["wd"]))
    if "rr" in limits:
        variables += [
            scalar_f4("minimum_Rain_Rate", limits["rr"][0],
                      [("units", "mm/h")]),
            scalar_f4("maximum_Rain_Rate", limits["rr"][1],
                      [("units", "mm/h")]),
            Variable("surface_rain_rate", "f4", ("time",),
                     [("units", "mm/h")], rec["rr"]),
        ]
    variables += [
        Variable("time", "i4", ("time",), _A_TIME, rec["t"]),
        Variable("rain_flag", "i4", ("time",), _A_RAIN, rain_bit(rec["rf"])),
        Variable("env_pressure", "f4", ("time",), [("units", "hPa")],
                 rec["p"]),
        Variable("env_temperature", "f4", ("time",), [
            ("long_name", "environmental temperature"), ("units", "K")],
            rec["ta"]),
        Variable("env_relative_humidity", "f4", ("time",), [("units", "%")],
                 rec["rh"]),
    ]
    return dims, variables


def write_sta(src, kind):
    src.u32()
    n = src.u32()
    vmin = src.f32()
    vmax = src.f32()
    flags = src.array("<i4", 6)
    timeref = src.u32()
    rec = src.records([("t", "<i4"), ("rf", "u1"), ("v", "<f4", (6,))], n)
    enable = 0
    for bit, flag in enumerate(flags):
        if flag:
            enable |= 1 << bit
    names = ["Lifted_Index", "KO_Index", "TotalTotals_Index", "KI_Index",
             "Showalter_Index", "CAPE_Index"]
    dims = [("time", None)]
    variables = [
        scalar_i4("time_reference", timeref, _A_TIMEREF),
        scalar_f4("minimum_index", vmin, [("units", "K")]),
        scalar_f4("maximum_index", vmax, [("units", "K")]),
        scalar_i4("enable_flags", enable),
        scalar_i4("integrated_samples", 1),
        Variable("rain_flag", "i4", ("time",), _A_RAIN, rain_bit(rec["rf"])),
        Variable("time", "i4", ("time",), _A_TIME, rec["t"]),
    ]
    for i, name in enumerate(names):
        variables.append(Variable(name, "f4", ("time",), [("units", "K")],
                                  rec["v"][:, i]))
    return dims, variables


def write_blb(src, kind):
    src.u32()
    n = src.u32()
    nfreq = src.u32()
    tmin = src.array("<f4", nfreq)
    tmax = src.array("<f4", nfreq)
    timeref = src.u32()
    freq = src.array("<f4", nfreq)
    nang = src.u32()
    angs = src.array("<f4", nang)
    rec = src.records([("t", "<i4"), ("rf", "u1"),
                       ("tb", "<f4", (nfreq, nang + 1))], n)
    els, azs = decode_elevation_azimuth(angs)
    # The last column of each channel is the 0 degree ambient-target value.
    scan_angles = np.append(els, np.float32(0.0)).astype(np.float32)
    azimuth = np.full(n, azs[0] if nang else 0.0, dtype=np.float32)
    dims = [("time", None), ("number_frequencies", nfreq),
            ("number_scan_angles", nang + 1)]
    variables = [
        scalar_i4("time_reference", timeref, _A_TIMEREF),
        Variable("minimum_TBs", "f4", ("number_frequencies",),
                 [("units", "K")], tmin),
        Variable("maximum_TBs", "f4", ("number_frequencies",),
                 [("units", "K")], tmax),
        Variable("time", "i4", ("time",), _A_TIME, rec["t"]),
        Variable("azimuth_angle", "f4", ("time",), [
            ("long_name", "viewing azimuth angle"),
            ("units", "degrees (0 - 360)")], azimuth),
        Variable("rain_flag", "i4", ("time",), _A_RAIN, rain_bit(rec["rf"])),
        Variable("frequencies", "f4", ("number_frequencies",), _A_FREQ, freq),
        Variable("elevation_scan_angles", "f4", ("number_scan_angles",),
                 [("units", "degree (0-90)")], scan_angles),
        Variable("TBs", "f4",
                 ("time", "number_frequencies", "number_scan_angles"),
                 [("units", "K")], rec["tb"]),
    ]
    return dims, variables


def write_hkd(src, kind):
    src.u32()
    n = src.u32()
    timeref = src.u32()
    select_word = src.u32()
    select = select_word & 0xFF
    gps = select & 1
    temp = (select >> 1) & 1
    stab = (select >> 2) & 1
    flash = (select >> 3) & 1
    qual = (select >> 4) & 1
    status = (select >> 5) & 1
    fields = [("t", "<i4"), ("alarm", "u1")]
    if gps:
        fields += [("lon", "<f4"), ("lat", "<f4")]
    if temp:
        fields.append(("temps", "<f4", (4,)))
    if stab:
        fields.append(("stab", "<f4", (2,)))
    if flash:
        fields.append(("flash", "<u4"))
    if qual:
        fields.append(("qual", "<u4"))
    if status:
        fields.append(("status", "<u4"))
    rec = src.records(fields, n)
    dims = [("time", None)]
    variables = [
        scalar_i4("time_reference", timeref, _A_TIMEREF),
        scalar_i4("enable_flags", as_int32(select_word)),
        Variable("time", "i4", ("time",), _A_TIME, rec["t"]),
        Variable("alarm_flag", "i4", ("time",), [("Info", "0 = OK, 1 = Alarm")],
                 rec["alarm"].astype(np.int32)),
    ]
    if gps:
        variables += [
            Variable("GPS_longitude", "f4", ("time",), [], rec["lon"]),
            Variable("GPS_latitude", "f4", ("time",), [], rec["lat"]),
        ]
    if temp:
        names = ["ambient_Target1_temperature", "ambient_Target2_temperature",
                 "receiver1_temperature", "receiver2_temperature"]
        for i, name in enumerate(names):
            variables.append(Variable(name, "f4", ("time",), [("units", "K")],
                                      rec["temps"][:, i]))
    if stab:
        for i, name in enumerate(["stability_rec1", "stability_rec2"]):
            variables.append(Variable(name, "f4", ("time",), [("units", "K")],
                                      rec["stab"][:, i]))
    if flash:
        variables.append(Variable("flash_disk_capacity", "i4", ("time",), [],
                                  as_int32(rec["flash"])))
    if qual:
        variables.append(Variable("quality_flags", "i4", ("time",), [],
                                  as_int32(rec["qual"])))
    if status:
        variables.append(Variable("status_flags", "i4", ("time",), _A_STATUS,
                                  as_int32(rec["status"])))
    return dims, variables


def write_lv0(src, kind):
    src.u32()
    n = src.u32()
    master = src.i32()
    slave = src.i32()
    timeref = src.i32()
    nfreq = src.i32()
    freq = src.array("<f4", nfreq)
    nir = src.i32()
    waves = src.array("<f4", nir)
    lon = src.f32()
    lat = src.f32()
    alpha = src.array("<f4", nfreq)
    delt = src.array("<f4", nfreq)
    fields = [("t", "<i4"), ("ud", "<f4", (nfreq,)), ("el", "<f4"),
              ("az", "<f4"), ("tamb", "<f4"), ("flags", "<i4")]
    if slave != 0:
        # Slave ambient temperature and flags. The export has no variable
        # for them in the sample files, so they are read and not written.
        fields += [("tamb_slave", "<f4"), ("flags_slave", "<i4")]
    fields += [("gain", "<f4", (nfreq,)), ("tsys", "<f4", (nfreq,)),
               ("tn", "<f4", (nfreq,)), ("tenv", "<f4"), ("p", "<f4"),
               ("rh", "<f4"), ("irt", "<f4", (nir,))]
    rec = src.records(fields, n)
    dims = [("time", None), ("frequency", nfreq), ("IR_radiometers", nir)]
    variables = [
        scalar_i4("time_reference", timeref, _A_TIMEREF),
        scalar_i4("Master_ID", master, [("comment", "RPG-HATPRO")]),
        scalar_i4("Slave_ID", slave, [("comment", "NO INSTRUMENT")]),
        scalar_f4("lon", lon, [
            ("long_name", "GPS longitude"),
            ("units", "Degrees.Minutes East"),
            ("Format", "DDMM.mmmm, D=Degree, M=Minute")]),
        scalar_f4("lat", lat, [
            ("long_name", "GPS latitude"),
            ("units", "Degrees.Minutes North"),
            ("Format", "DDMM.mmmm, D=Degree, M=Minute")]),
        # The HATPRO export leaves the altitude unset.
        Variable("alt", "f4", (), [
            ("long_name", "station altitude"),
            ("units", "meters above mean sea level")]),
        Variable("time", "i4", ("time",), _A_TIME, rec["t"]),
        Variable("frequency", "f4", ("frequency",), _A_FREQ, freq),
        Variable("IR_wavelengths", "f4", ("IR_radiometers",), [
            ("long_name", "channel center wavelength"), ("units", "um")],
            waves),
        Variable("bb_temperature", "f4", ("time",), [
            ("long_name", "temperature of ambient blackbody target"),
            ("units", "K")], rec["tamb"]),
        Variable("status_flags", "i4", ("time",), _A_STATUS, rec["flags"]),
        Variable("env_pressure", "f4", ("time",), [
            ("long_name", "environmental (atmospheric) pressure"),
            ("units", "hPa")], rec["p"]),
        Variable("env_temperature", "f4", ("time",), [
            ("long_name", "environmental temperature"), ("units", "K")],
            rec["tenv"]),
        Variable("env_relative_humidity", "f4", ("time",), [
            ("long_name", "environmental relative humidity"), ("units", "%")],
            rec["rh"]),
        Variable("elevation_angle", "f4", ("time",), [
            ("long_name", "viewing_elevation angle"),
            ("comment", _A_ELEV[1][1]),
            ("units", "degrees")], rec["el"]),
        Variable("azimuth_angle", "f4", ("time",), [
            ("long_name", "viewing azimuth angle"), ("units", "degrees")],
            rec["az"]),
        Variable("IR_temperatures", "f4", ("time", "IR_radiometers"), [
            ("long_name", "infrared radiometer brightness temperature"),
            ("units", "C")], rec["irt"]),
        Variable("detector_voltages", "f4", ("time", "frequency"), [
            ("long_name",
             "voltages detected by the microwave radiometer channels"),
            ("units", "V")], rec["ud"]),
        Variable("alpha", "f4", ("frequency",), [
            ("long_name",
             "Non-Linearity / Dicke Switch Leakage calibration parameter"),
            ("units", "unitless")], alpha),
        Variable("DeltaT", "f4", ("frequency",), [
            ("long_name",
             "difference of Dicke Switch physical and radiometric temperature"),
            ("units", "Kelvin")], delt),
        Variable("gain", "f4", ("time", "frequency"), [
            ("long_name", "channel gain (sensitivity)"),
            ("units", "V / Radiance")], rec["gain"]),
        Variable("sys_noise_temperature", "f4", ("time", "frequency"), [
            ("long_name", "system noise temperature"),
            ("units", "Radiance")], rec["tsys"]),
        Variable("noise_diode_temperature", "f4", ("time", "frequency"), [
            ("long_name", "noise diode temperature"),
            ("units", "Radiance")], rec["tn"]),
    ]
    return dims, variables


_WRITERS = {
    "lwp": write_lwp,
    "iwv": write_iwv,
    "atn": write_atn,
    "brt": write_brt,
    "met": write_met,
    "tpc": write_tpc,
    "tpb": write_tpb,
    "hpc": write_hpc,
    "lpr": write_lpr,
    "irt": write_irt,
    "blb": write_blb,
    "sta": write_sta,
    "cbh": write_cbh,
    "blh": write_blh,
    "hkd": write_hkd,
    "lv0": write_lv0,
}


def latin1(text):
    '''Attribute text as Latin-1 bytes, written as one netCDF char string.'''
    return np.bytes_(text.encode("latin-1"))


def global_attributes(settings):
    attrs = []
    for key, name, leading_space in _GLOBAL_ATTRS:
        value = settings.get(key, "")
        if leading_space:
            value = " " + value
        attrs.append((name, value))
    return attrs


def write_netcdf(dest, dims, variables, settings):
    ds = netCDF4.Dataset(dest, "w", format="NETCDF3_CLASSIC")
    try:
        for name, size in dims:
            ds.createDimension(name, size)
        created = []
        for var in variables:
            v = ds.createVariable(var.name, var.dtype, var.dims)
            for key, value in var.attrs:
                v.setncattr(key, latin1(value))
            created.append((v, var))
        for name, value in global_attributes(settings):
            ds.setncattr(name, latin1(value))
        for v, var in created:
            if var.data is None:
                continue
            if var.dims:
                v[:] = np.asarray(var.data, dtype=var.dtype)
            else:
                v.assignValue(np.asarray(var.data, dtype=var.dtype))
    finally:
        ds.close()


def output_path_for(src_path, out_dir):
    name = os.path.basename(src_path) + ".NC"
    if out_dir:
        return os.path.join(out_dir, name)
    return src_path + ".NC"


def convert_file(src_path, out_dir, settings):
    '''Convert one binary file. Returns the netCDF path.'''
    src = BinaryFile(src_path)
    if len(src.buf) < 4:
        raise EOFError("%s ended early" % src_path)
    code = int(np.frombuffer(src.buf, "<u4", 1, 0)[0])
    kind = _CODE_WRITER.get(code)
    if kind is None:
        raise ValueError("file code %d has no netCDF layout" % code)
    dims, variables = _WRITERS[kind](src, kind)
    dest = output_path_for(src_path, out_dir)
    try:
        write_netcdf(dest, dims, variables, settings)
    except Exception:
        if os.path.exists(dest):
            os.remove(dest)
        raise
    return dest


def iter_inputs(paths):
    files = []
    for path in paths:
        if os.path.isdir(path):
            names = sorted(os.listdir(path))
            for name in names:
                if name.startswith("."):
                    continue
                upper = name.upper()
                if upper.endswith(_SKIP_SUFFIXES):
                    continue
                full = os.path.join(path, name)
                if os.path.isfile(full):
                    files.append(full)
        elif os.path.isfile(path):
            files.append(path)
        else:
            raise IOError("no such file or directory: %s" % path)
    return files


def read_settings(path):
    '''Read "key = value" lines. Keys follow the Local Settings fields.'''
    known = set(key for key, _name, _space in _GLOBAL_ATTRS)
    settings = {}
    with open(path, "r", encoding="utf-8") as f:
        for number, raw in enumerate(f, 1):
            text = raw.strip()
            if not text or text.startswith("#"):
                continue
            if "=" not in text:
                raise ValueError("%s line %d: expected key = value"
                                 % (path, number))
            key, value = text.split("=", 1)
            key = key.strip().lower()
            if key not in known:
                raise ValueError("%s line %d: unknown key %s"
                                 % (path, number, key))
            settings[key] = value.strip()
    return settings


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Convert RPG HATPRO binary files to netCDF (.NC).")
    parser.add_argument("paths", nargs="+",
                        help="Binary files, or a directory of one day")
    parser.add_argument("-o", "--output",
                        help="Directory for the .NC files. "
                             "Default: the directory of each binary file")
    parser.add_argument("--settings",
                        help="Text file with Local Settings, key = value")
    parser.add_argument("--station", help="Station name (radiometer_location)")
    parser.add_argument("--system", help="Radiometer system. "
                                         "Default: RPG-HATPRO")
    parser.add_argument("--serial", help="Serial number")
    parser.add_argument("--altitude", help="Station altitude, as text")
    parser.add_argument("--longitude", help="Station longitude, as text")
    parser.add_argument("--latitude", help="Station latitude, as text")
    parser.add_argument("--comments", help="Comments")
    parser.add_argument("--radiometer-software", dest="radiometer_software",
                        help="Radiometer software version")
    parser.add_argument("--host-software", dest="host_software",
                        help="Host PC software version")
    parser.add_argument("--convention", help="netCDF convention. "
                                             "Default: CF-1.0")
    args = parser.parse_args(argv)

    settings = dict(_DEFAULT_SETTINGS)
    if args.settings:
        try:
            settings.update(read_settings(args.settings))
        except (IOError, OSError, ValueError) as exc:
            parser.error(str(exc))
    for key, _name, _space in _GLOBAL_ATTRS:
        value = getattr(args, key)
        if value is not None:
            settings[key] = value
    for key, value in settings.items():
        try:
            value.encode("latin-1")
        except UnicodeEncodeError:
            parser.error("%s holds characters outside Latin-1: %r"
                         % (key, value))

    if args.output and not os.path.isdir(args.output):
        os.makedirs(args.output)
    written = 0
    failed = 0
    for path in iter_inputs(args.paths):
        try:
            dest = convert_file(path, args.output, settings)
        except ValueError as exc:
            print("skip %s: %s" % (path, exc), file=sys.stderr)
            continue
        except (EOFError, IOError, OSError, RuntimeError) as exc:
            print("fail %s: %s" % (path, exc), file=sys.stderr)
            failed += 1
            continue
        written += 1
        print("%s -> %s" % (path, dest))
    if written == 0 or failed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
