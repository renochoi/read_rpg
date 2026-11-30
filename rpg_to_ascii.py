#!/usr/bin/env python3
'''
Created on 30 Nov 2026

@author: Reno Choi (renochoi@korea.kr)

HISTORY:
        0.1 (30-Nov-2026): Convert HATPRO binary products to the ASCII
                layout in Appendix B of the 2015 manual. SPC uses the BRT
                layout (file code 666667) and ATS uses the ATN layout
                (file code 7757565). The rain column is bit 0 of the
                one-byte flag. BLB mode is bits 6 and 7 of that byte.
                LV0 channel gain is written in mV/K.

DESCRIPTION: Write one HATPRO binary file as text with the extension .ASC.
        The text is the Appendix B form of the Appendix A record: a commented
        header, then one sample per line (several lines for LV0, BLB and the
        humidity-profile relative-humidity block). Fields are separated by
        commas. Lines end with CR/LF, and the degree sign is the single
        Latin-1 byte, as in the files written by the HATPRO software.

        The sample count, minima, maxima, frequencies and altitudes come
        from the binary header. Nothing is recomputed from brightness
        temperatures. SPC and ATS keep the titles "# BRT File" and
        "# ATN File", which is what the HATPRO export writes.

        The rain flag in the manual is the least significant bit of an
        8-bit value (r in 000yyxxr). The ASCII column is that bit. The
        quality bits are not written. On a BLB scan the same byte also
        holds the quadrant: bits 6 and 7 are 00 for the 1st quadrant,
        10 for the 2nd, 01 for an average of both, and 11 for two
        independent scans. Those four states are written as mode 0, 1, 2
        and 3.

        LV0 gain in the binary is V/K. The ASCII column is mV/K.
        A master id of 3 is commented R and a slave id of 0 is commented N,
        as in the sample files. Longitude and latitude are the decimal
        degrees stored in the file, with a degrees-minutes-seconds note
        truncated to the whole second.

        The relative-humidity block of an HPC file (code 117343673) is
        written after the absolute-humidity block. Its minimum and maximum
        are printed. Some HATPRO exports leave those two comment lines blank.

HOW TO USE:
        From this directory, or with the script path:

        python rpg_to_ascii.py /path/to/220612.BRT
        python rpg_to_ascii.py /path/to/230614.SPC /path/to/230614.ATS
        python rpg_to_ascii.py /path/to/day_directory
        python rpg_to_ascii.py -o /path/to/output /path/to/day_directory

        A directory is scanned one level deep. Existing .ASC, .NC and .BUF
        files are left alone. Each binary name gains the suffix .ASC, so
        220612.BRT becomes 220612.BRT.ASC and 220612.CMP.TPC becomes
        220612.CMP.TPC.ASC. Without -o the text file is written next to
        the binary. An existing .ASC at that path is replaced.

        Supported names: BRT, SPC, ATN, ATS, IWV, LWP, MET, TPC, CMP.TPC,
        TPB, HPC, LPR, IRT, BLB, STA, CBH, BLH, HKD, LV0.

REFERENCE: RPG_MWR_STD_Software_Manual 2015, Appendix A (binary) and
        Appendix B (ASCII). Section 4.18 describes the .ASC suffix.

'''
import argparse
import os
import struct
import sys
from datetime import datetime, timedelta


T0 = datetime(2001, 1, 1)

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


class BinaryFile(object):
    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")

    def close(self):
        self.f.close()

    def _take(self, n):
        buf = self.f.read(n)
        if len(buf) != n:
            raise EOFError("%s ended early" % self.path)
        return buf

    def u32(self):
        return struct.unpack("<I", self._take(4))[0]

    def i32(self):
        return struct.unpack("<i", self._take(4))[0]

    def f32(self):
        return struct.unpack("<f", self._take(4))[0]

    def u8(self):
        return self._take(1)[0]

    def f32s(self, n):
        if n == 0:
            return []
        return list(struct.unpack("<%df" % n, self._take(4 * n)))

    def i32s(self, n):
        if n == 0:
            return []
        return list(struct.unpack("<%di" % n, self._take(4 * n)))


class AsciiFile(object):
    def __init__(self, path):
        self.path = path
        self.f = open(path, "wb")

    def close(self):
        self.f.close()

    def line(self, text):
        self.f.write(text.encode("latin-1") + b"\r\n")


def decode_elevation_azimuth(ang):
    '''Split one RPG angle into elevation and azimuth, in degrees.

    A plain elevation, with absolute value below 1000, is that elevation
    and azimuth 0. Larger values use Ang = sign(El) * (|El| + 1000*Az).
    When the elevation is at least 100 degrees the stored value is
    increased by 1000000 and the elevation inside the formula is El - 100.
    '''
    x = float(ang)
    offset = 0.0
    if x >= 1000000.0:
        offset = 100.0
        x -= 1000000.0
    elif x <= -1000000.0:
        offset = -100.0
        x += 1000000.0
    sign = 1.0 if x >= 0.0 else -1.0
    azimuth = (abs(x) // 100.0) / 10.0
    elevation = x - sign * azimuth * 1000.0 + offset
    return elevation, azimuth


def rain_bit(flag):
    '''Least significant bit of the manual rain flag 000yyxxr.'''
    return flag & 1


def blb_rain_mode(flag):
    '''Rain is bit 1. Bits 6 and 7 select the quadrant (manual A13b).'''
    rain = flag & 1
    bit6 = (flag >> 5) & 1
    bit7 = (flag >> 6) & 1
    mode = bit6 + 2 * bit7
    return rain, mode


def fmt_time(seconds):
    t = T0 + timedelta(seconds=int(seconds))
    return "%02d , %02d , %02d , %02d , %02d , %02d" % (
        t.year % 100, t.month, t.day, t.hour, t.minute, t.second)


def csv(items):
    return " , ".join(items)


def nums(values, spec):
    return csv(format(v, spec) for v in values)


def dms_comment(degrees, latitude):
    '''Decimal degrees to a truncated degrees-minutes-seconds note.'''
    sign = 1.0 if degrees >= 0.0 else -1.0
    x = abs(float(degrees))
    deg = int(x)
    minutes_float = (x - deg) * 60.0
    minutes = int(minutes_float)
    seconds = int((minutes_float - minutes) * 60.0)
    if latitude:
        hemi = "N" if sign > 0 else "S"
    else:
        hemi = "E" if sign > 0 else "W"
    return '%d°%02d\'%02d" %s' % (deg, minutes, seconds, hemi)


def id_note(value, master):
    '''Single-letter note used by the HATPRO LV0 export.'''
    if value == 0:
        return "N"
    if value == 3:
        return "R"
    if master:
        return "R"
    return "N"


def retrieval_note(retrieval, attenuation=False):
    text = "%d   # Retrieval Algorithm (0=LR, 1=QR, 2=NN" % retrieval
    if attenuation:
        text += ", 3=Tmr"
    return text + ")"


def write_time_row(out, seconds, rain, values):
    fields = [fmt_time(seconds), "%d" % rain]
    fields.extend(values)
    out.line(csv(fields))


def write_brt(src, out):
    code = src.u32()
    n = src.u32()
    timeref = src.u32()
    nfreq = src.u32()
    freq = src.f32s(nfreq)
    fmin = src.f32s(nfreq)
    fmax = src.f32s(nfreq)
    title = "# BRT File"
    out.line(title)
    out.line("%d   # Number of Samples" % n)
    out.line("%d   # Time Reference (1=UTC, 0=Local)" % timeref)
    out.line("%d   # Number of Frequencies" % nfreq)
    out.line(nums(freq, ".3f") + "   # Frequencies")
    out.line(nums(fmin, "6.2f") + "   # Minimum BRT Values in File [K]")
    out.line(nums(fmax, "6.2f") + "   # Maximum BRT Values in File [K]")
    out.line("# Ye , Mo , Da , Ho , Mi , Se , Rain Flag , "
             "TB(F1) [K] , ... , TB(F%d) [K] , Elev. Ang [°] , Azi. Ang [°]"
             % nfreq)
    for _ in range(n):
        seconds = src.i32()
        rain = rain_bit(src.u8())
        tb = src.f32s(nfreq)
        el, az = decode_elevation_azimuth(src.f32())
        values = [format(v, "6.2f") for v in tb]
        values.append(format(el, "6.2f"))
        values.append(format(az, "6.2f"))
        write_time_row(out, seconds, rain, values)
    return n


def write_atn(src, out):
    src.u32()
    n = src.u32()
    timeref = src.u32()
    retrieval = src.u32()
    nfreq = src.u32()
    freq = src.f32s(nfreq)
    fmin = src.f32s(nfreq)
    fmax = src.f32s(nfreq)
    out.line("# ATN File")
    out.line("%d   # Number of Samples" % n)
    out.line("%d   # Time Reference (1=UTC, 0=Local)" % timeref)
    out.line(retrieval_note(retrieval, attenuation=True))
    out.line("%d   # Number of Frequencies" % nfreq)
    out.line(nums(freq, ".3f") + "   # Frequencies")
    out.line(nums(fmin, "6.2f") + "   # Minimum ATN Values in File [dB]")
    out.line(nums(fmax, "6.2f") + "   # Maximum ATN Values in File [dB]")
    out.line("# Ye , Mo , Da , Ho , Mi , Se , Rain Flag , "
             "Attn F1 [dB] , ... , Attn F%d [dB] , Elev. Ang [°] , Azi. Ang [°]"
             % nfreq)
    for _ in range(n):
        seconds = src.i32()
        rain = rain_bit(src.u8())
        att = src.f32s(nfreq)
        el, az = decode_elevation_azimuth(src.f32())
        values = [format(v, "6.2f") for v in att]
        values.append(format(el, "6.2f"))
        values.append(format(az, "6.2f"))
        write_time_row(out, seconds, rain, values)
    return n


def write_scalar_angle(src, out, title, value_name, value_spec, header_spec):
    src.u32()
    n = src.u32()
    vmin = src.f32()
    vmax = src.f32()
    timeref = src.u32()
    retrieval = src.u32()
    out.line(title)
    out.line("%d   # Number of Samples" % n)
    out.line(("%s   # Minimum " % format(vmin, header_spec)) + value_name)
    out.line(("%s   # Maximum " % format(vmax, header_spec)) + value_name)
    out.line("%d   # Time Reference (1=UTC, 0=Local)" % timeref)
    out.line(retrieval_note(retrieval))
    out.line("# Ye , Mo , Da , Ho , Mi , Se , Rain Flag , %s , "
             "Elev. Ang [°] , Azi. Ang [°]" % value_name)
    for _ in range(n):
        seconds = src.i32()
        rain = rain_bit(src.u8())
        value = src.f32()
        el, az = decode_elevation_azimuth(src.f32())
        write_time_row(out, seconds, rain, [
            format(value, value_spec),
            format(el, "6.2f"),
            format(az, "6.3f"),
        ])
    return n


def write_lwp(src, out):
    return write_scalar_angle(
        src, out, "# LWP File", "LWP [g/m^2]", "6.1f", ".1f")


def write_iwv(src, out):
    return write_scalar_angle(
        src, out, "# IWV File", "IWV [kg/m^2]", "8.4f", ".4f")


def write_profile(src, out, title, symbol, unit, value_spec, header_spec):
    src.u32()
    n = src.u32()
    vmin = src.f32()
    vmax = src.f32()
    timeref = src.u32()
    retrieval = src.u32()
    nalt = src.u32()
    alts = src.i32s(nalt)
    out.line(title)
    out.line("%d   # Number of Samples" % n)
    out.line("%s   # Minimum %s in File" % (format(vmin, header_spec), unit))
    out.line("%s   # Maximum %s in File" % (format(vmax, header_spec), unit))
    out.line("%d   # Time Reference (1=UTC, 0=Local)" % timeref)
    out.line(retrieval_note(retrieval))
    out.line("%d   # Number of Altitude Levels" % nalt)
    out.line(", ".join(str(a) for a in alts) + "  # Altitude Levels")
    out.line("# Ye , Mo , Da , Ho , Mi , Se , Rain Flag , "
             "%s(H1) [%s] , %s(H2) [%s] , ... , %s(Hn) [%s]"
             % (symbol, unit, symbol, unit, symbol, unit))
    for _ in range(n):
        seconds = src.i32()
        rain = rain_bit(src.u8())
        prof = src.f32s(nalt)
        write_time_row(out, seconds, rain, [format(v, value_spec) for v in prof])
    return n, nalt


def write_tpc(src, out):
    write_profile(src, out, "# TPC File", "T", "K", "6.1f", ".1f")
    return None


def write_tpb(src, out):
    write_profile(src, out, "# TPB File", "T", "K", "6.1f", ".1f")


def write_lpr(src, out):
    write_profile(src, out, "# LPR File (Liquid Water Profiles)", "L", "g/m^3",
                  "6.3f", ".1f")


def write_hpc(src, out):
    code = src.u32()
    n = src.u32()
    vmin = src.f32()
    vmax = src.f32()
    timeref = src.u32()
    retrieval = src.u32()
    nalt = src.u32()
    alts = src.i32s(nalt)
    out.line("# HPC File")
    out.line("%d   # Number of Samples" % n)
    out.line("%s g/m^3   # Minimum absolute Humidity in File" % format(vmin, "6.2f"))
    out.line("%s g/m^3   # Maximum absolute Humidity in File" % format(vmax, "6.2f"))
    out.line("%d   # Time Reference (1=UTC, 0=Local)" % timeref)
    out.line(retrieval_note(retrieval))
    out.line("%d   # Number of Altitude Levels" % nalt)
    out.line(", ".join(str(a) for a in alts) + "  # Altitude Levels")
    col = ("# Ye , Mo , Da , Ho , Mi , Se , Rain Flag , "
           "H(H1) [g/m^3] , H(H2) [g/m^3] , ... , H(Hn) [g/m^3]")
    out.line(col)
    for _ in range(n):
        seconds = src.i32()
        rain = rain_bit(src.u8())
        prof = src.f32s(nalt)
        write_time_row(out, seconds, rain, [format(v, "6.2f") for v in prof])
    if code == 117343673:
        rhmin = src.f32()
        rhmax = src.f32()
        out.line("%s   # Minimum relative Humidity in File" % format(rhmin, "6.2f"))
        out.line("%s   # Maximum relative Humidity in File" % format(rhmax, "6.2f"))
        out.line("# Ye , Mo , Da , Ho , Mi , Se , Rain Flag , "
                 "H(H1) [%] , H(H2) [%] , ... , H(Hn) [%]")
        for _ in range(n):
            seconds = src.i32()
            rain = rain_bit(src.u8())
            prof = src.f32s(nalt)
            write_time_row(out, seconds, rain, [format(v, "6.1f") for v in prof])


def write_height(src, out, title, symbol, unit):
    src.u32()
    n = src.u32()
    vmin = src.f32()
    vmax = src.f32()
    timeref = src.u32()
    out.line(title)
    out.line("%d   # Number of Samples" % n)
    out.line("%s   # Minimum %s in File" % (format(vmin, "6.1f"), symbol))
    out.line("%s   # Maximum %s in File" % (format(vmax, "6.1f"), symbol))
    out.line("%d   # Time Reference (1=UTC, 0=Local)" % timeref)
    note = "# Ye , Mo , Da , Ho , Mi , Se , Rain Flag , %s [%s]" % (symbol, unit)
    if symbol == "BLH":
        note += " (neg.: instable, pos.: stable)"
    out.line(note)
    for _ in range(n):
        seconds = src.i32()
        rain = rain_bit(src.u8())
        value = src.f32()
        write_time_row(out, seconds, rain, [format(value, "6.1f")])
    return n


def write_cbh(src, out):
    return write_height(src, out, "# CBH (Cloud Base Height) File", "CBH", "m")


def write_blh(src, out):
    return write_height(src, out, "# BLH (Boundary Layer Height) File", "BLH", "m")


def write_irt(src, out):
    code = src.u32()
    n = src.u32()
    vmin = src.f32()
    vmax = src.f32()
    timeref = src.u32()
    old = code == 671112495
    if old:
        nfreq = 1
        waves = []
    else:
        nfreq = src.u32()
        waves = src.f32s(nfreq)
    out.line("# IRT File")
    out.line("%d   # Number of Samples" % n)
    out.line("%s   # Minimum IRT in File" % format(vmin, ".3f"))
    out.line("%s   # Maximum IRT in File" % format(vmax, ".3f"))
    out.line("%d   # Time Reference (1=UTC, 0=Local)" % timeref)
    out.line("%d   # Number of IRRs" % nfreq)
    if waves:
        out.line(nums(waves, ".2f") + "   # Wavelengths [um]")
    names = ", ".join("IRT%d" % (i + 1) for i in range(nfreq))
    if old:
        out.line("# Ye , Mo , Da , Ho , Mi , Se , Rain Flag , " + names)
    else:
        out.line("# Ye , Mo , Da , Ho , Mi , Se , Rain Flag , %s , "
                 "Elev. Ang [°] , Azi. Ang [°]" % names)
    for _ in range(n):
        seconds = src.i32()
        rain = rain_bit(src.u8())
        temps = src.f32s(nfreq)
        values = [format(v, "8.3f") for v in temps]
        if not old:
            el, az = decode_elevation_azimuth(src.f32())
            values.append(format(el, "6.3f"))
            values.append(format(az, "6.3f"))
        write_time_row(out, seconds, rain, values)
    return n


def write_met(src, out):
    code = src.u32()
    n = src.u32()
    if code == 599658944:
        nsen = src.u8()
    else:
        nsen = 0
    bounds = [("P", "hPa", src.f32(), src.f32())]
    # The three surface sensors are always present. The byte adds the rest.
    bounds.append(("T", "K", src.f32(), src.f32()))
    bounds.append(("RH", "%", src.f32(), src.f32()))
    extras = []
    if nsen & 0x1:
        extras.append("Wind Speed")
        bounds.append(("WS", "km/h", src.f32(), src.f32()))
    if nsen & 0x2:
        extras.append("Wind Direction")
        bounds.append(("WD", "°", src.f32(), src.f32()))
    if nsen & 0x4:
        extras.append("Rain Rate")
        bounds.append(("RR", "mm/h", src.f32(), src.f32()))
    timeref = src.u32()
    n_extra = bin(nsen).count("1")
    if n_extra == 0:
        sensor_note = "in addition to P, T, H"
    else:
        sensor_note = ", ".join(extras)
    out.line("# MET File")
    out.line("%d   # Number of Samples" % n)
    out.line("%d    # Number of additional Sensors (%s)" % (n_extra, sensor_note))
    labels = {
        "P": ("Minimum Pressure Value in File [hPa]",
              "Maximum Pressure Value in File [hPa]"),
        "T": ("Minimum Temperature Value in File [K]",
              "Maximum Temperature Value in File [K]"),
        "RH": ("Minimum Rel. Humidity in File",
               "Maximum Rel. Humidity in File"),
        "WS": ("Minimum Wind Speed in File",
               "Maximum Wind Speed in File"),
        "WD": ("Minimum Wind Direction in File",
               "Maximum Wind Direction in File"),
        "RR": ("Minimum Rain Rate in File",
               "Maximum Rain Rate in File"),
    }
    for key, _unit, lo, hi in bounds:
        lo_label, hi_label = labels[key]
        out.line("%s   # %s" % (format(lo, ".1f"), lo_label))
        out.line("%s   # %s" % (format(hi, ".1f"), hi_label))
    out.line("%d   # Time Reference (1=UTC, 0=Local)" % timeref)
    col = "# Ye , Mo , Da , Ho , Mi , Se , Rain Flag , P [hPa] , T [K] , RH"
    if nsen & 0x1:
        col += " , WS[km/h]"
    if nsen & 0x2:
        col += " , WD[°]"
    if nsen & 0x4:
        col += " , RR[mm/h]"
    out.line(col)
    for _ in range(n):
        seconds = src.u32()
        rain = rain_bit(src.u8())
        values = [src.f32(), src.f32(), src.f32()]
        if nsen & 0x1:
            values.append(src.f32())
        if nsen & 0x2:
            values.append(src.f32())
        if nsen & 0x4:
            values.append(src.f32())
        write_time_row(out, seconds, rain, [format(v, "6.1f") for v in values])
    return n


def write_sta(src, out):
    src.u32()
    n = src.u32()
    vmin = src.f32()
    vmax = src.f32()
    flags = src.i32s(6)
    timeref = src.u32()
    names = ["LI", "KOI", "TTI", "KI", "SI", "CAPE"]
    units = ["K", "K", "K", "K", "K", "J/kg"]
    out.line("# Stability Indices File")
    out.line("%d   # Number of Samples" % n)
    out.line("%s   # Minimum Index in File" % format(vmin, ".1f"))
    out.line("%s   # Maximum Index in File" % format(vmax, ".1f"))
    for name, flag in zip(names, flags):
        out.line("%d   # %s Flag (1=available, 0=not available)" % (flag, name))
    out.line("%d   # Time Reference (1=UTC, 0=Local)" % timeref)
    present = [i for i, flag in enumerate(flags) if flag]
    col_names = ", ".join("%s [%s]" % (names[i], units[i]) for i in present)
    out.line("# Ye , Mo , Da , Ho , Mi , Se , Rain Flag , " + col_names)
    for _ in range(n):
        seconds = src.i32()
        rain = rain_bit(src.u8())
        # The file stores one float per index, including indices flagged 0.
        stored = src.f32s(6)
        values = [format(stored[i], "6.1f") for i in present]
        out.line(csv([fmt_time(seconds), "%d" % rain] + values) + " ,")
    return n


def write_blb(src, out):
    src.u32()
    n = src.u32()
    nfreq = src.u32()
    fmin = src.f32s(nfreq)
    fmax = src.f32s(nfreq)
    timeref = src.u32()
    freq = src.f32s(nfreq)
    nang = src.u32()
    angs = src.f32s(nang)
    els = []
    azs = []
    for ang in angs:
        el, az = decode_elevation_azimuth(ang)
        els.append(el)
        azs.append(az)
    azimuth = azs[0] if azs else 0.0
    out.line("# BLB File")
    out.line("%d   # Number of Samples" % n)
    out.line(" ".join(format(v, ".3f") for v in fmin)
             + "  # Minimum Temperatures in File")
    out.line(" ".join(format(v, ".3f") for v in fmax)
             + "  # Maximum Temperatures in File")
    out.line("%d   # Time Reference (1=UTC, 0=Local)" % timeref)
    out.line("%d   # Number of Frequencies" % nfreq)
    out.line(" ".join(format(v, ".3f") for v in freq) + "   # Frequencies [GHz]")
    out.line("%d   # Number of Elevation Angles" % nang)
    out.line(" ".join(format(v, ".1f") for v in els) + "   # Elevation Angles [°]")
    out.line("%s   # Azimuth Angle [°]" % format(azimuth, ".1f"))
    angle_names = ", ".join("TB[%s°]" % format(el, ".1f") for el in els)
    out.line("# F [GHz] , %s , TB[0°]" % angle_names)
    out.line("# Ye , Mo , Da , Ho , Mi , Se , Rain Flag , BLB Mode"
             "   # BLBMode: 0=1st quadrant, 1=2nd quadrant, "
             "2=averaged, 3=two independent scans")
    for _ in range(n):
        seconds = src.i32()
        rain, mode = blb_rain_mode(src.u8())
        raw = src.f32s(nfreq * (nang + 1))
        out.line(csv([fmt_time(seconds), "%d" % rain, "%d" % mode]))
        out.line("# F [GHz] , TB(90°) , ... , TB(0°)")
        for ch in range(nfreq):
            row = raw[ch * (nang + 1):(ch + 1) * (nang + 1)]
            out.line(csv([format(freq[ch], ".2f")]
                         + [format(v, "6.2f") for v in row]))
    return n


def write_hkd(src, out):
    src.u32()
    n = src.u32()
    timeref = src.u32()
    select = src.u32() & 0xFF
    gps = select & 1
    temp = (select >> 1) & 1
    stab = (select >> 2) & 1
    flash = (select >> 3) & 1
    qual = (select >> 4) & 1
    status = (select >> 5) & 1
    out.line("# HKD File")
    out.line("%d   # Number of Samples" % n)
    out.line("%d   # Time Reference (1=UTC, 0=Local)" % timeref)
    out.line("%d   # 0=GPS position not recorded, 1=GPS position recorded" % gps)
    out.line("%d   # 0=receiver / ambient temperatures not recorded, "
             "1=receiver / ambient temperatures recorded" % temp)
    out.line("%d   # 0=receiver stability not recorded, "
             "1=receiver stability recorded" % stab)
    out.line("%d   # 0=Flash Disk capacity not recorded, "
             "1=Flash Disk capacity recorded" % flash)
    out.line("%d   # 0=quality flags not recorded, 1=quality flags recorded" % qual)
    out.line("%d   # 0=instrument status flags not recorded, "
             "1=instrument status flags recorded" % status)
    out.line("#Ye,Mo,Da,Ho,Mi,Se,AF, GPS Long. , GPS Lat. ,"
             "TAmb1,TAmb2,TRec1,TRec2,SRec1,SRec2,Flash D,Quality Flags,Status Flags")
    for _ in range(n):
        seconds = src.u32()
        alarm = src.u8()
        if gps:
            lon = src.f32()
            lat = src.f32()
        else:
            lon = 0.0
            lat = 0.0
        if temp:
            amb = src.f32s(4)
        else:
            amb = [0.0, 0.0, 0.0, 0.0]
        if stab:
            stability = src.f32s(2)
        else:
            stability = [0.0, 0.0]
        if flash:
            capacity = src.u32()
            flash_text = "%07d" % capacity if capacity < 10000000 else str(capacity)
        else:
            flash_text = "0000000"
        if qual:
            quality = src.u32()
        else:
            quality = 0
        if status:
            flags = src.u32()
        else:
            flags = 0
        t = T0 + timedelta(seconds=int(seconds))
        out.line(
            " %02d,%02d,%02d,%02d,%02d,%02d,%d , %10.4f,%10.4f,%s,%s,%s"
            % (t.year % 100, t.month, t.day, t.hour, t.minute, t.second,
               alarm, lon, lat,
               ",".join(format(v, ".1f") for v in amb),
               ",".join(format(v, ".3f") for v in stability),
               flash_text)
            + ",%08X,%08X" % (quality, flags))
    return n


def write_lv0(src, out):
    src.u32()
    n = src.u32()
    master = src.i32()
    slave = src.i32()
    timeref = src.i32()
    nfreq = src.i32()
    freq = src.f32s(nfreq)
    nir = src.i32()
    waves = src.f32s(nir)
    lon = src.f32()
    lat = src.f32()
    alpha = src.f32s(nfreq)
    delt = src.f32s(nfreq)
    out.line("# LV0 File")
    out.line("%d   # Number of Samples" % n)
    out.line("%d   # Master ID: %s" % (master, id_note(master, True)))
    out.line("%d   # Slave ID: %s" % (slave, id_note(slave, False)))
    out.line("%d   # Time Reference (1=UTC, 0=Local)" % timeref)
    out.line("%d   # Number of Frequencies" % nfreq)
    out.line(nums(freq, ".3f") + "   # Frequencies [GHz]")
    out.line("%d   # Number of IR Channels" % nir)
    if waves:
        out.line(nums(waves, ".1f") + "   # IR Wavelengths [um]")
    out.line("%s   # GPS Longitude: %s" % (format(lon, ".6f"), dms_comment(lon, False)))
    out.line("%s   # GPS Latitude: %s" % (format(lat, ".6f"), dms_comment(lat, True)))
    out.line(nums(alpha, ".4f")
             + "   # Alpha[]: Nonlinearity Factors or Dicke Switch Leakage")
    out.line(nums(delt, "5.2f")
             + "   # DelT[]: Difference [K] of Dicke Switch Physical "
               "and Radiometric Temperature (Tr-Tp)")
    head = ("# Ye , Mo , Da , Ho , Mi , Se , Elev[°] , Azi[°] , Tamb[K] , "
            "Tenv[K] , P[hPa] , RH[%] , IRT[°C] , Dig.Flags")
    for _ in range(n):
        seconds = src.i32()
        ud = src.f32s(nfreq)
        el = src.f32()
        az = src.f32()
        tamb = src.f32()
        flags = src.i32()
        if slave != 0:
            src.f32()
            src.i32()
        gain = src.f32s(nfreq)
        tsys = src.f32s(nfreq)
        tn = src.f32s(nfreq)
        tenv = src.f32()
        pressure = src.f32()
        rh = src.f32()
        irt = src.f32s(nir)
        irt_value = irt[0] if irt else 0.0
        out.line(head)
        out.line(csv([
            fmt_time(seconds),
            format(el, "5.1f"),
            format(az, "5.1f"),
            format(tamb, "6.2f"),
            format(tenv, "6.2f"),
            format(pressure, "6.1f"),
            format(rh, "5.1f"),
            format(irt_value, "6.1f"),
            "%d" % flags,
        ]))
        out.line(nums(ud, ".4f") + "   # Detector Voltages Ud[V]")
        out.line(nums([g * 1000.0 for g in gain], ".4f")
                 + "   # Channel Gain G[mV/K]")
        out.line(nums(tsys, "6.1f") + "   # Channel System Noise Temp. Tsys[K]")
        out.line(nums(tn, "6.1f") + "   # Channel Noise Diode Temp. Tn[K]")
    return n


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


def output_path_for(src_path, out_dir):
    name = os.path.basename(src_path) + ".ASC"
    if out_dir:
        return os.path.join(out_dir, name)
    return src_path + ".ASC"


def convert_file(src_path, out_dir):
    '''Convert one binary file. Returns the ASCII path and the sample count.'''
    src = BinaryFile(src_path)
    try:
        code = struct.unpack("<I", src.f.read(4))[0]
        src.f.seek(0)
        kind = _CODE_WRITER.get(code)
        if kind is None:
            raise ValueError("file code %d has no ASCII layout" % code)
        dest = output_path_for(src_path, out_dir)
        out = AsciiFile(dest)
        try:
            _WRITERS[kind](src, out)
        finally:
            out.close()
    finally:
        src.close()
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


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Convert RPG HATPRO binary files to ASCII (.ASC).")
    parser.add_argument("paths", nargs="+",
                        help="Binary files, or a directory of one day")
    parser.add_argument("-o", "--output",
                        help="Directory for the .ASC files. "
                             "Default: the directory of each binary file")
    args = parser.parse_args(argv)
    if args.output and not os.path.isdir(args.output):
        os.makedirs(args.output)
    written = 0
    failed = 0
    for path in iter_inputs(args.paths):
        try:
            dest = convert_file(path, args.output)
        except ValueError as exc:
            print("skip %s: %s" % (path, exc), file=sys.stderr)
            continue
        except (EOFError, IOError, OSError) as exc:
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
