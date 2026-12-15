"""What the computer is PLAYING (Windows WASAPI loopback through plain ctypes, nothing to install). Not the microphone.

  with Loop() as speakers:
      samples = speakers.read()     # float32 mono at speakers.sr: everything played since the last read"""
import ctypes
import time
from ctypes import (HRESULT, POINTER, WINFUNCTYPE, Structure, byref, c_float, c_int64, c_ubyte, c_uint32, c_ulong, c_ushort,
                    c_void_p)

import numpy as np

ole = ctypes.OleDLL('ole32')


class GUID(Structure):
    _fields_ = [('a', c_ulong), ('b', c_ushort), ('c', c_ushort), ('d', c_ubyte * 8)]

    def __init__(self, text):
        s = text.strip('{}').replace('-', '')
        super().__init__(int(s[:8], 16), int(s[8:12], 16), int(s[12:16], 16), (c_ubyte * 8)(*bytes.fromhex(s[16:])))


class WaveFormat(Structure):
    _fields_ = [('tag', c_ushort), ('channels', c_ushort), ('rate', c_ulong), ('bytes_per_second', c_ulong),
                ('frame_bytes', c_ushort), ('bits', c_ushort), ('extra', c_ushort)]


CLSID_DEVICE_ENUMERATOR = GUID('BCDE0395-E52F-467C-8E3D-C4579291692E')
IID_DEVICE_ENUMERATOR = GUID('A95664D2-9614-4F35-A746-DE8DB63617E6')
IID_AUDIO_CLIENT = GUID('1CB9AD4C-DBFA-4c32-B178-C2F568A703B2')
IID_CAPTURE_CLIENT = GUID('C8ADBD64-E71E-48a0-A4DE-185C395CD317')
CLSCTX_ALL = 23
RENDER, MULTIMEDIA = 0, 1               # speakers, not microphones
SHARED = 0
LOOPBACK = 0x00020000
ONE_SECOND = 10_000_000                 # in 100 ns units
SILENT = 2                              # buffer flag


def method(obj, index, *types):
    """the index-th method of a COM interface"""
    table = ctypes.cast(ctypes.cast(obj, POINTER(c_void_p))[0], POINTER(c_void_p))
    return WINFUNCTYPE(HRESULT, c_void_p, *types)(table[index])


class Loop:
    def __enter__(self):
        ole.CoInitializeEx(None, 0)
        enumerator = c_void_p()
        ole.CoCreateInstance(byref(CLSID_DEVICE_ENUMERATOR), None, CLSCTX_ALL, byref(IID_DEVICE_ENUMERATOR), byref(enumerator))
        device = c_void_p()
        get_default_endpoint = method(enumerator, 4, c_int64, c_int64, POINTER(c_void_p))
        get_default_endpoint(enumerator, RENDER, MULTIMEDIA, byref(device))

        self.client = c_void_p()
        activate = method(device, 3, POINTER(GUID), c_uint32, c_void_p, POINTER(c_void_p))
        activate(device, byref(IID_AUDIO_CLIENT), CLSCTX_ALL, None, byref(self.client))
        pointer = POINTER(WaveFormat)()
        get_mix_format = method(self.client, 8, POINTER(POINTER(WaveFormat)))
        get_mix_format(self.client, byref(pointer))
        wave = pointer.contents
        self.sr, self.channels, self.bits, self.frame_bytes = wave.rate, wave.channels, wave.bits, wave.frame_bytes
        initialize = method(self.client, 3, c_uint32, c_uint32, c_int64, c_int64, POINTER(WaveFormat), c_void_p)
        initialize(self.client, SHARED, LOOPBACK, ONE_SECOND, 0, pointer, None)

        self.capture = c_void_p()
        get_service = method(self.client, 14, POINTER(GUID), POINTER(c_void_p))
        get_service(self.client, byref(IID_CAPTURE_CLIENT), byref(self.capture))
        start = method(self.client, 10)
        start(self.client)
        return self

    def read(self):
        chunks = []
        waiting = c_uint32()
        next_packet_size = method(self.capture, 5, POINTER(c_uint32))
        get_buffer = method(self.capture, 3, POINTER(POINTER(c_ubyte)), POINTER(c_uint32), POINTER(c_uint32), c_void_p, c_void_p)
        release_buffer = method(self.capture, 4, c_uint32)
        while True:
            next_packet_size(self.capture, byref(waiting))
            if waiting.value == 0:
                break
            data, frames, flags = POINTER(c_ubyte)(), c_uint32(), c_uint32()
            get_buffer(self.capture, byref(data), byref(frames), byref(flags), None, None)
            raw = ctypes.string_at(data, frames.value * self.frame_bytes)
            if flags.value & SILENT:
                samples = np.zeros(frames.value * self.channels, np.float32)
            elif self.bits == 32:
                samples = np.frombuffer(raw, np.float32)
            else:
                samples = np.frombuffer(raw, np.int16) / 32768.
            chunks.append(samples.reshape(-1, self.channels).mean(1))
            release_buffer(self.capture, frames.value)
        return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)

    def __exit__(self, *error):
        stop = method(self.client, 11)
        stop(self.client)


if __name__ == '__main__':
    with Loop() as speakers:
        print(f'format: {speakers.sr} Hz, {speakers.channels} channels, {speakers.bits} bit')
        began, chunks = time.time(), []
        while time.time() - began < 3:
            time.sleep(.1)
            chunks.append(speakers.read())
        x = np.concatenate(chunks)
        loudness = 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9) if len(x) else -180
        print(f'{len(x) / speakers.sr:.2f} s captured, loudness {loudness:.0f} dBFS')
