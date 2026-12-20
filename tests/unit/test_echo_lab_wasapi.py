"""Tests for tools/echo_lab/wasapi.py: only the pure parts, no audio device is ever opened."""

import ctypes
import struct
import sys

import numpy as np
import pytest

from claudio.config import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from echo_lab import wasapi
from pycaw.api.audioclient.depend import WAVEFORMATEX

SILENT, DISCONTINUITY = 2, 1  # AUDCLNT_BUFFERFLAGS_SILENT, ..._DATA_DISCONTINUITY


def packet(frames: int, value: int = 1000) -> np.ndarray:
    return np.full((frames, 1), value, dtype=np.int16)


def test_packet_flags_reads_both_bits() -> None:
    assert wasapi.packet_flags(0) == wasapi.PacketFlags(silent=False, discontinuity=False)
    assert wasapi.packet_flags(3) == wasapi.PacketFlags(silent=True, discontinuity=True)


def test_silent_packet_becomes_zeros() -> None:
    assembler = wasapi.PacketAssembler(channels=1, dtype=np.int16)
    assembler.add(None, 160, SILENT, 0)  # the buffer of a silent packet must not be read
    got = assembler.take()
    assert got.shape == (160, 1)
    assert not got.any()
    assert assembler.discontinuities == 0


def test_discontinuity_is_counted() -> None:
    assembler = wasapi.PacketAssembler(channels=1, dtype=np.int16)
    assembler.add(packet(160), 160, 0, 0)
    assembler.add(packet(160), 160, DISCONTINUITY, 160)
    assert assembler.discontinuities == 1
    assert len(assembler.take()) == 320


def test_position_gap_becomes_zeros() -> None:
    assembler = wasapi.PacketAssembler(channels=1, dtype=np.int16)
    assembler.add(packet(160), 160, 0, 0)
    assembler.add(packet(160), 160, 0, 480)  # a pause: loopback sends nothing while silent
    got = assembler.take()[:, 0]
    assert len(got) == 640
    assert (got[:160] == 1000).all()
    assert not got[160:480].any()
    assert (got[480:] == 1000).all()
    assert assembler.discontinuities == 1


def test_gap_and_flag_on_one_packet_count_once() -> None:
    assembler = wasapi.PacketAssembler(channels=1, dtype=np.int16)
    assembler.add(packet(160), 160, 0, 0)
    assembler.add(packet(160), 160, DISCONTINUITY, 480)
    assert assembler.discontinuities == 1


def test_first_position_is_the_origin_not_a_gap() -> None:
    assembler = wasapi.PacketAssembler(channels=1, dtype=np.int16)
    assembler.add(packet(160), 160, 0, 90_000)
    assembler.add(packet(160), 160, 0, 90_160)
    assert len(assembler.take()) == 320
    assert assembler.discontinuities == 0


def test_take_empties_the_assembler() -> None:
    assembler = wasapi.PacketAssembler(channels=2, dtype=np.float32)
    assembler.add(np.ones((10, 2), dtype=np.float32), 10, 0, 0)
    assert assembler.take().shape == (10, 2)
    assert assembler.take().shape == (0, 2)


def sine(rate: int, seconds: float, channels: int = 2) -> np.ndarray:
    t = np.arange(int(rate * seconds)) / rate
    wave = 0.5 * np.sin(2 * np.pi * 1000 * t)
    return np.stack([wave] * channels, axis=1).astype(np.float32)


def level_db(samples: np.ndarray) -> float:
    return 20 * np.log10(np.sqrt(np.mean(np.square(samples.astype(np.float64)))))


def test_stereo_48k_float_to_mono_16k() -> None:
    out = wasapi.to_mono_16k(sine(48_000, 1.0), 48_000)
    assert out.dtype == np.int16
    assert out.ndim == 1
    assert len(out) == 16_000
    middle = out[2_000:-2_000]
    expected = level_db(0.5 * np.sin(2 * np.pi * 1000 * np.arange(16_000) / 16_000) * 32768)
    assert abs(level_db(middle) - expected) < 0.5
    spectrum = np.abs(np.fft.rfft(middle.astype(np.float64)))
    assert abs(int(np.argmax(spectrum)) * 16_000 / len(middle) - 1000) < 2


def test_to_mono_16k_accepts_int_formats_and_clips() -> None:
    loud = np.full((16_000,), 2.0, dtype=np.float32)  # out of range on purpose
    assert wasapi.to_mono_16k(loud, 16_000).max() == 32767
    as_int32 = np.full((16_000, 2), 2**30, dtype=np.int32)
    assert wasapi.to_mono_16k(as_int32, 16_000)[0] == 16384
    as_int16 = np.full((100,), -5, dtype=np.int16)
    assert (wasapi.to_mono_16k(as_int16, 16_000) == -5).all()


def test_chunked_conversion_matches_one_shot() -> None:
    whole = sine(48_000, 1.0)
    converter = wasapi.StreamConverter(48_000)
    pieces = []
    start = 0
    for size in (240, 7, 1000, 333, 5000, 48_000):  # odd sizes on purpose
        pieces.append(converter.process(whole[start : start + size]))
        start += size
    chunked = np.concatenate(pieces).astype(np.int32)
    one_shot = wasapi.to_mono_16k(whole, 48_000).astype(np.int32)
    n = len(chunked)
    assert n > 15_900  # only the few samples the filter still needs are held back
    assert np.abs(chunked[100:] - one_shot[100:n]).max() <= 2


def test_sample_format_from_the_mix_format() -> None:
    float_subformat = bytes(6) + bytes.fromhex("0300000000001000800000aa00389b71")
    assert wasapi.sample_dtype(0xFFFE, 32, float_subformat) == np.float32
    assert wasapi.sample_dtype(3, 32, b"") == np.float32
    assert wasapi.sample_dtype(1, 16, b"") == np.int16
    assert wasapi.sample_dtype(1, 32, b"") == np.int32
    with pytest.raises(OSError):
        wasapi.sample_dtype(1, 24, b"")


def test_first_sample_time_trusts_a_plausible_stream_clock() -> None:
    assert wasapi.first_sample_time(int(99.98 * 1e7), 100.0) == pytest.approx(99.98)
    assert wasapi.first_sample_time(0, 100.0) == 100.0
    assert wasapi.first_sample_time(int(40.0 * 1e7), 100.0) == 100.0  # a clock from elsewhere


def test_mix_format_reads_an_extensible_header_as_windows_lays_it_out() -> None:
    # mmreg.h packs WAVEFORMATEX to 18 bytes; the 22 bytes of the extension follow at once.
    header = struct.pack("<HHIIHHH", 0xFFFE, 2, 48_000, 48_000 * 8, 8, 32, 22)
    float_subformat = bytes.fromhex("0300000000001000800000aa00389b71")
    extension = struct.pack("<HI", 32, 3) + float_subformat
    buffer = ctypes.create_string_buffer(header + extension)
    pointer = ctypes.cast(buffer, ctypes.POINTER(WAVEFORMATEX))
    assert wasapi.mix_format_of(pointer) == (48_000, 2, np.float32)
