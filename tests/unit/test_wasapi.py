"""Tests for src/claudio/audio/wasapi.py: only the pure parts, no audio device is ever opened."""

import ctypes
import struct

import numpy as np
import pytest
from pycaw.api.audioclient.depend import WAVEFORMATEX

from claudio.audio import wasapi

SILENT, DISCONTINUITY = 2, 1  # AUDCLNT_BUFFERFLAGS_SILENT, ..._DATA_DISCONTINUITY


def packet(frames: int, value: int = 1000) -> np.ndarray:
    return np.full((frames, 1), value, dtype=np.int16)


def test_packet_flags_reads_both_bits() -> None:
    assert wasapi.packet_flags(0) == wasapi.PacketFlags(silent=False, discontinuity=False)
    assert wasapi.packet_flags(3) == wasapi.PacketFlags(silent=True, discontinuity=True)


TICKS = 10_000_000  # the packets' clock (QPC position) counts 100 ns
T0 = 5_000 * TICKS  # some time after the PC started
PACKET = TICKS // 100  # a 10 ms packet: 160 frames at 16 kHz


def assembler(channels: int = 1, dtype: type = np.int16) -> wasapi.PacketAssembler:
    return wasapi.PacketAssembler(channels=channels, dtype=dtype, rate=16_000)


def test_silent_packet_becomes_zeros() -> None:
    joined = assembler()
    joined.add(None, 160, SILENT, T0)  # the buffer of a silent packet must not be read
    got = joined.take()
    assert got.shape == (160, 1)
    assert not got.any()
    assert joined.discontinuities == 0


def test_discontinuity_is_counted() -> None:
    joined = assembler()
    joined.add(packet(160), 160, 0, T0)
    joined.add(packet(160), 160, DISCONTINUITY, T0 + PACKET)
    assert joined.discontinuities == 1
    assert len(joined.take()) == 320


def test_the_first_packets_flag_marks_the_start_not_a_glitch() -> None:
    joined = assembler()  # Windows sets DATA_DISCONTINUITY on every stream's first packet
    joined.add(packet(160), 160, DISCONTINUITY, T0)
    assert joined.discontinuities == 0


def test_clock_gap_becomes_zeros() -> None:
    joined = assembler()
    joined.add(packet(160), 160, 0, T0)
    joined.add(packet(160), 160, 0, T0 + PACKET + 4 * PACKET)  # loopback sends nothing in a pause
    got = joined.take()[:, 0]
    assert len(got) == 160 + 640 + 160
    assert (got[:160] == 1000).all()
    assert not got[160:800].any()
    assert (got[800:] == 1000).all()
    assert joined.discontinuities == 1


def test_a_capped_gap_has_at_most_max_gap_s_of_zeros() -> None:
    joined = wasapi.PacketAssembler(channels=1, dtype=np.int16, rate=16_000, max_gap_s=0.5)
    joined.add(packet(160), 160, 0, T0)
    joined.add(packet(160), 160, 0, T0 + PACKET + 1000 * PACKET)  # 10 s of nothing
    got = joined.take()[:, 0]
    assert len(got) == 160 + 8_000 + 160
    assert not got[160:8_160].any()
    assert (got[8_160:] == 1000).all()
    assert joined.discontinuities == 1


def test_clock_jitter_is_not_a_gap() -> None:
    joined = assembler()
    joined.add(packet(160), 160, 0, T0)
    joined.add(packet(160), 160, 0, T0 + PACKET + PACKET // 2)
    assert len(joined.take()) == 320
    assert joined.discontinuities == 0


def test_steady_packets_have_no_gap() -> None:
    # On the real PC the device position moved 320 or 480 per 160-frame packet (20/12): the
    # gaps are measured on the clock, never on the device position.
    joined = assembler()
    for n in range(100):
        joined.add(packet(160), 160, 0, T0 + n * PACKET)
    assert len(joined.take()) == 16_000
    assert joined.discontinuities == 0


def test_gap_and_flag_on_one_packet_count_once() -> None:
    joined = assembler()
    joined.add(packet(160), 160, 0, T0)
    joined.add(packet(160), 160, DISCONTINUITY, T0 + 5 * PACKET)
    assert joined.discontinuities == 1


def test_a_clock_of_zero_or_going_back_is_no_gap() -> None:
    joined = assembler()
    joined.add(packet(160), 160, 0, T0)
    joined.add(packet(160), 160, 0, 0)
    joined.add(packet(160), 160, 0, T0 - PACKET)
    assert len(joined.take()) == 480
    assert joined.discontinuities == 0


def test_take_empties_the_assembler() -> None:
    joined = assembler(channels=2, dtype=np.float32)
    joined.add(np.ones((10, 2), dtype=np.float32), 10, 0, T0)
    assert joined.take().shape == (10, 2)
    assert joined.take().shape == (0, 2)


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


def test_clock_source_says_where_the_first_sample_time_came_from() -> None:
    assert wasapi.clock_source(int(99.98 * 1e7), 100.0) == "qpc"
    assert wasapi.clock_source(0, 100.0) == "now"
    assert wasapi.clock_source(int(40.0 * 1e7), 100.0) == "now"
    assert wasapi.Capture("", "default").clock_source is None  # nothing received yet
