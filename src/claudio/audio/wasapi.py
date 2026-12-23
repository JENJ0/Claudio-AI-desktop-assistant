"""Windows only: audio capture through WASAPI (Core Audio, with comtypes), in four modes.

- default: a microphone stream the way Claudio opens it (category Other, no options).
- raw: the same with the RAW option, which asks Windows for no effects.
- communications: category Communications, the one Teams and Zoom use.
- loopback: what an output device is playing (the PC's own audio).

Every stream has its own thread. It reads a packet every 5 ms and keeps the audio as int16
mono 16 kHz, like Claudio's own capture. Nothing here is opened at import time and no
test opens a device: the pure parts (PacketAssembler, StreamConverter, to_mono_16k, ...) are
tested alone, the COM part is tried on the real PC with the probe.
"""

from __future__ import annotations

import ctypes
import threading
import time
from ctypes import HRESULT, POINTER, byref, c_ubyte, c_uint32, c_uint64, c_void_p
from dataclasses import dataclass
from math import ceil, gcd
from typing import Any, Literal

import comtypes
import numpy as np
from comtypes import COMMETHOD, GUID, IUnknown
from pycaw.api.audioclient.depend import WAVEFORMATEX
from pycaw.utils import AudioUtilities
from scipy.signal import resample_poly

from claudio.audio.effects import find_endpoint
from claudio.audio.effects_windows import (
    DEVICE_STATE_ACTIVE,
    FRIENDLY_NAME,
    STGM_READ,
    AudioClientProperties,
    IAudioClient2,
    _co_initialize,
    _co_task_mem_free,
    _reason,
)

StreamMode = Literal["default", "raw", "communications", "loopback"]

TARGET_RATE = 16_000
E_RENDER, E_CAPTURE, E_CONSOLE = 0, 1, 0  # mmdeviceapi.h: EDataFlow and ERole
SHARED_MODE, BUFFER_HNS = 0, 200_000  # 20 ms
# audiosessiontypes.h and audioclient.h
CATEGORY_OTHER, CATEGORY_COMMUNICATIONS = 0, 3  # AUDIO_STREAM_CATEGORY
NO_OPTIONS, OPTION_RAW = 0, 1  # AUDCLNT_STREAMOPTIONS
STREAMFLAGS_LOOPBACK = 0x00020000  # AUDCLNT_STREAMFLAGS_LOOPBACK: on the output, not the mic
STREAMFLAGS_AUTOCONVERTPCM = 0x80000000
STREAMFLAGS_SRC_DEFAULT_QUALITY = 0x08000000
BUFFERFLAGS_DATA_DISCONTINUITY, BUFFERFLAGS_SILENT = 1, 2  # AUDCLNT_BUFFERFLAGS_*
WAVE_FORMAT_PCM, WAVE_FORMAT_IEEE_FLOAT, WAVE_FORMAT_EXTENSIBLE = 1, 3, 0xFFFE
# mmreg.h packs WAVEFORMATEX to 1 byte: 18 bytes, its extension right after. pycaw's ctypes
# copy is not packed and measures 20, so ctypes.sizeof must not be used as the offset.
WAVEFORMATEX_BYTES = 18
POLL_SECONDS = 0.005
START_TIMEOUT_SECONDS = 10.0
PLAUSIBLE_CLOCK_SECONDS = 1.0  # a packet's own clock is trusted when it is this close to now
CLOCK_TICKS_PER_SECOND = 10_000_000  # QPC position: 100 ns
GAP_TOLERANCE_SECONDS = 0.03  # later than this is a gap; less is a packet's jitter


@dataclass(frozen=True)
class PacketFlags:
    silent: bool
    discontinuity: bool


def packet_flags(flags: int) -> PacketFlags:
    return PacketFlags(
        silent=bool(flags & BUFFERFLAGS_SILENT),
        discontinuity=bool(flags & BUFFERFLAGS_DATA_DISCONTINUITY),
    )


def _mono_float(samples: np.ndarray) -> np.ndarray:
    """float64 in [-1, 1], one channel (the mean of the channels)."""
    data = np.asarray(samples)
    if data.dtype == np.int16:
        data = data / 32768.0
    elif data.dtype == np.int32:
        data = data / 2147483648.0
    else:
        data = data.astype(np.float64)
    return data.mean(axis=1) if data.ndim == 2 else data


def _to_int16(mono: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(mono * 32768.0), -32768, 32767).astype(np.int16)


def to_mono_16k(samples: np.ndarray, rate: int) -> np.ndarray:
    """int16 mono 16 kHz from any mix format. `samples`: (frames, channels) or (frames,),
    float in [-1, 1], int16 or int32. The whole signal at once: use StreamConverter for a
    stream that arrives in pieces."""
    mono = _mono_float(samples)
    if rate != TARGET_RATE:
        divisor = gcd(TARGET_RATE, rate)
        mono = resample_poly(mono, TARGET_RATE // divisor, rate // divisor)
    return _to_int16(mono)


class StreamConverter:
    """to_mono_16k for a stream that arrives in pieces. Resampling each piece on its own
    would leave a click at every join: this keeps some input as history before the piece and
    holds back some after it (a few tenths of a millisecond at 48 kHz), so the joins match
    the one-shot result. No sample is lost: the held-back ones come out with the next piece."""

    def __init__(self, rate: int) -> None:
        divisor = gcd(TARGET_RATE, rate)
        self._up, self._down = TARGET_RATE // divisor, rate // divisor
        reach = ceil(10 * max(self._up, self._down) / self._up)  # filter half-length, in input
        self._margin = ceil(reach / self._down) * self._down + self._down  # a multiple of down
        self._history = np.zeros(self._margin)
        self._pending = np.zeros(0)
        self._passthrough = rate == TARGET_RATE

    def process(self, samples: np.ndarray) -> np.ndarray:
        mono = _mono_float(samples)
        if self._passthrough:
            return _to_int16(mono)
        pending = np.concatenate([self._pending, mono])
        usable = (len(pending) - self._margin) // self._down * self._down
        if usable <= 0:
            self._pending = pending
            return np.zeros(0, dtype=np.int16)
        committed = pending[:usable]
        signal = np.concatenate([self._history, pending[: usable + self._margin]])
        converted = resample_poly(signal, self._up, self._down)
        start = len(self._history) * self._up // self._down
        out = converted[start : start + usable * self._up // self._down]
        self._history = np.concatenate([self._history, committed])[-self._margin :]
        self._pending = pending[usable:]
        return _to_int16(out)


class PacketAssembler:
    """Joins WASAPI packets into one gapless run of frames in the stream's own format.

    - A SILENT packet is zeros of its length (its buffer must not be read).
    - A DATA_DISCONTINUITY packet is counted, except on the first packet: Windows sets the flag
      on every stream's start.
    - A packet that starts more than GAP_TOLERANCE_SECONDS after the previous one ended, on
      the packets' own clock (QPC position, 100 ns), gets the missing frames as zeros and is
      counted. Loopback sends no packet while nothing plays: without this a pause would shorten
      the track and shift everything after it. The clock, not the device position: on the real
      PC the position moved 320 or 480 per 160-frame packet at 16 kHz (20/12), in the device's
      own units. Each packet is checked against the previous one only, so the slow drift
      between the PC's clock and the device's never accumulates into made-up zeros.
    - With `max_gap_s` the zeros of one gap are cut to that length (the gap still counts once):
      a live use never needs an hour of silence in RAM. None keeps the exact timeline."""

    def __init__(
        self, channels: int, dtype: Any, rate: int, max_gap_s: float | None = None
    ) -> None:
        self._max_gap_frames = None if max_gap_s is None else round(max_gap_s * rate)
        self._channels = channels
        self._dtype = dtype
        self._rate = rate
        self._chunks: list[np.ndarray] = []
        self._expected_clock: int | None = None  # where the next packet should start
        self._started = False
        self.discontinuities = 0

    def add(self, samples: np.ndarray | None, frames: int, flags: int, clock: int) -> None:
        """`samples` is (frames, channels), or None for a silent packet; `clock` is the QPC
        position of its first frame, in 100 ns (0 or less: the packet has none)."""
        parsed = packet_flags(flags)
        counted = parsed.discontinuity and self._started
        self._started = True
        if clock > 0 and self._expected_clock is not None:
            late = (clock - self._expected_clock) / CLOCK_TICKS_PER_SECOND
            if late > GAP_TOLERANCE_SECONDS:
                missing = round(late * self._rate)
                if self._max_gap_frames is not None:
                    missing = min(missing, self._max_gap_frames)
                self._chunks.append(np.zeros((missing, self._channels), dtype=self._dtype))
                counted = True
        if counted:
            self.discontinuities += 1
        if parsed.silent or samples is None:
            self._chunks.append(np.zeros((frames, self._channels), dtype=self._dtype))
        else:
            self._chunks.append(samples)
        # A packet without a clock leaves nothing to compare the next one with.
        duration = frames * CLOCK_TICKS_PER_SECOND // self._rate
        self._expected_clock = clock + duration if clock > 0 else None

    def take(self) -> np.ndarray:
        """The frames since the last take, shape (frames, channels)."""
        if not self._chunks:
            return np.zeros((0, self._channels), dtype=self._dtype)
        taken = np.concatenate(self._chunks)
        self._chunks = []
        return taken


def sample_dtype(format_tag: int, bits: int, extra: bytes) -> Any:
    """numpy dtype of a mix format's samples. `extra`: the bytes after WAVEFORMATEX
    (WAVE_FORMAT_EXTENSIBLE keeps the real format in the first four bytes of its SubFormat,
    at offset 6: after ValidBitsPerSample and ChannelMask)."""
    tag = format_tag
    if tag == WAVE_FORMAT_EXTENSIBLE and len(extra) >= 10:
        tag = int.from_bytes(extra[6:10], "little")
    if tag == WAVE_FORMAT_IEEE_FLOAT and bits == 32:
        return np.float32
    if tag == WAVE_FORMAT_PCM and bits in (16, 32):
        return np.int16 if bits == 16 else np.int32
    raise OSError(f"formato di mix non supportato (tag {tag}, {bits} bit)")


def mix_format_of(pointer: Any) -> tuple[int, int, Any]:
    """(rate, channels, sample dtype) of the WAVEFORMATEX that GetMixFormat points to."""
    header = pointer.contents
    extra = ctypes.string_at(ctypes.addressof(header) + WAVEFORMATEX_BYTES, header.cbSize)
    dtype = sample_dtype(header.wFormatTag, header.wBitsPerSample, extra)
    return header.nSamplesPerSec, header.nChannels, dtype


def clock_source(stream_clock_100ns: int, now: float) -> str:
    """Where the time of a packet's first frame comes from: "qpc" when the packet's own clock
    (QPC position, in 100 ns: the same clock as perf_counter on Windows) is close to now,
    otherwise "now" (a silent or odd packet may carry a clock that means nothing)."""
    seconds = stream_clock_100ns / 1e7
    plausible = 0 <= now - seconds <= PLAUSIBLE_CLOCK_SECONDS and stream_clock_100ns > 0
    return "qpc" if plausible else "now"


def first_sample_time(stream_clock_100ns: int, now: float) -> float:
    """perf_counter time of a packet's first frame: its own clock when `clock_source` trusts
    it, otherwise `now`."""
    if clock_source(stream_clock_100ns, now) == "qpc":
        return stream_clock_100ns / 1e7
    return now


class IAudioCaptureClient(IUnknown):  # audioclient.h
    _iid_ = GUID("{C8ADBD64-E71E-48A0-A4DE-185C395CD317}")
    _methods_ = (  # pyright: ignore[reportAssignmentType]  comtypes takes a tuple too
        COMMETHOD(
            [],
            HRESULT,
            "GetBuffer",
            (["out"], POINTER(POINTER(c_ubyte)), "ppData"),
            (["out"], POINTER(c_uint32), "pNumFramesToRead"),
            (["out"], POINTER(c_uint32), "pdwFlags"),
            (["out"], POINTER(c_uint64), "pu64DevicePosition"),
            (["out"], POINTER(c_uint64), "pu64QPCPosition"),
        ),
        COMMETHOD([], HRESULT, "ReleaseBuffer", (["in"], c_uint32, "NumFramesRead")),
        COMMETHOD([], HRESULT, "GetNextPacketSize", (["out"], POINTER(c_uint32), "pNumFrames")),
    )


def _category_and_options(mode: StreamMode) -> tuple[int, int]:
    if mode == "raw":
        return CATEGORY_OTHER, OPTION_RAW
    if mode == "communications":
        return CATEGORY_COMMUNICATIONS, NO_OPTIONS
    return CATEGORY_OTHER, NO_OPTIONS  # default, and loopback on an output


def active_endpoints(enumerator: Any, flow: int) -> dict[str, str]:
    """{ID: Windows name} of the active endpoints of one direction (see
    effects_windows._microphones, which does the same for microphones only)."""
    collection = enumerator.EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE)
    found: dict[str, str] = {}
    for i in range(collection.GetCount()):
        device = collection.Item(i)
        value = device.OpenPropertyStore(STGM_READ).GetValue(FRIENDLY_NAME)
        try:
            found[device.GetId()] = str(value.GetValue())
        finally:
            value.clear()
    return found


def output_names() -> list[str]:
    """Windows names of the active outputs. Raises OSError with the reason, like Capture."""
    return _names(E_RENDER)


def input_names() -> list[str]:
    """Windows names of the active microphones. Raises OSError with the reason, like Capture."""
    return _names(E_CAPTURE)


def _names(flow: int) -> list[str]:
    ours = _co_initialize()
    try:
        return list(active_endpoints(AudioUtilities.GetDeviceEnumerator(), flow).values())
    except Exception as exc:
        failure = _reason(exc)
    finally:
        if ours:
            comtypes.CoUninitialize()
    raise OSError(failure)


def _find_device(enumerator: Any, endpoint_name: str, mode: StreamMode) -> Any:
    flow = E_RENDER if mode == "loopback" else E_CAPTURE
    if endpoint_name == "":
        return enumerator.GetDefaultAudioEndpoint(flow, E_CONSOLE)
    endpoints = active_endpoints(enumerator, flow)
    return enumerator.GetDevice(find_endpoint(endpoint_name, endpoints))


def _new_client(device: Any, mode: StreamMode) -> Any:
    client = device.Activate(IAudioClient2._iid_, comtypes.CLSCTX_ALL, None).QueryInterface(
        IAudioClient2
    )
    category, options = _category_and_options(mode)
    properties = AudioClientProperties(ctypes.sizeof(AudioClientProperties), 0, category, options)
    client.SetClientProperties(byref(properties))  # before Initialize, as PortAudio does
    return client


def _ask_for_16k(client: Any, stream_flags: int) -> None:
    """Initialize with 16 kHz mono int16 and Windows converting for us. Raises COMError."""
    wanted = WAVEFORMATEX(WAVE_FORMAT_PCM, 1, TARGET_RATE, TARGET_RATE * 2, 2, 16, 0)
    flags = stream_flags | STREAMFLAGS_AUTOCONVERTPCM | STREAMFLAGS_SRC_DEFAULT_QUALITY
    client.Initialize(SHARED_MODE, flags, BUFFER_HNS, 0, byref(wanted), None)


def _use_mix_format(client: Any, stream_flags: int) -> tuple[int, int, Any]:
    """Initialize with the format Windows mixes in. Returns (rate, channels, dtype)."""
    mix_format = client.GetMixFormat()
    try:
        rate, channels, dtype = mix_format_of(mix_format)
        client.Initialize(SHARED_MODE, stream_flags, BUFFER_HNS, 0, mix_format, None)
    finally:
        _co_task_mem_free(ctypes.cast(mix_format, c_void_p))
    return rate, channels, dtype


class Capture:
    """One WASAPI capture stream. start(), then read() as often as wanted, then close()."""

    def __init__(
        self, endpoint_name: str, mode: StreamMode, max_gap_s: float | None = None
    ) -> None:
        self._max_gap_s = max_gap_s
        self._endpoint_name = endpoint_name
        self._mode: StreamMode = mode
        self._thread = threading.Thread(target=self._run, name=f"wasapi-{mode}", daemon=True)
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._converted_pieces: list[np.ndarray] = []
        self._error: OSError | None = None
        self._assembler: PacketAssembler | None = None
        self.converted = False  # True: Windows refused 16 kHz and we convert the mix format
        self.started_at = 0.0
        self.clock_source: str | None = None  # "qpc" or "now", once a packet came

    @property
    def discontinuities(self) -> int:
        assembler = self._assembler
        return assembler.discontinuities if assembler else 0

    def start(self) -> None:
        """Returns when the stream is running. OSError with the reason if it could not start."""
        self._thread.start()
        if not self._ready.wait(START_TIMEOUT_SECONDS):
            self._stop.set()
            raise OSError("avvio della cattura scaduto")
        if self._error is not None:
            raise self._error

    def read(self) -> np.ndarray:
        """int16 mono 16 kHz received since the last read; never blocks. An error that
        stopped the stream midway is raised here (OSError), on this and every later read."""
        with self._lock:
            if self._error is not None:
                raise self._error
            pieces, self._converted_pieces = self._converted_pieces, []
        if not pieces:
            return np.zeros(0, dtype=np.int16)
        return np.concatenate(pieces)

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        ours = _co_initialize()
        try:
            self._stream()
        except Exception as exc:
            with self._lock:
                self._error = OSError(_reason(exc))  # no COM pointers in the traceback
        finally:
            self._ready.set()
            if ours:  # the stream's COM objects are gone with _stream's frame
                comtypes.CoUninitialize()

    def _stream(self) -> None:
        enumerator = AudioUtilities.GetDeviceEnumerator()
        device = _find_device(enumerator, self._endpoint_name, self._mode)
        stream_flags = STREAMFLAGS_LOOPBACK if self._mode == "loopback" else 0
        client = _new_client(device, self._mode)
        try:
            _ask_for_16k(client, stream_flags)
            rate, channels, dtype = TARGET_RATE, 1, np.int16
        except comtypes.COMError:
            # A client that failed to initialise is not reused: a fresh one takes the mix format.
            client = _new_client(device, self._mode)
            rate, channels, dtype = _use_mix_format(client, stream_flags)
            self.converted = True
        capture = client.GetService(IAudioCaptureClient._iid_).QueryInterface(IAudioCaptureClient)
        assembler = PacketAssembler(channels, dtype, rate, self._max_gap_s)
        self._assembler = assembler
        converter = StreamConverter(rate)
        block_bytes = channels * np.dtype(dtype).itemsize
        client.Start()
        self._ready.set()
        try:
            self._pump(capture, assembler, converter, dtype, channels, block_bytes)
        finally:
            client.Stop()

    def _pump(
        self,
        capture: Any,
        assembler: PacketAssembler,
        converter: StreamConverter,
        dtype: Any,
        channels: int,
        block_bytes: int,
    ) -> None:
        first = True
        while not self._stop.is_set():
            while capture.GetNextPacketSize():
                data, frames, flags, _position, clock = capture.GetBuffer()
                try:
                    if first:
                        now = time.perf_counter()
                        self.started_at = first_sample_time(clock, now)
                        self.clock_source = clock_source(clock, now)
                        first = False
                    samples = None
                    if not packet_flags(flags).silent:
                        raw = ctypes.string_at(ctypes.cast(data, c_void_p), frames * block_bytes)
                        samples = np.frombuffer(raw, dtype=dtype).reshape(frames, channels)
                    assembler.add(samples, frames, flags, clock)
                finally:
                    capture.ReleaseBuffer(frames)
            converted = converter.process(assembler.take())
            if len(converted):
                with self._lock:
                    self._converted_pieces.append(converted)
            self._stop.wait(POLL_SECONDS)


def open_capture(endpoint_name: str, mode: StreamMode, max_gap_s: float | None = None) -> Capture:
    """A Capture not yet started. `endpoint_name` is the Windows name of a microphone (an
    output for loopback); "" is Windows' default device of that direction. `max_gap_s`: the
    zeros filling one gap are at most this long (None: the exact timeline)."""
    return Capture(endpoint_name, mode, max_gap_s)
