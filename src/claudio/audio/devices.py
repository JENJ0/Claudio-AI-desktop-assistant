"""Resolve configured audio devices by index or (partial) name, and follow Windows' default."""

from __future__ import annotations

import contextlib
import logging
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

log = logging.getLogger(__name__)

AUTO = "auto"  # input_device: MicrophoneForOutput's, followed (another only when it is mute)
PREFERRED_HOST_API = "WASAPI"  # lowest latency on Windows; same name also appears under MME/DS
MME_NAME_LENGTH = 31  # MME cuts device names to this many characters


def _query(
    devices: list[dict[str, Any]] | None, hostapis: list[dict[str, Any]] | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if devices is None or hostapis is None:
        import sounddevice as sd

        devices = [dict(d) for d in sd.query_devices()]
        hostapis = [dict(h) for h in sd.query_hostapis()]
    return devices, hostapis


def default_device(
    kind: str,
    devices: list[dict[str, Any]] | None = None,
    hostapis: list[dict[str, Any]] | None = None,
) -> int | None:
    """Windows' default device as seen by WASAPI, or None (PortAudio's default, i.e. MME)."""
    _, hostapis = _query(devices, hostapis)
    for api in hostapis:
        if PREFERRED_HOST_API in str(api["name"]):
            index = int(api.get(f"default_{kind}_device", -1))
            return index if index >= 0 else None
    return None


def match_endpoint(
    name: str,
    kind: str,
    devices: list[dict[str, Any]] | None = None,
    hostapis: list[dict[str, Any]] | None = None,
) -> int | None:
    """Index of the device Windows calls `name` (WASAPI first; MME has it cut short)."""
    devices, hostapis = _query(devices, hostapis)
    channels_key = "max_input_channels" if kind == "input" else "max_output_channels"
    usable = [i for i, dev in enumerate(devices) if dev[channels_key] > 0]
    exact = [i for i in usable if devices[i]["name"] == name]
    for index in exact:
        if PREFERRED_HOST_API in str(hostapis[devices[index]["hostapi"]]["name"]):
            return index
    if exact:
        return exact[0]
    for index in usable:
        short = str(devices[index]["name"])
        if len(short) >= MME_NAME_LENGTH and name.startswith(short):
            return index
    return None


def pick_device(spec: str | int, kind: str, windows_default: str | None = None) -> int | None:
    """The configured device; with none configured, the one Windows is using right now."""
    if spec != "" and spec is not None:
        return resolve_device(spec, kind)
    if windows_default:
        index = match_endpoint(windows_default, kind)
        if index is not None:
            return index
    return resolve_device("", kind)


def pick_output(spec: str | int, windows_default: str | None = None) -> int | None:
    return pick_device(spec, "output", windows_default)


class WindowsDefaultOutput:
    """Name of the output device Windows uses right now (Core Audio, below a millisecond).

    PortAudio reads the default device once at start-up; asking Windows directly follows a
    change made while CLAUDIO runs. Returns None off Windows or if Core Audio is unavailable."""

    FLOW = 0  # eRender

    def __init__(self) -> None:
        self._local = threading.local()  # COM objects belong to the thread that made them

    def __call__(self) -> str | None:
        if sys.platform != "win32":
            return None
        try:
            return self._query()
        except Exception as exc:
            log.debug("Uscita predefinita di Windows non leggibile: %s", exc)
            return None

    def _query(self) -> str | None:
        import comtypes
        from pycaw.pycaw import AudioUtilities

        local = self._local
        if not hasattr(local, "enumerator"):
            with contextlib.suppress(OSError):  # already initialised in this thread
                comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
            local.enumerator = cast(Any, AudioUtilities.GetDeviceEnumerator())
            local.id, local.name = None, None
        device = local.enumerator.GetDefaultAudioEndpoint(self.FLOW, 1)  # multimedia role
        device_id = device.GetId()
        if device_id != local.id:
            made = cast(Any, AudioUtilities.CreateDevice(device))  # None only without a device
            local.id, local.name = device_id, made.FriendlyName
        return local.name


class WindowsDefaultInput(WindowsDefaultOutput):
    """Name of the microphone Windows uses right now (Settings > Sound > Input)."""

    FLOW = 1  # eCapture


def connected_microphones() -> list[str]:
    """Windows names of the microphones connected now, asked of Core Audio (about 1 ms):
    PortAudio's list is the one of its start. Empty off Windows or if it cannot be read."""
    if sys.platform != "win32":
        return []
    try:
        from claudio.audio import wasapi

        return wasapi.input_names()
    except Exception as exc:
        log.debug("Microfoni collegati non leggibili: %s", exc)
        return []


class MicrophoneForOutput:
    """Name of the microphone that goes with the output Windows uses right now: `by_output`'s
    ({part of the output's name: part of the microphone's}, any case; the first output found
    wins) when it is connected, else the microphone Windows uses."""

    def __init__(
        self,
        by_output: Mapping[str, str],
        output: Callable[[], str | None] | None = None,
        connected: Callable[[], list[str]] = connected_microphones,
        windows_default: Callable[[], str | None] | None = None,
    ) -> None:
        self.by_output = by_output
        self._output = output or WindowsDefaultOutput()
        self._connected = connected
        self._windows_default = windows_default or WindowsDefaultInput()

    def __call__(self) -> str | None:
        output = self._output() or ""
        wanted = next((mic for out, mic in self.by_output.items() if has_name(output, [out])), None)
        if wanted is not None:
            for name in self._connected():
                if has_name(name, [wanted]):
                    return name
        return self._windows_default()


def resolve_device(
    spec: str | int,
    kind: str,
    devices: list[dict[str, Any]] | None = None,
    hostapis: list[dict[str, Any]] | None = None,
) -> int | None:
    """Return a device index; for "" the system default (under WASAPI when there is one).

    kind: "input" or "output". A name may match the same device under several host APIs
    (MME, DirectSound, WASAPI...): WASAPI wins. Raises ValueError if nothing matches.
    """
    if spec == "" or spec is None or spec == AUTO:
        return default_device(kind, devices, hostapis)
    if isinstance(spec, int) or str(spec).strip().isdigit():
        return int(spec)
    devices, hostapis = _query(devices, hostapis)
    channels_key = "max_input_channels" if kind == "input" else "max_output_channels"
    needle = str(spec).lower()
    matches = [
        index
        for index, dev in enumerate(devices)
        if needle in str(dev["name"]).lower() and dev[channels_key] > 0
    ]
    if not matches:
        raise ValueError(
            f"Nessun dispositivo di {kind} contiene '{spec}'. Elencali con: "
            "uv run python scripts/list_audio_devices.py"
        )
    for index in matches:
        if PREFERRED_HOST_API in str(hostapis[devices[index]["hostapi"]]["name"]):
            return index
    return matches[0]


def describe_device(device: int | None, kind: str) -> str:
    """ "name (host API)" of a device, or of the default one when device is None."""
    import sounddevice as sd

    info = sd.query_devices(device, kind)
    return f"{info['name']} ({sd.query_hostapis(info['hostapi'])['name']})"


def device_name(description: str) -> str:
    """The device's name in a describe_device() text, without the host API."""
    return description.rsplit(" (", 1)[0] if description.endswith(")") else description


def microphone_key(description: str) -> str:
    """The microphone's own name in a describe_device() text, the same under every host API:
    "Microfono (Wireless Stereo Headset) (Windows WASAPI)" and MME's cut "Microfono (Wireless
    Stereo Head (MME)" are one microphone."""
    return device_name(description)[:MME_NAME_LENGTH]


RAW_STREAM_OPTION = 1  # eStreamOptionRaw in pa_win_wasapi.h: no Windows audio effects


def stream_settings(device: int | None, raw: bool = False) -> Any:
    """WASAPI shared mode only accepts the mixer's rate (e.g. 48 kHz): let Windows convert
    our 16 kHz / 22.05 kHz streams. Other host APIs convert on their own.

    `raw`: also open the stream in RAW mode (no Windows effects). sounddevice has no argument
    for it, so the private field is set; `version` stays 1 (PortAudio refuses any other)."""
    if device is None:
        return None
    import sounddevice as sd

    api = sd.query_hostapis(sd.query_devices(device)["hostapi"])["name"]
    if PREFERRED_HOST_API not in api:
        return None
    settings = sd.WasapiSettings(auto_convert=True)
    if raw:
        try:
            cast(Any, settings)._streaminfo.streamOption = RAW_STREAM_OPTION
        except (AttributeError, TypeError) as exc:  # sounddevice changed its private field
            log.warning("Modo RAW non disponibile (%s): apro il microfono senza", exc)
    return settings


def raw_applied(settings: Any) -> bool:
    """Whether stream_settings() really put the RAW option in (False for None or a non-WASAPI
    stream, and when sounddevice's private field was missing)."""
    info = getattr(settings, "_streaminfo", None)
    return getattr(info, "streamOption", None) == RAW_STREAM_OPTION


def has_name(description: str, names: Sequence[str]) -> bool:
    """Whether a device's description contains one of `names` (case ignored)."""
    lowered = description.lower()
    return any(name.lower() in lowered for name in names)


# Inputs that are not a microphone: they hear what the PC plays (Claudio's own voice).
NOT_A_MICROPHONE = ("loopback", "stereo mix", "missaggio stereo", "what u hear", "wave out")
DEAD_DBFS = -90.0  # quieter than this: switched off or muted, not a quiet room


def candidate_inputs(
    devices: list[dict[str, Any]] | None = None, hostapis: list[dict[str, Any]] | None = None
) -> list[int]:
    """Microphones worth listening to: one entry per device (WASAPI when there is one)."""
    devices, hostapis = _query(devices, hostapis)
    usable = [
        i
        for i, dev in enumerate(devices)
        if dev["max_input_channels"] > 0
        and not any(word in str(dev["name"]).lower() for word in NOT_A_MICROPHONE)
    ]
    wasapi = [
        i for i in usable if PREFERRED_HOST_API in str(hostapis[devices[i]["hostapi"]]["name"])
    ]
    return wasapi or usable
