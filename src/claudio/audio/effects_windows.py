"""Windows only: the effects Windows applies to a microphone stream like Claudio's, read
through Core Audio (comtypes, with pycaw's interfaces). Read-only: a shared client is
initialised, never started, and no effect is ever changed. Imported by
effects.read_capture_effects alone, in the checking thread."""

from __future__ import annotations

import ctypes
from ctypes import HRESULT, POINTER, Structure, byref, c_int, c_longlong, c_uint32, c_void_p
from ctypes.wintypes import BOOL
from typing import Any, cast

import comtypes
from comtypes import COMMETHOD, GUID, IUnknown
from pycaw.api.audioclient import IAudioClient
from pycaw.api.mmdeviceapi.depend.structures import PROPERTYKEY
from pycaw.utils import AudioUtilities

from claudio.audio.effects import Effect, Reading, find_endpoint

E_CAPTURE, DEVICE_STATE_ACTIVE, STGM_READ = 1, 1, 0
SHARED_MODE, NO_FLAGS, BUFFER_HNS = 0, 0, 200_000  # 20 ms
# The effects depend on the stream's category and options: Claudio's own (sounddevice's
# WasapiSettings, devices.stream_settings) opens with category Other and no options.
CATEGORY_OTHER, NO_OPTIONS = 0, 0
CATEGORY_COMMUNICATIONS, RAW_OPTION = 3, 1  # AUDIO_STREAM_CATEGORY, AUDCLNT_STREAMOPTIONS_RAW
EFFECT_ON = 1  # AUDIO_EFFECT_STATE_ON
FRIENDLY_NAME = PROPERTYKEY(GUID("{A45C254E-DF1C-4EFD-8020-67D146A850E0}"), 14)
# PKEY_Devices_AudioDevice_RawProcessingSupported: does the device accept the RAW option?
RAW_PROCESSING_SUPPORTED = PROPERTYKEY(GUID("{8943B373-388C-4395-B557-BC6DBAFFAFDB}"), 2)

# A prototype of our own: setting argtypes on windll.ole32's would change it for everyone.
_co_task_mem_free = ctypes.WINFUNCTYPE(None, c_void_p)(("CoTaskMemFree", ctypes.windll.ole32))


class AudioClientProperties(Structure):
    _fields_ = [
        ("cbSize", c_uint32),
        ("bIsOffload", BOOL),
        ("eCategory", c_int),
        ("Options", c_int),
    ]


class IAudioClient2(IAudioClient):  # audioclient.h: three methods after IAudioClient's
    _iid_ = GUID("{726778CD-F60A-4EDA-82DE-E47610CD78AA}")
    _methods_ = (  # pyright: ignore[reportAssignmentType]  comtypes takes a tuple too
        COMMETHOD(
            [],
            HRESULT,
            "IsOffloadCapable",
            (["in"], c_int, "Category"),
            (["out"], POINTER(BOOL), "pbOffloadCapable"),
        ),
        COMMETHOD(
            [],
            HRESULT,
            "SetClientProperties",
            (["in"], POINTER(AudioClientProperties), "pProperties"),
        ),
        COMMETHOD(
            [],
            HRESULT,
            "GetBufferSizeLimits",
            (["in"], c_void_p, "pFormat"),
            (["in"], BOOL, "bEventDriven"),
            (["out"], POINTER(c_longlong), "phnsMinBufferDuration"),
            (["out"], POINTER(c_longlong), "phnsMaxBufferDuration"),
        ),
    )


class AUDIO_EFFECT(Structure):  # the SDK's name
    _fields_ = [("id", GUID), ("canSetState", BOOL), ("state", c_int)]


class IAudioEffectsManager(IUnknown):  # Windows build 22000 and later
    _iid_ = GUID("{4460B3AE-4B44-4527-8676-7548A8ACD260}")
    _methods_ = (  # pyright: ignore[reportAssignmentType]  comtypes takes a tuple too
        COMMETHOD(
            [],
            HRESULT,
            "RegisterAudioEffectsChangedNotificationCallback",
            (["in"], c_void_p, "client"),
        ),
        COMMETHOD(
            [],
            HRESULT,
            "UnregisterAudioEffectsChangedNotificationCallback",
            (["in"], c_void_p, "client"),
        ),
        COMMETHOD(
            [],
            HRESULT,
            "GetAudioEffects",
            (["out"], POINTER(POINTER(AUDIO_EFFECT)), "effects"),
            (["out"], POINTER(c_uint32), "numEffects"),
        ),
        COMMETHOD(
            [],
            HRESULT,
            "SetAudioEffectState",
            (["in"], GUID, "effectId"),
            (["in"], c_int, "state"),
        ),
    )


def read(name: str) -> Reading:
    """Raises OSError with the reason as text: the original's traceback holds COM pointers,
    which must be gone before CoUninitialize."""
    ours = _co_initialize()
    try:
        return _read(name)
    except Exception as exc:
        failure = _reason(exc)
    finally:
        if ours:
            comtypes.CoUninitialize()
    raise OSError(failure)


def _co_initialize() -> bool:
    """COM for this thread, multithreaded as in devices.WindowsDefaultOutput. False when
    importing comtypes here already set it up single-threaded: it works, and is not ours to end."""
    try:
        comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
    except OSError:
        return False
    return True


def _reason(exc: Exception) -> str:
    hresult = getattr(exc, "hresult", None)  # COMError
    if isinstance(hresult, int):
        return f"errore COM 0x{hresult & 0xFFFFFFFF:08X}"
    return str(exc) or type(exc).__name__


def _read(name: str) -> Reading:
    return read_mode(name, CATEGORY_OTHER, NO_OPTIONS)


def read_mode(name: str, category: int, options: int) -> Reading:
    """The effects of a stream opened with this category and these options (`_read` is the
    one Claudio opens: Other, none). Raises OSError with the reason, like `read`."""
    ours = _co_initialize()
    try:
        return _read_in_com(name, category, options)
    except Exception as exc:
        failure = _reason(exc)
    finally:
        if ours:
            comtypes.CoUninitialize()
    raise OSError(failure)


def raw_support() -> list[tuple[str, bool | None]]:
    """(Windows name, does it accept RAW?) of every active microphone; None when the device
    does not say. Raises OSError with the reason, like `read`."""
    ours = _co_initialize()
    try:
        enumerator = cast(Any, AudioUtilities.GetDeviceEnumerator())
        return [
            (name, _raw_property(enumerator.GetDevice(endpoint_id)))
            for endpoint_id, name in _microphones(enumerator).items()
        ]
    except Exception as exc:
        failure = _reason(exc)
    finally:
        if ours:
            comtypes.CoUninitialize()
    raise OSError(failure)


def _raw_property(device: Any) -> bool | None:
    try:
        value = device.OpenPropertyStore(STGM_READ).GetValue(RAW_PROCESSING_SUPPORTED)
    except Exception:  # one device that will not say must not stop the others
        return None
    try:
        answer = value.GetValue()
    finally:
        value.clear()
    return answer if isinstance(answer, bool) else None  # pycaw returns text for an empty value


def _read_in_com(name: str, category: int, options: int) -> Reading:
    enumerator = cast(Any, AudioUtilities.GetDeviceEnumerator())
    endpoints = _microphones(enumerator)
    endpoint = find_endpoint(name, endpoints)
    client = (
        enumerator.GetDevice(endpoint)
        .Activate(IAudioClient2._iid_, comtypes.CLSCTX_ALL, None)
        .QueryInterface(IAudioClient2)
    )
    properties = AudioClientProperties(ctypes.sizeof(AudioClientProperties), 0, category, options)
    client.SetClientProperties(byref(properties))  # before Initialize, as PortAudio does
    mix_format = client.GetMixFormat()
    try:
        client.Initialize(SHARED_MODE, NO_FLAGS, BUFFER_HNS, 0, mix_format, None)
    finally:
        _co_task_mem_free(ctypes.cast(mix_format, c_void_p))
    manager = client.GetService(IAudioEffectsManager._iid_).QueryInterface(IAudioEffectsManager)
    array, count = manager.GetAudioEffects()
    try:
        effects = [
            Effect(str(array[i].id).upper(), array[i].state == EFFECT_ON) for i in range(count)
        ]
    finally:
        if array:  # the API may return none
            _co_task_mem_free(ctypes.cast(array, c_void_p))
    return endpoints[endpoint], effects


def _microphones(enumerator: Any) -> dict[str, str]:
    """{ID: Windows name} of the active microphones. Only the name is read: pycaw's
    GetAllDevices reads every property and warns on those it cannot."""
    collection = enumerator.EnumAudioEndpoints(E_CAPTURE, DEVICE_STATE_ACTIVE)
    microphones: dict[str, str] = {}
    for i in range(collection.GetCount()):
        device = collection.Item(i)
        value = device.OpenPropertyStore(STGM_READ).GetValue(FRIENDLY_NAME)
        try:
            microphones[device.GetId()] = str(value.GetValue())
        finally:
            value.clear()
    return microphones
