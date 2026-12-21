import json
import logging
import sys

import pytest

from claudio.audio import devices
from claudio.audio.capture import apply_gain
from claudio.audio.devices import MicrophoneForOutput, resolve_device
from claudio.logging_setup import JsonFormatter, setup_logging

DEVICES = [
    {
        "name": "Microsoft Sound Mapper - Input",
        "hostapi": 0,
        "max_input_channels": 2,
        "max_output_channels": 0,
    },
    {
        "name": "Cuffie (HyperX Cloud)",
        "hostapi": 0,
        "max_input_channels": 0,
        "max_output_channels": 2,
    },
    {
        "name": "Microfono (HyperX Cloud)",
        "hostapi": 0,
        "max_input_channels": 1,
        "max_output_channels": 0,
    },
]


def test_default_and_index() -> None:
    assert resolve_device("", "input", DEVICES, HOSTAPIS) is None
    assert resolve_device(2, "input", DEVICES, HOSTAPIS) == 2
    assert resolve_device("1", "output", DEVICES, HOSTAPIS) == 1


def test_partial_name_respects_direction() -> None:
    assert resolve_device("hyperx", "input", DEVICES, HOSTAPIS) == 2
    assert resolve_device("HyperX", "output", DEVICES, HOSTAPIS) == 1


def test_unknown_name() -> None:
    with pytest.raises(ValueError, match="list_audio_devices"):
        resolve_device("Blue Yeti", "input", DEVICES, HOSTAPIS)


def test_json_formatter_includes_extra_fields() -> None:
    record = logging.makeLogRecord(
        {
            "msg": "Azione %s",
            "args": ("x",),
            "levelname": "INFO",
            "name": "t",
            "command": "open_chrome",
        }
    )
    payload = json.loads(JsonFormatter().format(record))
    assert payload["msg"] == "Azione x" and payload["command"] == "open_chrome"


def test_setup_logging_writes_json_file(tmp_path) -> None:
    setup_logging(tmp_path, "INFO")
    assert logging.getLogger("httpx2").level == logging.WARNING  # one INFO line per request
    logging.getLogger("claudio.test").info("ciao à", extra={"route": "local"})
    for handler in logging.getLogger().handlers:
        handler.flush()
    line = (tmp_path / "claudio.log.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1]
    assert json.loads(line)["route"] == "local"
    for handler in list(logging.getLogger().handlers):
        handler.close()
        logging.getLogger().removeHandler(handler)


HOSTAPIS = [{"name": "MME"}, {"name": "Windows DirectSound"}, {"name": "Windows WASAPI"}]
SAME_NAME = [
    {
        "name": "Altoparlanti (Wireless Stereo H",
        "hostapi": 0,
        "max_input_channels": 0,
        "max_output_channels": 2,
    },
    {
        "name": "Altoparlanti (Wireless Stereo Headset)",
        "hostapi": 1,
        "max_input_channels": 0,
        "max_output_channels": 2,
    },
    {
        "name": "Altoparlanti (Wireless Stereo Headset)",
        "hostapi": 2,
        "max_input_channels": 0,
        "max_output_channels": 2,
    },
]


def test_wasapi_wins_when_names_tie() -> None:
    assert resolve_device("Wireless Stereo", "output", SAME_NAME, HOSTAPIS) == 2


def test_first_match_without_wasapi() -> None:
    assert resolve_device("Wireless Stereo", "output", SAME_NAME[:2], HOSTAPIS) == 0


def test_input_gain_boosts_and_limits_instead_of_wrapping() -> None:
    import numpy as np

    frame = np.array([0, 1000, -1000, 12000, -12000, 20000, 32767], dtype=np.int16)
    boosted = apply_gain(frame, 10 ** (6 / 20))
    assert boosted.dtype == np.int16
    assert list(boosted[:3]) == [0, 1995, -1995]  # quiet samples: just the boost
    assert 23900 < boosted[3] < 23950 and boosted[4] == -boosted[3]  # just over the knee
    assert boosted[3] < boosted[5] < boosted[6] < 32767  # bent, still ordered: no flat tops
    overdriven = apply_gain(np.array([20000, -32768], dtype=np.int16), 10 ** (12 / 20))
    assert list(overdriven) == [32767, -32767]  # far over full scale: at the top, not wrapped
    untouched = apply_gain(frame, 1.0)  # no gain: the frame as the microphone gave it
    assert untouched is not frame and list(untouched) == list(frame)


def test_microphone_key_is_the_same_under_every_host_api() -> None:
    from claudio.audio.devices import microphone_key

    wasapi = microphone_key("Microfono (Wireless Stereo Headset) (Windows WASAPI)")
    mme = microphone_key("Microfono (Wireless Stereo Head (MME)")
    assert wasapi == mme == "Microfono (Wireless Stereo Head"
    assert microphone_key("Mic") == "Mic"


WASAPI_DEFAULTS = [
    {"name": "MME", "default_output_device": 0, "default_input_device": -1},
    {"name": "Windows DirectSound", "default_output_device": 1, "default_input_device": -1},
    {"name": "Windows WASAPI", "default_output_device": 2, "default_input_device": -1},
]


def test_empty_spec_means_the_wasapi_default() -> None:
    from claudio.audio.devices import default_device

    assert resolve_device("", "output", SAME_NAME, WASAPI_DEFAULTS) == 2
    assert default_device("input", SAME_NAME, WASAPI_DEFAULTS) is None  # no default: PortAudio's
    assert default_device("output", SAME_NAME, WASAPI_DEFAULTS[:2]) is None  # no WASAPI


def test_windows_endpoint_name_finds_its_device() -> None:
    from claudio.audio.devices import match_endpoint

    name = "Altoparlanti (Wireless Stereo Headset)"
    assert match_endpoint(name, "output", SAME_NAME, HOSTAPIS) == 2
    assert match_endpoint(name, "output", SAME_NAME[:1], HOSTAPIS) == 0  # MME cuts the name
    assert match_endpoint(name, "input", SAME_NAME, HOSTAPIS) is None
    assert (
        match_endpoint(
            "Odyssey G80SD (NVIDIA High Definition Audio)", "output", SAME_NAME, HOSTAPIS
        )
        is None
    )


MONITOR_OUT = "Odyssey G80SD (NVIDIA High Definition Audio)"
HEADSET_OUT = "Altoparlanti (2- Wireless Stereo Headset)"
WEBCAM_MIC = "Microfono (Logi C270 HD WebCam)"
HEADSET_MIC = "Microfono (2- Wireless Stereo Headset)"
WINDOWS_MIC = "Microfono (USB)"  # Windows' own choice: neither of the two
BY_OUTPUT = {"odyssey g80sd": "c270", "Wireless Stereo Headset": "Wireless Stereo Headset"}


@pytest.mark.parametrize(
    ("output", "connected", "expected"),
    [
        (MONITOR_OUT, [HEADSET_MIC, WEBCAM_MIC], WEBCAM_MIC),
        (HEADSET_OUT, [WEBCAM_MIC, HEADSET_MIC], HEADSET_MIC),
        (MONITOR_OUT, [HEADSET_MIC], WINDOWS_MIC),  # the webcam is not connected
        ("Altoparlanti (Bluetooth)", [HEADSET_MIC, WEBCAM_MIC], WINDOWS_MIC),  # no pair
        (None, [HEADSET_MIC, WEBCAM_MIC], WINDOWS_MIC),  # no output, or not readable
    ],
)
def test_the_microphone_goes_with_the_output(
    output: str | None, connected: list[str], expected: str
) -> None:
    """the user, 21/12: the webcam with the speakers, the headset's in the headset."""
    microphone = MicrophoneForOutput(
        BY_OUTPUT, lambda: output, lambda: connected, lambda: WINDOWS_MIC
    )
    assert microphone() == expected


def test_without_pairs_the_microphone_is_windows_one() -> None:
    microphone = MicrophoneForOutput({}, lambda: MONITOR_OUT, lambda: [WEBCAM_MIC], lambda: "USB")
    assert microphone() == "USB"


@pytest.mark.skipif(sys.platform != "win32", reason="Core Audio")
def test_an_unreadable_microphone_list_is_an_empty_one(monkeypatch) -> None:
    """The capture asks every 2 s while it listens: a COM error must not reach it."""
    from claudio.audio import wasapi

    def broken() -> list[str]:
        raise OSError("errore COM 0x80070005")

    monkeypatch.setattr(wasapi, "input_names", broken)
    assert devices.connected_microphones() == []
