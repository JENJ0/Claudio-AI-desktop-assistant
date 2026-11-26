"""A reply lowered because a voice talks over it (ducking) is logged with that voice's level."""

import logging

import pytest

from claudio.config import load_settings
from tests.unit.test_conversation import LongSpeaker, barge, build, speak_over
from tests.unit.test_own_sound import (
    HEADSET_MIC,
    HEADSET_OUT,
    MONITOR,
    WEBCAM_MIC,
    named_gain,
)

WEBCAM_PAIR = (("C270", "Odyssey G80SD", 0.15),)


async def test_lowering_the_reply_is_logged_with_the_voice_level(
    fake_vad, vad_settings, make_frames, matcher, caplog
) -> None:
    """Nobody could tell when ducking fired; its level is the data barge_in_min_dbfs is
    tuned on."""
    speaker = LongSpeaker()
    assistant, _, _, _ = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono"],
        window_s=0.0,
        speaker=speaker,
        barge_in=barge(vad_settings, ["eh"]),
    )
    assistant.input_gain_db = 6.0  # IT-1 merge: barge_in_min_dbfs is measured before the gain
    with caplog.at_level(logging.INFO, logger="claudio.app"):
        await speak_over(assistant, make_frames, speaker)
    assert speaker.ducks == [0.3, None]
    message = "Abbasso la risposta a %.2f: voce a %.0f dBFS (%.0f prima del guadagno)"
    lowered = [r for r in caplog.records if r.msg == message]
    assert len(lowered) == 1
    volume, level, before = lowered[0].args
    assert volume == 0.3
    assert before == level - 6.0
    assert assistant.barge_in is not None and before >= assistant.barge_in.min_dbfs


@pytest.mark.parametrize(
    ("microphone", "output", "volume"),
    [
        (WEBCAM_MIC, MONITOR, 0.15),
        (HEADSET_MIC, MONITOR, 0.3),
        (HEADSET_MIC, HEADSET_OUT, 0.3),
        (WEBCAM_MIC, HEADSET_OUT, 0.3),
        (None, MONITOR, 0.3),  # no automatic gain: the microphone has no name
        (WEBCAM_MIC, "", 0.3),  # the output's name could not be read
    ],
)
def test_the_duck_volume_follows_the_pair(
    fake_vad, vad_settings, matcher, microphone: str | None, output: str, volume: float
) -> None:
    listener = barge(vad_settings, [], duck_volume_by_pair=WEBCAM_PAIR)
    assistant, speaker, _, _ = build(
        fake_vad, vad_settings, matcher, ["x"], barge_in=listener, speaker=LongSpeaker()
    )
    assistant.level = named_gain(microphone, 0.0)
    speaker.output_name = output
    assert assistant._duck_volume(listener) == volume


async def test_the_reply_ducks_deeper_on_the_webcam_with_the_monitor(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    """26/11 (W2, the user): the room's voices on the webcam with the monitor: 0.15 (-16.5 dB)."""
    speaker = LongSpeaker()
    speaker.output_name = MONITOR
    assistant, _, _, _ = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono"],
        window_s=0.0,
        speaker=speaker,
        barge_in=barge(vad_settings, ["eh"], duck_volume_by_pair=WEBCAM_PAIR),
    )
    assistant.level = named_gain(WEBCAM_MIC, 0.0)
    await speak_over(assistant, make_frames, speaker)
    assert speaker.ducks == [0.15, None]


def raising(audio):
    raise RuntimeError("Whisper is down")


@pytest.mark.parametrize(
    ("heard", "needs_name"),
    [
        ("eh", False),  # noise
        (None, False),  # Whisper fails
        ("Sono le 14 e 5.", False),  # taken for the reply's echo
        ("aspetta, raccontami una barzelletta", True),  # not for Claudio
    ],
)
async def test_a_false_duck_comes_back_to_full_volume(
    fake_vad, vad_settings, make_frames, matcher, heard: str | None, needs_name: bool
) -> None:
    """Review 5: the room's voices lowered the reply to 0.15; whatever Whisper's verdict
    (noise, error, echo, words not for Claudio) the reply goes back to full volume, uncut."""
    speaker = LongSpeaker()
    speaker.output_name = MONITOR
    listener = barge(
        vad_settings, [heard or ""], duck_volume_by_pair=WEBCAM_PAIR, needs_name=needs_name
    )
    if heard is None:
        listener.transcribe = raising
    assistant, _, _, _ = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono"],
        window_s=0.0,
        speaker=speaker,
        barge_in=listener,
    )
    assistant.level = named_gain(WEBCAM_MIC, 0.0)
    await speak_over(assistant, make_frames, speaker)
    assert speaker.ducks[0] == 0.15 and speaker.ducks[-1] is None
    assert not speaker.cut


def test_the_shipped_duck_pair_names_the_real_devices() -> None:
    """The toml's parts sit inside the names the app sees: the webcam's microphone cut at 31
    characters, the monitor's output."""
    [(microphone, output, _)] = load_settings().conversation.duck_volume_by_pair
    assert microphone.casefold() in WEBCAM_MIC.casefold()
    assert output.casefold() in MONITOR.casefold()
