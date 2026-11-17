"""MicrophoneChooser: with "auto", when the capture leaves the microphone in use and when it goes
back to Windows' one (the user, 16/11: order while alive). Synthetic levels, a fake clock."""

from __future__ import annotations

from collections import deque

from claudio.audio.switching import MicrophoneChooser, Switch
from claudio.audio.watch import Level, MicrophoneWatch

FRAME_S = 0.08
HEADSET, WEBCAM, USB = 1, 15, 20
NAMES = {
    HEADSET: "Microfono (Wireless Stereo Headset)",
    WEBCAM: "Microfono (Logi C270 HD WebCam)",
    USB: "Microfono (USB Audio)",
}
OFF = -96.0  # the headset switched off (prova S, 21:25:29)
SILENT = -98.0  # the headset on, between two phrases: digital silence, as low as switched off
ROOM = -60.0  # the room alone on the webcam
VOICE = -28.0  # the user speaking
TV = -36.0  # the TV's loudest in prova M, on the headset's microphone


def frames(start: float, end: float, level: float) -> list[Level]:
    """One level per 80 ms frame after `start`, up to `end`, stamped when the frame ends."""
    count = round((end - start) / FRAME_S)
    return [(start + (k + 1) * FRAME_S, level) for k in range(count)]


def heard(
    in_use: list[Level], others: dict[int, list[Level]], name: str = NAMES[HEADSET]
) -> MicrophoneWatch:
    """The watch with the levels of the microphone in use (`name`) and of the other ones."""
    watch = MicrophoneWatch(16000, 1280)
    watch.in_use.extend(in_use)
    watch.in_use_name = name
    for index, levels in others.items():
        watch.levels[index], watch.names[index] = deque(levels), NAMES[index]
    return watch


class Clock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_a_switched_off_headset_and_a_voice_on_the_webcam_switch_after_two_seconds() -> None:
    """R1: the headset goes off at 96 while the user goes on speaking, and the webcam hears him."""
    watch = heard(
        frames(90.0, 96.0, VOICE) + frames(96.0, 98.4, OFF),
        {WEBCAM: frames(90.0, 96.0, ROOM) + frames(96.0, 98.4, VOICE)},
    )
    clock = Clock(97.6)  # off for 1.6 s only
    chooser = MicrophoneChooser(watch, clock)
    assert chooser.choose(None, free=True) is None
    clock.now = 98.4
    assert chooser.choose(None, free=True) == Switch(
        WEBCAM,
        NAMES[WEBCAM],
        f"Passo al microfono {NAMES[WEBCAM]}: {NAMES[HEADSET]} muto (voce -28 dBFS)",
    )


def test_a_quiet_headset_and_the_room_on_the_webcam_do_not_switch() -> None:
    """Case 1: the headset's digital silence between two phrases is as low as switched off;
    mute counts only while another microphone hears a voice."""
    watch = heard(frames(90.0, 100.0, SILENT), {WEBCAM: frames(90.0, 100.0, ROOM)})
    assert MicrophoneChooser(watch, Clock(100.0)).choose(None, free=True) is None


def test_the_tv_on_the_webcam_is_no_voice() -> None:
    watch = heard(frames(90.0, 100.0, SILENT), {WEBCAM: frames(90.0, 100.0, TV)})
    assert MicrophoneChooser(watch, Clock(100.0)).choose(None, free=True) is None


def test_a_voice_is_240_ms_over_the_threshold_in_the_last_two_seconds() -> None:
    """Two frames (160 ms) are a knock; the third makes a voice, wherever it falls in the 2 s."""
    two = frames(90.0, 99.0, ROOM) + frames(99.0, 99.16, VOICE) + frames(99.16, 100.0, ROOM)
    three = [*frames(90.0, 98.2, ROOM), (98.3, VOICE), (99.0, VOICE), (99.9, VOICE)]
    old = frames(90.0, 97.0, ROOM) + frames(97.0, 97.8, VOICE) + frames(97.8, 100.0, ROOM)
    for webcam, switched in [(two, False), (three, True), (old, False)]:
        watch = heard(frames(90.0, 100.0, OFF), {WEBCAM: webcam})
        switch = MicrophoneChooser(watch, Clock(100.0)).choose(None, free=True)
        assert (switch is not None) is switched


def test_the_microphone_with_the_loudest_voice_is_chosen() -> None:
    watch = heard(
        frames(90.0, 100.0, OFF),
        {WEBCAM: frames(90.0, 100.0, -30.0), USB: frames(90.0, 100.0, -25.0)},
    )
    switch = MicrophoneChooser(watch, Clock(100.0)).choose(None, free=True)
    assert switch is not None and switch.index == USB


def test_an_unknown_microphone_is_never_chosen_and_never_mute() -> None:
    """Case 2: a microphone with no level (a cold endpoint, a stream that did not start)."""
    off, voice = frames(90.0, 100.0, OFF), frames(90.0, 100.0, VOICE)
    unknown_webcam = heard(off, {WEBCAM: [], USB: voice})
    switch = MicrophoneChooser(unknown_webcam, Clock(100.0)).choose(None, free=True)
    assert switch is not None and switch.index == USB
    only_unknown = heard(off, {WEBCAM: []})
    assert MicrophoneChooser(only_unknown, Clock(100.0)).choose(None, free=True) is None
    unknown_in_use = heard([], {WEBCAM: voice})
    assert MicrophoneChooser(unknown_in_use, Clock(100.0)).choose(None, free=True) is None
    gone_quiet = heard(frames(90.0, 97.0, OFF), {WEBCAM: voice})  # no level for 3 s
    assert MicrophoneChooser(gone_quiet, Clock(100.0)).choose(None, free=True) is None


def test_back_to_windows_microphone_once_it_hears_a_voice_again() -> None:
    """R3: Claudio on the webcam after R1, the headset (Windows' one) switched on again."""
    webcam = frames(90.0, 100.0, ROOM)
    knock = frames(90.0, 98.0, OFF) + frames(98.0, 98.16, VOICE) + frames(98.16, 100.0, SILENT)
    alive = frames(90.0, 98.0, OFF) + frames(98.0, 98.24, VOICE) + frames(98.24, 100.0, SILENT)
    on_webcam = NAMES[WEBCAM]
    knocked = MicrophoneChooser(heard(webcam, {HEADSET: knock}, on_webcam), Clock(100.0))
    assert knocked.choose(HEADSET, free=True) is None
    chooser = MicrophoneChooser(heard(webcam, {HEADSET: alive}, on_webcam), Clock(100.0))
    assert chooser.choose(None, free=True) is None  # on Windows' one already: nowhere to go back
    assert chooser.choose(HEADSET, free=True) == Switch(
        None, NAMES[HEADSET], f"Torno al microfono di Windows {NAMES[HEADSET]}: di nuovo vivo"
    )


def test_back_to_windows_microphone_waits_until_the_voice_is_over() -> None:
    """Going back in the middle of «Claudio, …» loses the phrase the webcam was hearing:
    800 ms with no voice first (the user, after the T3 review)."""
    watch = heard(
        frames(90.0, 100.0, ROOM),
        {HEADSET: frames(90.0, 99.0, OFF) + frames(99.0, 100.0, VOICE)},
        NAMES[WEBCAM],
    )
    clock = Clock(100.0)
    chooser = MicrophoneChooser(watch, clock)
    assert chooser.choose(HEADSET, free=True) is None  # he is still speaking
    watch.in_use.extend(frames(100.0, 101.7, ROOM))
    watch.levels[HEADSET].extend(frames(100.0, 101.0, VOICE) + frames(101.0, 101.7, SILENT))
    clock.now = 101.7  # over for 700 ms
    assert chooser.choose(HEADSET, free=True) is None
    watch.in_use.extend(frames(101.7, 101.9, ROOM))
    watch.levels[HEADSET].extend(frames(101.7, 101.9, SILENT))
    clock.now = 101.9
    switch = chooser.choose(HEADSET, free=True)
    assert switch is not None and switch.index is None


def test_a_short_pause_mid_phrase_does_not_switch_back() -> None:
    headset = frames(90.0, 98.0, OFF) + frames(98.0, 99.0, VOICE) + frames(99.0, 99.4, SILENT)
    watch = heard(frames(90.0, 99.4, ROOM), {HEADSET: headset}, NAMES[WEBCAM])
    clock = Clock(99.4)  # a 400 ms pause to think
    chooser = MicrophoneChooser(watch, clock)
    assert chooser.choose(HEADSET, free=True) is None
    watch.in_use.extend(frames(99.4, 100.0, ROOM))
    watch.levels[HEADSET].extend(frames(99.4, 100.0, VOICE))
    clock.now = 100.0
    assert chooser.choose(HEADSET, free=True) is None


def test_back_to_windows_waits_for_the_voice_on_the_one_in_use_not_on_the_others() -> None:
    """The webcam in use still hears the user: no switch. A third microphone does not count: a
    noisy room there would put the switch off for ever."""
    headset = frames(90.0, 98.0, OFF) + frames(98.0, 98.8, VOICE) + frames(98.8, 100.0, SILENT)
    webcam = frames(90.0, 98.0, ROOM) + frames(98.0, 99.6, VOICE) + frames(99.6, 100.0, ROOM)
    speaking = heard(webcam, {HEADSET: headset}, NAMES[WEBCAM])
    assert MicrophoneChooser(speaking, Clock(100.0)).choose(HEADSET, free=True) is None
    noisy = heard(
        frames(90.0, 100.0, ROOM),
        {HEADSET: headset, USB: frames(90.0, 100.0, VOICE)},
        NAMES[WEBCAM],
    )
    switch = MicrophoneChooser(noisy, Clock(100.0)).choose(HEADSET, free=True)
    assert switch is not None and switch.index is None


def test_windows_microphone_unknown_is_never_gone_back_to() -> None:
    watch = heard(frames(90.0, 100.0, OFF), {WEBCAM: [], USB: frames(90.0, 100.0, ROOM)})
    assert MicrophoneChooser(watch, Clock(100.0)).choose(WEBCAM, free=True) is None


def test_windows_microphone_never_watched_is_never_gone_back_to() -> None:
    """S14: Windows' microphone is not watched at all (Bluetooth Hands-Free, an MME name): no
    level to go back on, and no error in the capture loop."""
    watch = heard(frames(90.0, 100.0, ROOM), {USB: frames(90.0, 100.0, VOICE)}, NAMES[WEBCAM])
    assert MicrophoneChooser(watch, Clock(100.0)).choose(HEADSET, free=True) is None


def test_a_microphone_reopened_less_than_two_seconds_ago_is_not_mute_yet() -> None:
    """S1: the streams reopened 1.2 s ago and the headset has been silent since (case 1: its
    digital silence) while the webcam hears the user: mute only for all of SWITCH_DEAD_S."""
    watch = heard(frames(98.8, 100.0, SILENT), {WEBCAM: frames(90.0, 100.0, VOICE)})
    assert MicrophoneChooser(watch, Clock(100.0)).choose(None, free=True) is None


def test_users_softest_voice_on_the_webcam_is_a_voice() -> None:
    """S4: the user's voice on the C270 at -33, just over VOICE_DBFS (-34, its 5th percentile)."""
    watch = heard(frames(90.0, 100.0, OFF), {WEBCAM: frames(90.0, 100.0, -33.0)})
    switch = MicrophoneChooser(watch, Clock(100.0)).choose(None, free=True)
    assert switch is not None and switch.index == WEBCAM


def test_a_switch_found_while_claudio_is_busy_waits_for_him_to_be_free() -> None:
    """Found while he speaks, made once he is idle, though the voice is gone by then."""
    watch = heard(
        frames(90.0, 100.0, OFF), {WEBCAM: frames(90.0, 99.0, VOICE) + frames(99.0, 100.0, ROOM)}
    )
    clock = Clock(100.0)
    chooser = MicrophoneChooser(watch, clock)
    assert chooser.choose(None, free=False) is None
    watch.in_use.extend(frames(100.0, 102.0, OFF))
    watch.levels[WEBCAM].extend(frames(100.0, 102.0, ROOM))
    clock.now = 102.0
    assert chooser.choose(None, free=False) is None
    switch = chooser.choose(None, free=True)
    assert switch is not None and switch.index == WEBCAM
    assert chooser.choose(None, free=True) is None  # made once


def test_a_mute_switch_waiting_is_dropped_when_the_microphone_in_use_speaks_again() -> None:
    watch = heard(
        frames(90.0, 100.0, OFF), {WEBCAM: frames(90.0, 99.0, VOICE) + frames(99.0, 100.0, ROOM)}
    )
    clock = Clock(100.0)
    chooser = MicrophoneChooser(watch, clock)
    assert chooser.choose(None, free=False) is None
    watch.in_use.extend(frames(100.0, 100.4, VOICE) + frames(100.4, 101.0, SILENT))
    watch.levels[WEBCAM].extend(frames(100.0, 101.0, ROOM))
    clock.now = 101.0
    assert chooser.choose(None, free=False) is None
    assert chooser.choose(None, free=True) is None


def test_a_switch_back_waiting_is_kept_while_windows_microphone_is_quiet() -> None:
    """R3 waits too, also through the headset's digital silence between two phrases."""
    headset = frames(90.0, 99.0, OFF) + frames(99.0, 99.4, VOICE) + frames(99.4, 100.0, SILENT)
    watch = heard(frames(90.0, 100.0, ROOM), {HEADSET: headset})
    clock = Clock(100.0)
    chooser = MicrophoneChooser(watch, clock)
    assert chooser.choose(HEADSET, free=False) is None
    watch.in_use.extend(frames(100.0, 103.0, ROOM))
    watch.levels[HEADSET].extend(frames(100.0, 103.0, SILENT))
    clock.now = 103.0
    switch = chooser.choose(HEADSET, free=True)
    assert switch is not None and switch.index is None


def test_a_switch_waiting_is_forgotten_with_the_streams() -> None:
    """The capture reopens (Windows changed, an error): the indexes it named may be gone."""
    watch = heard(frames(90.0, 100.0, OFF), {WEBCAM: frames(90.0, 100.0, VOICE)})
    chooser = MicrophoneChooser(watch, Clock(100.0))
    assert chooser.choose(None, free=False) is None
    chooser.forget()
    watch.in_use.clear()
    watch.levels, watch.names = {}, {}
    assert chooser.choose(None, free=True) is None
