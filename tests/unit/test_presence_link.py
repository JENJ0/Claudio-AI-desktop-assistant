"""The thread between Claudio and the graphics, with real little processes at the other end:
only a real pipe fills up and stops whoever writes in it."""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from claudio.app import State
from claudio.config import PresenceSettings
from claudio.presence import extended
from claudio.presence.__main__ import options
from claudio.presence.extended import panel_command
from claudio.presence.follow import follow, load_style, save_style, start_presence, wide_bar
from claudio.presence.link import Presence, graphics_command
from claudio.presence.link import _popen as real_popen  # conftest.py takes it away from the tests
from claudio.presence.messages import HEIGHTS, SIZES, WIDTHS, parse
from claudio.presence.palette import PALETTES
from claudio.presence.shape import SHAPES
from claudio.system import OFF, ON, SystemControl

DEAF = "import time; time.sleep(60)"
DYING = "pass"
# Writes down what it hears; answers the photo; "die" ends it.
GOOD = """
import json, sys
for line in sys.stdin:
    message = json.loads(line)
    print(line.strip(), file=open(sys.argv[1], "a"), flush=True)
    if message.get("on"): print(json.dumps({"done": "photo"}), flush=True)
    if message.get("step"): print(json.dumps({"size": "small"}), flush=True)
    if message["do"] == "die": sys.exit("caduto")
"""


@pytest.fixture
def heard(tmp_path: Path) -> Callable[[], list[dict[str, Any]]]:
    notes = tmp_path / "heard.txt"
    notes.touch()
    return lambda: [json.loads(line) for line in notes.read_text().splitlines()]


@pytest.fixture
def link(tmp_path: Path) -> Iterator[Callable[..., Presence]]:
    made: list[Presence] = []

    def new(code: str, **more: Any) -> Presence:
        command = [sys.executable, "-S", "-c", code, str(tmp_path / "heard.txt")]
        made.append(Presence(command, **{"popen": real_popen, **more}))
        made[-1].start()
        return made[-1]

    yield new
    for one in made:
        one.close()


def until(test: Callable[[], Any], limit: float = 5.0) -> None:
    end = time.monotonic() + limit
    while not test():
        assert time.monotonic() < end, "never happened"
        time.sleep(0.01)


def test_messages_arrive_in_order(link: Any, heard: Any) -> None:
    one = link(GOOD)
    one.send(do="state", state="listen")
    one.send(do="say", text="È sereno.", in_s=0.1)
    until(lambda: len(heard()) == 2)
    assert heard() == [
        {"do": "state", "state": "listen"},
        {"do": "say", "text": "È sereno.", "in_s": 0.1},
    ]


def test_a_graphics_that_does_not_read_never_holds_claudio(link: Any) -> None:
    one = link(DEAF)
    until(lambda: one.alive)
    start = time.perf_counter()
    for i in range(10_000):
        one.send(do="say", text=f"frase numero {i} abbastanza lunga da riempire la pipe", in_s=0)
    assert time.perf_counter() - start < 0.5
    start = time.perf_counter()
    one.close()
    assert time.perf_counter() - start < 2
    assert not one.alive


def test_photo_waits_for_the_bar_to_be_out(link: Any, heard: Any) -> None:
    one = link(GOOD)
    one.send(do="state", state="think")
    until(heard)
    with one.photo():
        assert heard()[-1] == {"do": "photo", "on": True}
    until(lambda: heard()[-1] == {"do": "photo", "on": False})


def test_photo_is_taken_anyway_when_nobody_answers(link: Any) -> None:
    one = link(DEAF)
    until(lambda: one.alive)
    start = time.perf_counter()
    with one.photo():
        assert 0.25 < time.perf_counter() - start < 0.6


def test_photo_does_not_wait_for_a_graphics_that_is_not_there() -> None:
    one = Presence([sys.executable, "-c", DYING])  # never started
    start = time.perf_counter()
    with one.photo():
        assert time.perf_counter() - start < 0.05


def test_bar_comes_back_even_if_the_photo_fails(link: Any, heard: Any) -> None:
    one = link(GOOD)
    one.send(do="state", state="think")
    until(heard)
    with pytest.raises(OSError), one.photo():
        raise OSError("no screen")
    until(lambda: heard()[-1] == {"do": "photo", "on": False})


def test_it_starts_again_as_it_was(link: Any, heard: Any) -> None:
    said: list[dict[str, Any]] = []
    one = link(GOOD)
    one.subscribe(said.append)
    one.subscribe(lambda _answer: 1 / 0)  # whoever listens never stops the others
    one.subscribe(said.append)
    one.send(do="state", state="speak")
    one.send(do="size", step=-1)
    until(lambda: len(said) == 2)
    assert (said, one.size) == ([{"size": "small"}] * 2, "small")
    before = len(heard())
    one.send(do="die")
    until(lambda: len(heard()) >= before + 3)
    assert heard()[before + 1 :] == [
        {"do": "size", "size": "small", "again": True},
        {"do": "state", "state": "speak"},
    ]
    assert said[2:4] == [{"panel": None}] * 2  # without the bar, the panel has no place


def test_a_restarted_graphics_keeps_the_style(link: Any, heard: Any) -> None:
    """Its command still has the colour of the start."""
    one = link(GOOD)
    one.send(do="style", color="oro", shape="nucleo")
    one.send(do="style", color="rubino", shape="esagoni")
    until(lambda: len(heard()) == 2)
    one.send(do="die")
    until(lambda: len(heard()) >= 4)
    assert heard()[3:] == [{"do": "style", "color": "rubino", "shape": "esagoni"}]


def test_a_restarted_graphics_still_holds_the_command_on_top(link: Any, heard: Any) -> None:
    one = link(GOOD)
    one.send(do="hold", on=True)
    until(lambda: len(heard()) == 1)
    one.send(do="die")
    until(lambda: len(heard()) >= 3)
    assert heard()[2:] == [{"do": "hold", "on": True}]


def test_three_restarts_in_ten_minutes_and_no_more(
    link: Any, caplog: pytest.LogCaptureFixture
) -> None:
    started: list[Any] = []

    def counted(command: Any) -> Any:
        started.append(command)
        return subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )

    said: list[dict[str, Any]] = []
    one = link(DYING, popen=counted, size="big")
    one.subscribe(said.append)
    until(lambda: one.given_up)
    until(lambda: said[-1:] == [{"size": "hidden"}])  # there is no bar any more
    assert one.size == "hidden"
    assert len(started) == 4
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1
    one.send(do="state", state="listen")  # and nobody minds
    with one.photo():
        pass


def test_restarts_far_apart_are_always_allowed(link: Any) -> None:
    clock = iter(range(0, 1_000_000, 300))  # one every five minutes
    started: list[int] = []

    def popen(command: Any) -> Any:
        started.append(1)
        if len(started) > 8:
            raise OSError("enough")
        return subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )

    one = link(DYING, popen=popen, clock=lambda: float(next(clock)))
    until(lambda: len(started) > 8)
    until(lambda: one.given_up)  # a program that cannot even start is not tried again


def test_what_it_says_goes_to_the_log(link: Any, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    one = link(GOOD)
    one.send(do="die")
    until(lambda: any("caduto" in r.getMessage() for r in caplog.records))


def test_command_is_understood_by_the_graphics() -> None:
    command = graphics_command(
        color="oro",
        shape="esagoni",
        wide=45,
        high=40.5,
        size="small",
        fps_rest=10,
        fps_active=20,
    )
    assert command[:3] == [sys.executable, "-m", "claudio.presence"]
    chosen = options(command[3:])
    assert vars(chosen) == {
        "color": "oro",
        "shape": "esagoni",
        "wide": 45,
        "high": 40.5,
        "size": "small",
        "fps_rest": 10,
        "fps_active": 20,
    }


def test_odd_words_do_not_deafen_the_listener(link: Any, caplog: pytest.LogCaptureFixture) -> None:
    """A line that nobody reads would sooner or later stop the graphics."""
    caplog.set_level(logging.INFO)
    odd = 'import time\nfor x in ("3", "[]", "\\xe8", "last"): print(x, flush=True)\ntime.sleep(60)'
    link(odd)
    until(lambda: any("last" in r.getMessage() for r in caplog.records))


# ---------- following Claudio ----------


class FakePresence:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    def send(self, **message: Any) -> None:
        assert parse(json.dumps(message).encode()) is not None  # the graphics understands it
        self.sent.append(message)

    @property
    def state(self) -> str:
        return [m["state"] for m in self.sent if m["do"] == "state"][-1]


class FakeAssistant:
    state = State.IDLE
    name_only = False

    def __init__(self) -> None:
        self.listeners: list[Callable[[State], None]] = []

    def subscribe(self, listener: Callable[[State], None]) -> None:
        self.listeners.append(listener)

    def subscribe_heard(self, listener: Callable[[str], None]) -> None:
        self.heard = listener

    def subscribe_called(self, listener: Callable[[str], None]) -> None:
        self.called = listener

    def subscribe_asking(self, listener: Callable[[bool], None]) -> None:
        self.asking = listener

    def subscribe_session(self, listener: Callable[[float], None]) -> None:
        self.session = listener

    def go(self, state: State) -> None:
        self.state = state
        for listener in self.listeners:
            listener(state)


@pytest.fixture
def followed() -> tuple[FakePresence, FakeAssistant, SystemControl, Any]:
    presence, assistant, system = FakePresence(), FakeAssistant(), SystemControl()
    speaker = type("Speaker", (), {"on_sentence": None})()
    follow(presence, assistant, system, speaker)  # type: ignore[arg-type]
    return presence, assistant, system, speaker


def test_the_wide_bar_follows_too() -> None:
    presence, assistant, system = FakePresence(), FakeAssistant(), SystemControl()
    speaker = type("Speaker", (), {"on_sentence": None})()
    seen: list[Any] = []
    close = staticmethod(lambda: seen.append("closed"))
    ready = staticmethod(lambda: seen.append("get ready"))
    word = staticmethod(lambda *word: seen.append(word))
    does = {"state": seen.append, "word": word, "close": close, "get_ready": ready, "called": word}
    wide = type("Wide", (), does)
    follow(presence, assistant, system, speaker, wide)  # type: ignore[arg-type]
    assistant.go(State.RESPONDING)
    speaker.on_sentence("È sereno.", 0.1)  # the words come one at a time
    speaker.on_word("È sereno.", 0, "Fa")
    assistant.go(State.LISTENING)
    assert seen == ["idle", "get ready", "responding", ("È sereno.", 0, "Fa"), "listening"]
    seen.clear()
    system.apply(OFF)
    assert seen == ["idle", "closed"]  # nobody left to read or to write to
    seen.clear()
    assistant.go(State.TRANSCRIBING)  # off, he hears the whole room: it is not for him
    system.apply(ON)
    assert seen == ["idle", "transcribing"]


def test_his_phrase_is_told_before_the_answer() -> None:
    presence, assistant, system = FakePresence(), FakeAssistant(), SystemControl()
    speaker = type("Speaker", (), {"on_sentence": None})()
    heard: list[str] = []
    nothing = staticmethod(lambda *_: None)
    does = {k: nothing for k in ("state", "word", "close", "get_ready", "called")}
    wide = type("Wide", (), {**does, "heard": staticmethod(heard.append)})
    follow(presence, assistant, system, speaker, wide)  # type: ignore[arg-type]
    assistant.go(State.TRANSCRIBING)
    assistant.heard("che ore sono")
    assert presence.sent[-1] == {"do": "state", "state": "think", "text": "che ore sono"}
    assert heard == ["che ore sono"]


def test_a_question_of_his_is_amber_until_the_answer_is_said(followed: Any) -> None:
    presence, assistant, _, _ = followed
    assistant.go(State.LISTENING)  # Claudio changes state first, then he says that he asks
    assistant.asking(True)
    assert presence.state == "ask"
    assistant.go(State.TRANSCRIBING)
    assert presence.state == "think"
    assistant.asking(False)
    assert presence.state == "think"
    assistant.go(State.LISTENING)
    assert presence.state == "listen"


async def test_an_action_that_wants_the_name_is_written_in_the_bar() -> None:
    presence, assistant, system = FakePresence(), FakeAssistant(), SystemControl()
    speaker = type("Speaker", (), {"on_sentence": None})()
    wanted = ""
    follow(presence, assistant, system, speaker, named=lambda: wanted)  # type: ignore[arg-type]
    assistant.go(State.LISTENING)
    assert presence.sent[-1] == {"do": "state", "state": "listen"}
    wanted = "confermo"
    assistant.go(State.LISTENING)
    asks = {"do": "state", "state": "ask", "words": "Di' «Claudio, confermo»"}
    assert presence.sent[-1] == asks
    assistant.session(41.0)
    assert presence.sent[-1] == {**asks, "left_s": 41.0}
    assistant.go(State.TRANSCRIBING)
    assert presence.sent[-1] == {"do": "state", "state": "think"}
    system.apply(OFF)
    assert presence.sent[-1] == {"do": "state", "state": "off"}


def test_while_others_talk_the_bar_says_to_call_him(followed: Any) -> None:
    presence, assistant, _, _ = followed
    assistant.name_only = True
    assistant.go(State.LISTENING)
    assert presence.sent[-1] == {"do": "state", "state": "listen", "words": "Di' «Claudio»"}
    assistant.go(State.TRANSCRIBING)
    assert presence.sent[-1] == {"do": "state", "state": "think"}


async def test_an_action_that_waits_comes_before_the_others_talking() -> None:
    """A video plays and a command waits for its yes: the bar says how to give it."""
    presence, assistant, system = FakePresence(), FakeAssistant(), SystemControl()
    speaker = type("Speaker", (), {"on_sentence": None})()
    follow(presence, assistant, system, speaker, named=lambda: "confermo")  # type: ignore[arg-type]
    assistant.name_only = True
    assistant.go(State.LISTENING)
    asks = {"do": "state", "state": "ask", "words": "Di' «Claudio, confermo»"}
    assert presence.sent[-1] == asks


def test_the_time_left_is_told_when_it_starts_and_when_it_ends(followed: Any) -> None:
    presence, assistant, system, _ = followed
    assistant.go(State.SPEAKING)
    assistant.session(60.0)
    assert presence.sent[-1] == {"do": "state", "state": "speak", "left_s": 60.0}
    assistant.go(State.LISTENING)
    assert presence.sent[-1] == {"do": "state", "state": "listen"}
    assistant.asking(True)
    assistant.session(60.0)  # the name alone, over a question
    assert presence.sent[-1] == {"do": "state", "state": "ask", "left_s": 60.0}
    system.apply(OFF)
    assistant.session(0.0)
    assert presence.sent[-1] == {"do": "state", "state": "off", "left_s": 0.0}


# ---------- the style chosen in the panel ----------


def test_saved_style_wins_at_startup(tmp_path: Path) -> None:
    file = tmp_path / "presence.json"
    ours = PresenceSettings(color="oro", size="small")
    assert load_style(file, ours) == ours  # never chosen
    save_style(file, "rubino", "esagoni", 30, 56)
    save_style(file, "plasma", "esagoni", 45, 40.5)
    chosen = PresenceSettings(color="plasma", shape="esagoni", wide=45, high=40.5, size="small")
    assert load_style(file, ours) == chosen
    assert [f.name for f in tmp_path.iterdir()] == ["presence.json"]


@pytest.mark.parametrize("wide", [WIDTHS[0] - 1, WIDTHS[1] + 1])
def test_the_width_has_the_same_limits_everywhere(wide: int) -> None:
    with pytest.raises(ValueError, match="wide"):
        PresenceSettings(wide=wide)
    PresenceSettings(wide=WIDTHS[0])
    PresenceSettings(wide=WIDTHS[1])
    page = (Path(extended.__file__).parents[1] / "chat/static/index.html").read_text("utf-8")
    assert f'id="wide" min="{WIDTHS[0]}" max="{WIDTHS[1]}"' in page


@pytest.mark.parametrize("high", [HEIGHTS[0] - 0.1, HEIGHTS[1] + 0.1])
def test_the_height_has_the_same_limits_everywhere(high: float) -> None:
    with pytest.raises(ValueError, match="high"):
        PresenceSettings(high=high)
    PresenceSettings(high=HEIGHTS[0])
    PresenceSettings(high=HEIGHTS[1])
    page = (Path(extended.__file__).parents[1] / "chat/static/index.html").read_text("utf-8")
    assert f"const HEIGHTS = [{HEIGHTS[0]}, {HEIGHTS[1]}];" in page


@pytest.mark.parametrize(("saved", "wide"), [("", 30), (', "wide": 39', 39)])
def test_a_style_saved_before_there_were_measures_is_still_good(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, saved: str, wide: int
) -> None:
    file = tmp_path / "presence.json"
    file.write_text(f'{{"color": "oro", "shape": "esagoni"{saved}}}', "utf-8")  # The user's, 22/12
    found = load_style(file, PresenceSettings(wide=30, high=70))
    assert found == PresenceSettings(color="oro", shape="esagoni", wide=wide, high=70)
    assert not caplog.records


@pytest.mark.parametrize(
    "text",
    [
        "",
        "{",
        "[]",
        "{}",
        '{"color": "oro"}',
        '{"color": "verde", "shape": "nucleo"}',
        '{"color": "oro", "shape": "nucleo", "wide": 90}',
        '{"color": "oro", "shape": "nucleo", "high": 90}',
        "\x00",
    ],
)
def test_a_broken_style_file_is_ignored(
    tmp_path: Path, text: str, caplog: pytest.LogCaptureFixture
) -> None:
    file = tmp_path / "presence.json"
    file.write_text(text, "utf-8")
    assert load_style(file, PresenceSettings(color="oro")) == PresenceSettings(color="oro")
    assert len(caplog.records) == 1


def test_a_style_that_cannot_be_saved_is_only_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    save_style(tmp_path / "missing" / "presence.json", "oro", "nucleo", 38, 56)
    assert len(caplog.records) == 1


async def test_the_wide_bar_starts_its_panel_and_keeps_the_style(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[Any] = []

    class Process:
        def __init__(self, command: list[str], hear: Any) -> None:
            started.append((command, hear))

        def send(self, **_message: Any) -> None: ...

        def stop(self) -> None: ...

    monkeypatch.setattr(extended, "PanelProcess", Process)
    presence = Presence(["nothing"], size="normal")
    look = PresenceSettings(color="oro", wide=30, high=70.5, panel_idle_s=0)
    bar = wide_bar(presence, None, look, tmp_path)  # type: ignore[arg-type]
    presence._tell({"size": "big"})
    await asyncio.sleep(0)
    command, hear = started[0]
    asked = {"color": "oro", "shape": "nucleo", "wide": 30, "high": 70.5}
    assert command == panel_command(tmp_path / "claudio.db", **asked)
    hear({"style": ["rubino", "esagoni", 50, 40.5]})
    await asyncio.sleep(0)
    kept = load_style(tmp_path / "presence.json", look)
    assert (kept.color, kept.shape, kept.wide, kept.high) == ("rubino", "esagoni", 50, 40.5)
    assert bar.waiting() is False


def test_every_state_of_claudio_has_its_own_on_the_screen(followed: Any) -> None:
    presence, assistant, _, _ = followed
    assert presence.state == "rest"  # ready: the boot is over
    seen = {}
    for state in State:  # a new one without its place here fails
        assistant.go(state)
        seen[state.value] = presence.state
    assert seen == {
        "idle": "rest",
        "listening": "listen",
        "transcribing": "think",
        "responding": "think",
        "speaking": "speak",
    }


def test_off_stays_off_whatever_he_hears(followed: Any) -> None:
    presence, assistant, system, _ = followed
    system.apply(OFF)
    assert presence.state == "off"
    assistant.go(State.LISTENING)  # he waits for "accenditi"
    assert presence.state == "off"
    system.apply(ON)
    assert presence.state == "listen"


def test_words_go_to_the_screen(followed: Any) -> None:
    presence, _, _, speaker = followed
    speaker.on_sentence("È sereno.", 0.1)
    assert presence.sent[-1] == {"do": "say", "text": "È sereno.", "in_s": 0.1}
    speaker.on_word("È sereno.", 1, "Fa freddo.")
    word = {"do": "word", "text": "È sereno.", "at": 1, "ahead": "Fa freddo."}
    assert presence.sent[-1] == word


def test_an_announcement_is_shown_as_spoken(followed: Any) -> None:
    """ "Sono pronto." is said without ever being in the SPEAKING state."""
    presence, assistant, _, speaker = followed
    assistant.go(State.RESPONDING)
    speaker.on_sentence("Sono pronto.", 0.1)
    assert presence.state == "speak"
    assistant.go(State.IDLE)
    assert presence.state == "rest"


def test_the_goodbye_of_off_leaves_it_off(followed: Any) -> None:
    presence, _, system, speaker = followed
    system.apply(OFF)
    speaker.on_sentence("Mi spengo.", 0.1)
    assert presence.state == "off"


def test_settings_reach_the_graphics(monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[Any] = []
    monkeypatch.setattr(Presence, "start", lambda self: started.append(self))
    chosen = PresenceSettings(
        size="small", color="oro", shape="esagoni", fps_rest=10, fps_active=20
    )
    one = start_presence(chosen)
    assert one is not None
    assert started == [one]
    assert one.size == "small"
    asked = options(one.command[3:])
    assert (asked.color, asked.shape) == ("oro", "esagoni")
    assert start_presence(PresenceSettings(enabled=False)) is None


def test_settings_offer_what_the_graphics_has() -> None:
    schema = PresenceSettings.model_json_schema()["properties"]
    assert set(schema["color"]["enum"]) == set(PALETTES)
    assert set(schema["shape"]["enum"]) == set(SHAPES)
    assert {*schema["size"]["enum"], "big"} == set(SIZES)  # wide only when asked, not at startup
