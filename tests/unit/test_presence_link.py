"""The thread between Claudio and the graphics, with real little processes at the other end:
only a real pipe fills up and stops whoever writes in it."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from claudio.presence.__main__ import options
from claudio.presence.link import Presence, graphics_command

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
        made.append(Presence(command, **more))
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
    sizes: list[str] = []
    one = link(GOOD, on_size=sizes.append)
    one.send(do="state", state="speak")
    one.send(do="size", step=-1)
    until(lambda: one.size == "small")
    assert sizes == ["small"]
    before = len(heard())
    one.send(do="die")
    until(lambda: len(heard()) >= before + 3)
    assert heard()[before + 1 :] == [
        {"do": "size", "size": "small", "again": True},
        {"do": "state", "state": "speak"},
    ]


def test_three_restarts_in_ten_minutes_and_no_more(
    link: Any, caplog: pytest.LogCaptureFixture
) -> None:
    started: list[Any] = []

    def counted(command: Any) -> Any:
        started.append(command)
        return subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )

    one = link(DYING, popen=counted)
    until(lambda: one.given_up)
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
    command = graphics_command(color="oro", size="small", fps_rest=10, fps_active=20)
    assert command[:3] == [sys.executable, "-m", "claudio.presence"]
    chosen = options(command[3:])
    assert vars(chosen) == {"color": "oro", "size": "small", "fps_rest": 10, "fps_active": 20}


def test_odd_words_do_not_deafen_the_listener(link: Any, caplog: pytest.LogCaptureFixture) -> None:
    """A line that nobody reads would sooner or later stop the graphics."""
    caplog.set_level(logging.INFO)
    odd = 'import time\nfor x in ("3", "[]", "\\xe8", "last"): print(x, flush=True)\ntime.sleep(60)'
    link(odd)
    until(lambda: any("last" in r.getMessage() for r in caplog.records))
