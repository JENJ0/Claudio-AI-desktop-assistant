""" "Claudio, segna errore": the last phrase heard is copied where nothing deletes it."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from claudio.assistant.kinds import State
from claudio.audio.vad import Endpointer
from claudio.brain.guess import catalog
from claudio.router.actions import ActionRunner
from claudio.router.command_tool import CommandTool
from claudio.router.matcher import CommandMatcher, load_commands
from claudio.router.responder import LocalResponder
from claudio.stt.recovery import command_prompt, recoverable
from claudio.system import OFF, ON
from tests.conftest import COMMANDS_FILE, FakeVad
from tests.unit.test_actions import Recorder
from tests.unit.test_app import FakeWake
from tests.unit.test_name_anywhere import heard_at_rest, pause
from tests.unit.test_off_mode import disk, on_disk  # noqa: F401  (disk is a fixture)
from tests.unit.test_session import Room, outcomes

MARK = "Claudio, segna errore."
ASKED = "Claudio, che ore sono?"
PROMPT = "Apri Chrome e la cartella Zafferano."


@pytest.fixture
def marking(
    disk,  # noqa: F811
    fake_vad,
    vad_settings,
    make_frames,
    matcher,
) -> Callable[..., SimpleNamespace]:
    """The real assistant at rest, writing into `disk`. `phrases`: what is said there."""

    def build(*phrases: str) -> SimpleNamespace:
        folder = disk / "samples" / "errori"
        assistant = on_disk(
            disk,
            fake_vad,
            vad_settings,
            matcher,
            list(phrases),
            prompt=PROMPT,
            wake=FakeWake(set()),
            room=Endpointer(FakeVad(), vad_settings),
            errors_dir=folder,
        )
        whisper: SimpleNamespace = SimpleNamespace(heard=[])

        def hear_at_rest(audio: np.ndarray) -> str:
            whisper.heard.append(audio)
            return assistant.transcriber.transcribe(audio)

        assistant.hear_at_rest = hear_at_rest
        room = Room(assistant, make_frames)

        async def say_all() -> None:
            it = SimpleNamespace(room=room, assistant=assistant, whisper=whisper)
            script: list = [pause(room)]
            for n in range(1, len(phrases) + 1):
                script += [room.say, heard_at_rest(it, n), at_rest(room), pause(room)]
            await room.run(*script)

        def replies() -> list[str]:
            return [row.get("reply", "") for row in assistant.history]

        return SimpleNamespace(
            assistant=assistant, room=room, whisper=whisper, say_all=say_all, folder=folder,
            replies=replies, audio=disk / "audio",
        )  # fmt: skip

    return build


def at_rest(room: Room):
    return lambda: room.quiet(lambda: room.assistant.state is State.IDLE)


def marked(folder: Path) -> dict[str, dict]:
    """The notes copied, by name."""
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")}


async def test_the_last_request_is_copied(marking) -> None:
    it = marking(ASKED, MARK)

    await it.say_all()

    asked = it.assistant.history[0]
    name = Path(asked["audio_file"]).stem
    copied = marked(it.folder)
    assert it.replies()[1] == "Segnato." and list(copied) == [name]
    note = copied[name]
    assert (note["text"], note["reply"]) == (asked["text"], asked["reply"])
    assert note["outcome"] == "ok" and "whisper_prompt" in note
    assert (it.folder / f"{name}.wav").read_bytes() == (it.audio / f"{name}.wav").read_bytes()


async def test_an_unnamed_phrase_after_it_is_copied_too(marking) -> None:
    """The most recent phrase may be the TV and not the mistake: both are kept."""
    it = marking(ASKED, "Alza il volume.", MARK)

    await it.say_all()

    copied = marked(it.folder)
    assert [note["text"] for note in copied.values()] == [
        it.assistant.history[0]["text"],
        "Alza il volume.",
    ]
    (unnamed,) = [name for name in copied if name.endswith("_unnamed")]
    audio, rate = sf.read(it.folder / f"{unnamed}.wav", dtype="float32")
    assert rate == 16000
    np.testing.assert_allclose(audio, it.whisper.heard[1], atol=1e-3)


async def test_an_unnamed_phrase_before_it_is_left_alone(marking) -> None:
    it = marking("Alza il volume.", ASKED, MARK)

    await it.say_all()

    assert [n["outcome"] for n in marked(it.folder).values()] == ["ok"]


async def test_a_phrase_without_the_name_is_enough(marking) -> None:
    """Nothing was answered yet: a missed name is the mistake itself."""
    it = marking("Alza il volume.", MARK)

    await it.say_all()

    assert [n["text"] for n in marked(it.folder).values()] == ["Alza il volume."]
    assert it.replies() == ["Segnato."]


async def test_marking_twice_copies_the_same_request(marking) -> None:
    it = marking(ASKED, MARK, MARK)

    await it.say_all()

    assert it.replies()[1:] == ["Segnato.", "Segnato."]
    assert len(marked(it.folder)) == 1 and len(list(it.folder.glob("*.wav"))) == 1


async def test_a_missing_wav_still_copies_the_text(marking) -> None:
    it = marking(ASKED, MARK)
    it.assistant.audio_sink = None

    await it.say_all()

    ((name, note),) = marked(it.folder).items()
    assert note["text"] and list(it.folder.glob("*.wav")) == []
    assert name[:8].isdigit()  # still named by its time


async def test_a_wav_deleted_meanwhile_still_copies_the_text(marking) -> None:
    it = marking(ASKED)
    await it.say_all()
    for path in it.audio.glob("*.*"):
        path.unlink()
    it.assistant.history.append({"ts": 9e9, "outcome": "timeout"})  # nothing was said in it

    assert it.assistant._mark_error() is True

    assert [n["outcome"] for n in marked(it.folder).values()] == ["ok"]
    assert list(it.folder.glob("*.wav")) == []


async def test_nothing_to_mark_is_said(marking) -> None:
    it = marking(MARK)

    await it.say_all()

    assert it.replies() == ["Non ho niente da segnare."] and not it.folder.exists()


async def test_nothing_said_while_off_is_marked(marking) -> None:
    it = marking("Alza il volume.")
    await it.say_all()

    it.assistant.system.apply(OFF)
    it.assistant.system.apply(ON)

    assert it.assistant._mark_error() is False and not it.folder.exists()


async def test_a_full_disk_is_no_done(marking) -> None:
    it = marking(ASKED, MARK)
    it.folder.parent.mkdir()
    it.folder.write_text("a file where the folder goes")

    await it.say_all()

    assert outcomes(it.assistant) == ["ok", "ok"]
    assert it.replies()[1] not in ("Segnato.", "Non ho niente da segnare.", "")
    assert it.assistant.history[1]["error"] is True


@pytest.mark.parametrize(
    "said", ["Segna errore", "Claudio, segna l'errore.", "segna un errore", "Segna questo errore!"]
)
def test_the_ways_to_say_it(matcher: CommandMatcher, said: str) -> None:
    match = matcher.match(said)
    assert match is not None and match.command.id == "mark_error"


@pytest.mark.parametrize("said", ["segna errore di battitura nella lista", "segna le ore"])
def test_another_phrase_is_not_the_command(matcher: CommandMatcher, said: str) -> None:
    assert matcher.match(said) is None


def test_claude_and_the_second_opinion_do_not_know_the_command() -> None:
    commands = load_commands(COMMANDS_FILE)
    (mark,) = [cmd for cmd in commands if cmd.id == "mark_error"]

    offered = CommandTool(commands, ActionRunner(Recorder().ctx())).definition
    assert "errore" not in str(offered)
    assert not recoverable(mark) and "errore" not in command_prompt(commands).lower()
    assert "errore" not in catalog(commands)


async def test_a_responder_alone_has_nothing_to_mark(matcher: CommandMatcher) -> None:
    """`claudio --text` has no assistant behind it."""
    r = LocalResponder(matcher, ActionRunner(Recorder().ctx()))

    assert "".join([c async for c in r.respond("segna errore")]) == "Non ho niente da segnare."
