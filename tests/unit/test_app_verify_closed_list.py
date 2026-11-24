"""The assistant with the wake verifier and the closed list switched on."""

from __future__ import annotations

from claudio.stt.recovery import NO_FIT, SecondHearing
from tests.unit.test_app import FakeResponder, FakeStt, build, run_frames


class Understanding(FakeResponder):
    def understands(self, text: str, memory: bool = True) -> bool:
        return "chrome" in text and "chiudi" not in text  # no command closes Chrome

    def keeps_verb(self, heard: str, candidate: str) -> bool:
        return not ("chiudi" in heard and "apri" in candidate)


def setup(fake_vad, vad_settings, text: str, candidates: list[str] | None = None):
    assistant, _, speaker, _ = build(fake_vad, vad_settings, FakeStt(text), {1})
    responder = Understanding()
    assistant.responder = responder
    assistant.intake.verify_wake = True
    calls: list[str] = []
    if candidates is not None:

        def closed_list(audio):
            calls.append("run")
            return candidates

        assistant.closed_list = closed_list
    return assistant, speaker, responder, calls


def request(make_frames):
    return make_frames("silence", 80) + make_frames("speech", 800) + make_frames("silence", 800)


async def test_false_wake_ends_in_silence(fake_vad, vad_settings, make_frames) -> None:
    assistant, speaker, responder, _ = setup(fake_vad, vad_settings, "Hey, ciao, come stai?")
    await run_frames(assistant, request(make_frames))
    assert speaker.spoken == [] and speaker.beeps == ["wake"]  # no "non ho capito", no beep
    assert responder.seen == []
    assert assistant.history[-1]["outcome"] == "false_wake"


async def test_name_at_start_is_answered(fake_vad, vad_settings, make_frames) -> None:
    assistant, speaker, _, _ = setup(fake_vad, vad_settings, "Hey Claudio prenota un volo")
    await run_frames(assistant, request(make_frames))
    assert speaker.spoken == ["Questo non lo so ancora fare."]


async def test_command_without_the_name_is_answered(fake_vad, vad_settings, make_frames) -> None:
    assistant, speaker, _, _ = setup(fake_vad, vad_settings, "e apri chrome")
    await run_frames(assistant, request(make_frames))
    assert speaker.spoken == ["Apro Chrome."]


async def test_verifier_off_answers_everything(fake_vad, vad_settings, make_frames) -> None:
    assistant, speaker, _, _ = setup(fake_vad, vad_settings, "Hey, ciao, come stai?")
    assistant.intake.verify_wake = False
    await run_frames(assistant, request(make_frames))
    assert speaker.spoken == ["Questo non lo so ancora fare."]


async def test_closed_list_picks_the_known_command(fake_vad, vad_settings, make_frames) -> None:
    assistant, speaker, responder, calls = setup(
        fake_vad, vad_settings, "Claudio, a prick roam", ["Claudio, a prick roam", "apri chrome"]
    )
    await run_frames(assistant, request(make_frames))
    assert calls == ["run"]
    assert responder.seen == ["apri chrome"] and speaker.spoken == ["Apro Chrome."]
    row = assistant.history[-1]
    assert row["closed_list_from"] == "Claudio, a prick roam" and "closed_list_ms" in row


async def test_closed_list_keeps_the_true_transcript_when_the_verb_differs(
    fake_vad, vad_settings, make_frames
) -> None:
    heard = "Claudio, chiudi chrome"
    assistant, _, responder, calls = setup(fake_vad, vad_settings, heard, [heard, "apri chrome"])
    await run_frames(assistant, request(make_frames))
    assert calls == ["run"]
    assert responder.seen == [heard]  # the transcript as heard: no local command, Claude's
    assert "closed_list_from" not in assistant.history[-1]


async def test_a_failing_closed_list_keeps_the_transcribed_request(
    fake_vad, vad_settings, make_frames
) -> None:
    assistant, speaker, responder, _ = setup(fake_vad, vad_settings, "Claudio, a prick roam", [])

    def closed_list(audio):
        raise RuntimeError("CUDA esplosa")

    assistant.closed_list = closed_list
    await run_frames(assistant, request(make_frames))
    assert "error" not in speaker.beeps  # Whisper understood the phrase: it is not lost
    assert responder.seen == ["Claudio, a prick roam"]
    row = assistant.history[-1]
    assert row["outcome"] == "ok" and "closed_list_from" not in row
    assert not assistant._stt_lock.locked()


async def test_closed_list_not_used_when_understood(fake_vad, vad_settings, make_frames) -> None:
    assistant, _, _, calls = setup(fake_vad, vad_settings, "apri chrome", ["x"])
    await run_frames(assistant, request(make_frames))
    assert calls == []


async def test_closed_list_without_a_command_keeps_the_text(
    fake_vad, vad_settings, make_frames
) -> None:
    assistant, _, responder, calls = setup(
        fake_vad, vad_settings, "Claudio prenota un volo", ["Claudio prenoto un volo"]
    )
    await run_frames(assistant, request(make_frames))
    assert calls == ["run"] and responder.seen == ["Claudio prenota un volo"]
    assert "closed_list_from" not in assistant.history[-1]


async def test_closed_list_keeps_whisper_to_itself(fake_vad, vad_settings, make_frames) -> None:
    assistant, _, _, _ = setup(fake_vad, vad_settings, "Claudio, a prick roam")
    held: list[bool] = []

    def closed_list(audio):
        held.append(assistant._stt_lock.locked())
        return ["apri chrome"]

    assistant.closed_list = closed_list
    await run_frames(assistant, request(make_frames))
    assert held == [True]  # or a phrase said over the reply starts a second pass at once


async def test_request_after_a_pause_is_kept_when_the_wake_audio_has_the_name(
    fake_vad, vad_settings, make_frames
) -> None:
    """ "Hey Claudio" ... beep ... "come ti chiami?": the transcript has no name."""
    assistant, speaker, _, _ = setup(fake_vad, vad_settings, "Come ti chiami?")
    heard: list[int] = []

    def quick(audio):
        heard.append(len(audio))
        return SecondHearing("Hey Claudio.", lambda texts: [NO_FIT] * len(texts))

    assistant.second_chance = quick
    await run_frames(assistant, request(make_frames))
    assert heard and heard[0] > 0
    assert speaker.spoken == ["Questo non lo so ancora fare."]
    row = assistant.history[-1]
    assert row["outcome"] == "ok" and row["wake_check"] == "Hey Claudio."


async def test_wake_audio_without_the_name_is_still_a_false_wake(
    fake_vad, vad_settings, make_frames
) -> None:
    assistant, speaker, responder, _ = setup(fake_vad, vad_settings, "come stai?")
    assistant.second_chance = lambda audio: SecondHearing("Hey, ciao,", lambda texts: [NO_FIT])
    await run_frames(assistant, request(make_frames))
    assert speaker.spoken == [] and responder.seen == []
    assert assistant.history[-1]["outcome"] == "false_wake"


async def test_commands_skip_the_wake_audio_check(fake_vad, vad_settings, make_frames) -> None:
    assistant, speaker, _, _ = setup(fake_vad, vad_settings, "apri chrome")
    calls: list[int] = []
    assistant.second_chance = lambda audio: calls.append(1) or SecondHearing("", lambda texts: [])
    await run_frames(assistant, request(make_frames))
    assert calls == [] and speaker.spoken == ["Apro Chrome."]
