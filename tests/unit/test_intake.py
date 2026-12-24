"""The request filter (intake.py), the short-yes rule, the noise filter in the Assistant and
the log retention."""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

from claudio.config import NoiseSettings
from claudio.intake import (
    BARGE_IN,
    CONVERSATION,
    NEVER_GUESSED,
    Decision,
    Heard,
    Kind,
    RequestFilter,
    Segment,
    content_words,
    echo_of,
    incomplete,
)
from claudio.safety.confirmation import Answer, parse_answer
from claudio.session_log import purge_old_logs
from tests.unit.test_app import FakeResponder, FakeStt, build, build_continuing, run_frames

SURE = Segment(0.01, -0.2)
UNSURE = Segment(0.7, -0.3)  # Whisper thinks there was no speech
GARBLED = Segment(0.1, -1.1)  # Whisper is guessing the words
NOISE = NoiseSettings()  # the shipped values


class Commands(FakeResponder):
    """Understands only "apri chrome"."""

    def understands(self, text: str, memory: bool = True) -> bool:
        return "chrome" in text.lower()


def decide(text: str, responder=None, f: RequestFilter | None = None, **heard):
    f = f or RequestFilter(noise=NOISE)
    return f.decide(text, Heard(**{"wake_word": "hey_claudio", **heard}), responder or Commands())


# -- decide() --


def test_lone_wake_word_listens_again_once() -> None:
    assert decide("Hey Claudio").kind is Kind.RELISTEN
    assert decide("Hey Claudio", relistened=True).kind is Kind.EMPTY
    assert decide("").kind is Kind.EMPTY


def test_false_wake_unless_the_name_was_heard() -> None:
    f = RequestFilter(verify_wake=True)
    assert decide("Hey, ciao, come stai?", f=f).kind is Kind.FALSE_WAKE
    assert decide("Hey, ciao, come stai?", f=f, name_heard=True).kind is Kind.ANSWER
    assert decide("e apri chrome", f=f).kind is Kind.ANSWER  # a command needs no name
    assert decide("ciao come stai", f=f, wake_word=CONVERSATION).kind is not Kind.FALSE_WAKE


@pytest.mark.parametrize(
    "text",
    ["Apri Chrome e cerca...", "Dimmi...", "Claudio, apri la", "Scrivi una mail a", "open the…"],
)
def test_phrases_left_halfway(text: str) -> None:
    assert incomplete(text)


@pytest.mark.parametrize(
    "text",
    [
        "Apri Chrome e cerca Dainese Moto.",
        "Claudio apri la cartella tesi.",
        "Che ore sono?",
        "La",
        "Hai cercato e?",
        "Grazie.",
    ],
)
def test_finished_phrases(text: str) -> None:
    assert not incomplete(text)


def test_a_phrase_left_halfway_waits_once() -> None:
    f = RequestFilter(continue_incomplete=True)
    assert decide("Apri Firefox e cerca...", f=f).kind is Kind.CONTINUE
    assert decide("Apri Firefox e cerca...", f=f, continued=True).kind is Kind.ANSWER
    assert decide("Apri Firefox e cerca...").kind is Kind.ANSWER  # off by default
    assert decide("apri chrome e", f=f).kind is Kind.ANSWER  # a command runs at once
    assert not decide("Dimmi...", f=f).dropped


def test_a_phrase_cut_at_the_longest_one_always_waits_once() -> None:
    f = RequestFilter(continue_incomplete=True, claude_min_words=3, noise=NOISE)
    said = "Allora ti spiego la situazione di oggi."
    for text in (said, "Dimmi le nozioni nuove?", "apri chrome"):
        for wake_word in ("hey_claudio", CONVERSATION):
            heard = {"f": f, "wake_word": wake_word, "cut": True}
            assert decide(text, **heard).kind is Kind.CONTINUE
            assert decide(text, continued=True, **heard).kind is not Kind.CONTINUE
    assert decide(said, f=f, wake_word=CONVERSATION).dropped  # a pause ended it: as before
    assert decide(said, cut=True).kind is Kind.ANSWER  # off by default


def test_a_cut_phrase_of_others_or_of_noise_does_not_wait() -> None:
    f = RequestFilter(continue_incomplete=True, claude_min_words=3, noise=NOISE)
    heard = {"f": f, "wake_word": CONVERSATION, "cut": True}
    video = "e adesso noi due cosa facciamo qui?"
    assert decide(video, others_talking=True, **heard).dropped
    assert decide(video, speech_dbfs=-60.0, **heard).dropped


@pytest.mark.parametrize("name_needed", [False, True])
@pytest.mark.parametrize("text", ["sì", "Claudio, confermo", "apri chrome", "no", "boh"])
def test_a_cut_phrase_never_waits_while_an_action_does(text: str, name_needed: bool) -> None:
    """The phrase heard whole is judged with fewer figures (no voice_ms): no answer goes there."""
    waiting = Commands()
    waiting.awaiting, waiting.name_needed = True, name_needed
    waiting.confirms = lambda text: "sì" in text
    f = RequestFilter(continue_incomplete=True, claude_min_words=3, noise=NOISE)
    heard = {"f": f, "wake_word": CONVERSATION}
    assert decide(text, waiting, cut=True, **heard) == decide(text, waiting, **heard)


@pytest.mark.parametrize("wake_word", ["hey_claudio", CONVERSATION])
def test_chiudi_left_halfway_waits_for_what(wake_word: str) -> None:
    """Alone it is a command (the conversation closes), and the start of "chiudi Chrome"."""

    class Closes(Commands):
        def understands(self, text: str, memory: bool = True) -> bool:
            return "chiudi" in text.lower() or "volume" in text

    f = RequestFilter(continue_incomplete=True)
    for text in ("Chiudi...", "Claudio, chiudi…"):
        assert decide(text, Closes(), f=f, wake_word=wake_word).kind is Kind.CONTINUE
        waited = decide(text, Closes(), f=f, wake_word=wake_word, continued=True)
        assert waited.kind is Kind.ANSWER
    assert decide("Chiudi.", Closes(), f=f, wake_word=wake_word).kind is Kind.ANSWER
    assert decide("Alza il volume...", Closes(), f=f, wake_word=wake_word).kind is Kind.ANSWER


def test_conversation_window_without_claude_keeps_only_commands() -> None:
    f = RequestFilter(claude_min_words=None)
    assert decide("e poi gli ho detto di no", f=f, wake_word=CONVERSATION).kind is Kind.NOT_REQUEST
    assert decide("apri chrome", f=f, wake_word=CONVERSATION).kind is Kind.ANSWER


def test_conversation_window_with_claude() -> None:
    f = RequestFilter(claude_min_words=3, only_addressed=False)
    assert decide("e poi gli ho detto di no", f=f, wake_word=CONVERSATION).kind is Kind.ANSWER
    assert decide("ma dai", f=f, wake_word=CONVERSATION).kind is Kind.NOT_REQUEST
    f.only_addressed = True
    assert decide("e poi gli ho detto di no", f=f, wake_word=CONVERSATION).kind is Kind.NOT_REQUEST
    assert decide("dimmi di più sul meteo", f=f, wake_word=CONVERSATION).kind is Kind.ANSWER


def test_while_others_talk_only_the_name_or_a_command_is_for_him() -> None:
    f = RequestFilter(claude_min_words=3, only_addressed=False, noise=NOISE)
    others = {"f": f, "wake_word": CONVERSATION, "others_talking": True}
    video = decide("Io come le scoppio la Sparky", **others)
    assert video == Decision(Kind.NOT_REQUEST, "Io come le scoppio la Sparky", "others_talking")
    assert decide("Claudio, che tempo fa domani?", **others).kind is Kind.ANSWER
    assert decide("apri chrome", **others).kind is Kind.ANSWER
    assert decide("che tempo fa domani", relistened=True, **others).kind is Kind.ANSWER
    over_a_reply = {**others, "wake_word": BARGE_IN}  # it had the name, or was a command
    assert decide("che tempo fa domani", **over_a_reply).kind is Kind.ANSWER
    assert "others_talking" in NEVER_GUESSED  # neither Whisper again nor Haiku for a video


def test_a_lone_request_verb_is_a_request_but_a_lone_question_word_is_not() -> None:
    f = RequestFilter(claude_min_words=3, only_addressed=False)
    assert decide("Scrivi.", f=f, wake_word=CONVERSATION).kind is Kind.ANSWER
    assert decide("Cosa?", f=f, wake_word=CONVERSATION).kind is Kind.NOT_REQUEST


@pytest.mark.parametrize("text", ["Premi invio.", "Digita ciao."])
def test_a_short_request_for_the_pc_needs_no_name_in_the_session(text: str) -> None:
    """22/12 21:54: «Premi invio.» was dropped twice, in silence, with the session open."""
    f = RequestFilter(claude_min_words=3, only_addressed=False)
    assert decide(text, f=f, wake_word=CONVERSATION).kind is Kind.ANSWER


def test_a_lone_question_word_after_a_question_from_claude_is_the_answer() -> None:
    f = RequestFilter(claude_min_words=3, only_addressed=False)
    responder = Commands()
    responder.asked_question = True
    assert decide("Cosa?", responder, f=f, wake_word=CONVERSATION).kind is Kind.ANSWER


def test_a_short_phrase_with_the_name_is_a_request() -> None:
    """26/10 19:52: "Claudio QDT." (chiuditi) in the window was dropped as the TV."""
    f = RequestFilter(claude_min_words=3, only_addressed=True)
    assert decide("Claudio QDT.", f=f, wake_word=CONVERSATION).kind is Kind.ANSWER
    assert decide("ma dai", f=f, wake_word=CONVERSATION).kind is Kind.NOT_REQUEST


# CLAUDIO's reply and what Whisper made of it in the microphone (adapted from the logs
# of 26/10).
CAPITANO = "Ciao, capitano. Sempre un piacere, anche se ci siamo sentiti poco fa."
UNIVERSO = "Ciao, amico. Eccomi, il video sulla storia dell'universo è in linea. Che vuoi fare?"
MISTER = "Ah, il grande mister: non dice niente. Strategia prudente, amico, quasi ferma."
GIOCO = "Se vuoi altro, dimmelo chiaro: non ho capito se intendi di nuovo il gioco."
BLOCCO = "Fatto, il blocco note è pulito. Un foglio bianco, come quello di prima."


@pytest.mark.parametrize(
    ("heard", "reply"),
    [
        ("ciao capitore", CAPITANO),
        ("dell'università e lì.", UNIVERSO),
        ("Ah, che grande vista.", MISTER),
        ("e come il video", UNIVERSO),
        ("Non capito se intendo.", GIOCO),
        ("di nuovo il gioco", GIOCO),
        ("sono le 14 e 5", "Sono le 14 e 5, capo."),
    ],
)
def test_the_reply_misheard_is_its_echo(heard: str, reply: str) -> None:
    assert echo_of(heard, reply)


@pytest.mark.parametrize(
    ("heard", "reply"),
    [
        ("Claudio, che di blocco.", BLOCCO),  # the name: the user talking
        ("Claudio, chiudi il blocco note", BLOCCO),
        ("aspetta, che ore sono?", MISTER),
        ("No, raccontala lo stesso", MISTER),
        ("Basta, grazie.", CAPITANO),
        ("apri la cartella progetti", UNIVERSO),
    ],
)
def test_words_said_over_the_reply_are_not_its_echo(heard: str, reply: str) -> None:
    assert not echo_of(heard, reply)


def test_the_name_is_echo_only_when_the_reply_says_it() -> None:
    assert echo_of("sono Claudio, il tuo assistente", "Sono Claudio, il tuo assistente.")
    assert not echo_of("", "Sono Claudio.") and not echo_of("ciao", "")


@pytest.mark.parametrize("segments", [[UNSURE], [GARBLED], [UNSURE, GARBLED]])
def test_short_phrase_whisper_doubts_is_noise(segments) -> None:
    decision = decide("Tremi un podcast", segments=segments)
    assert decision.kind is Kind.NOISE and decision.reason == "unsure"
    assert decision.dropped


def test_speech_is_not_noise() -> None:
    assert decide("Tremi un podcast", segments=[SURE]).kind is Kind.ANSWER
    assert decide("Tremi un podcast", segments=[UNSURE, SURE]).kind is Kind.ANSWER  # not all
    assert decide("Tremi un podcast").kind is Kind.ANSWER  # no figures: nothing to judge
    long = "che tempo farà domani a Milano secondo te"
    assert decide(long, segments=[UNSURE]).kind is Kind.ANSWER  # only short phrases


DIGITS = Segment(0.006, -0.833)  # 22/12 21:57:19, «Quanto fa 17x23?»


@pytest.mark.parametrize("called", [{"second_chance": True}, {"name_heard": True}])
def test_a_request_after_the_name_that_is_surely_speech_is_not_noise(called) -> None:
    """Whisper doubts how to write the digits, not that somebody spoke: it was thrown away
    in silence after a «Claudio» heard at 0.95."""
    text = "Quanto fa 17x23?"
    assert decide(text, segments=[DIGITS], **called).kind is Kind.ANSWER
    # The seven real noises after a name (01-22/12) had 0.129 or more.
    noise = decide("Andiamo.", segments=[Segment(0.129, -0.824)], **called)
    assert noise.kind is Kind.NOISE and noise.reason == "unsure"


def test_without_the_name_the_same_doubt_is_still_noise() -> None:
    f = RequestFilter(noise=NOISE, claude_min_words=3, only_addressed=False)
    decision = decide("Quanto fa 17x23?", f=f, segments=[DIGITS], wake_word=CONVERSATION)
    assert decision == Decision(Kind.NOISE, "Quanto fa 17x23?", "unsure")


def test_quiet_phrase_is_noise() -> None:
    decision = decide("che tempo farà domani a Milano", speech_dbfs=-50.0)
    assert decision.kind is Kind.NOISE and decision.reason == "quiet"
    assert decide("che tempo farà domani a Milano", speech_dbfs=-20.0).kind is Kind.ANSWER


def test_local_commands_are_never_noise() -> None:
    """They are free: a doubtful "apri chrome" still opens Chrome."""
    assert decide("apri chrome", segments=[UNSURE], speech_dbfs=-60.0).kind is Kind.ANSWER


def test_noise_filter_off() -> None:
    off = RequestFilter(noise=NoiseSettings(enabled=False))
    assert decide("Tremi un podcast", f=off, segments=[UNSURE]).kind is Kind.ANSWER
    assert decide("Tremi", f=RequestFilter(), speech_dbfs=-80.0).kind is Kind.ANSWER


def test_quiet_answer_is_passed_on_as_nothing() -> None:
    """The TV's "sì" after "Confermi?": the responder hears nothing and does not run it."""
    responder = Commands()
    responder.awaiting = True
    decision = decide("sì", responder, speech_dbfs=-40.0, wake_word="follow_up")
    assert (
        decision.kind is Kind.ANSWER and decision.text == "" and decision.reason == "quiet_answer"
    )
    near = decide("sì", responder, speech_dbfs=-15.0, wake_word="follow_up")
    assert near.text == "sì" and near.reason == ""
    assert decide("sì", responder, wake_word="follow_up").text == "sì"  # not measured


@pytest.mark.parametrize("text", ["No, Claudio.", "Sì, Claudio.", "Ok Claudio."])
def test_an_answer_with_the_name_is_an_answer_while_a_question_is_open(text: str) -> None:
    responder = Commands()
    responder.awaiting = True
    assert decide(text, responder).kind is Kind.ANSWER
    assert decide(text, responder, relistened=True).kind is Kind.ANSWER


def test_an_unnamed_answer_after_a_noise_wake_is_a_false_wake() -> None:
    f = RequestFilter(verify_wake=True)
    responder = Commands()
    responder.awaiting = True
    assert decide("sì", responder, f=f).kind is Kind.FALSE_WAKE
    assert decide("Claudio, sì", responder, f=f).kind is Kind.ANSWER
    assert decide("Sì, Claudio.", responder, f=f).kind is Kind.ANSWER
    assert decide("sì", responder, f=f, name_heard=True).kind is Kind.ANSWER
    assert decide("sì", responder, f=f, second_chance=True).kind is Kind.ANSWER
    for window in ("follow_up", CONVERSATION):  # the window right after the question
        assert decide("sì", responder, f=f, wake_word=window).kind is Kind.ANSWER


def test_the_name_alone_still_listens_again_while_a_question_is_open() -> None:
    responder = Commands()
    responder.awaiting = True
    assert decide("Claudio.", responder).kind is Kind.RELISTEN


def test_no_with_the_name_is_unchanged_without_an_open_question() -> None:
    assert decide("No, Claudio.").kind is Kind.RELISTEN
    assert decide("Ok Claudio.").kind is Kind.RELISTEN


@pytest.mark.parametrize("text", ["Ehi!", "Ehi."])
def test_a_lone_greeting_on_a_wake_is_a_false_wake(text: str) -> None:
    f = RequestFilter(verify_wake=True)  # as shipped: only a checked wake is a false one
    decision = decide(text, f=f)  # 18/11 21:54:05: hey_claudio 0.69 on "Ehi!"
    assert decision.kind is Kind.FALSE_WAKE and decision.reason == "name_not_heard"


def test_a_lone_greeting_in_the_conversation_window_is_empty() -> None:
    f = RequestFilter(verify_wake=True)
    assert decide("Ehi!", f=f, wake_word=CONVERSATION).kind is Kind.EMPTY


@pytest.mark.parametrize("heard_by", ["second_chance", "name_heard"])
def test_a_lone_greeting_after_whisper_heard_the_name_is_empty(heard_by: str) -> None:
    f = RequestFilter(verify_wake=True)
    assert decide("Ehi.", f=f, **{heard_by: True}).kind is Kind.EMPTY


def test_a_greeting_with_the_name_still_listens_again() -> None:
    assert decide("Ehi Claudio.").kind is Kind.RELISTEN


def test_a_lone_greeting_while_a_question_is_open_is_unchanged() -> None:
    responder = Commands()
    responder.awaiting = True
    assert decide("Ehi.", responder).kind is Kind.RELISTEN


@pytest.mark.parametrize("wake_word", [CONVERSATION, BARGE_IN])
def test_the_name_alone_while_already_listening_listens_again_every_time(wake_word: str) -> None:
    assert decide("Claudio.", wake_word=wake_word).kind is Kind.RELISTEN
    # 19/11 15:56:54
    assert decide("Claudio?", wake_word=wake_word, relistened=True).kind is Kind.RELISTEN


def test_an_answer_is_never_noise() -> None:
    responder = Commands()
    responder.awaiting = True
    assert decide("no", responder, segments=[UNSURE], wake_word="follow_up").kind is Kind.ANSWER


# -- Task 3: the answer's confidence and the voice lost while deaf --

WEAK = Segment(0.01, -0.9)  # under the floor of -0.75
FAIR = Segment(0.01, -0.5)


FLOOR = RequestFilter(noise=NoiseSettings(answer_min_logprob=-0.75))  # the floor, switched on


def answer_to_question(text: str, f: RequestFilter | None = None, **heard):
    responder = Commands()
    responder.awaiting = True
    return decide(text, responder, f, wake_word="follow_up", **heard)


def test_the_floor_and_the_deaf_voice_have_their_settings() -> None:
    assert NoiseSettings().answer_min_logprob is None  # off: it stopped no false yes (08/11)
    assert NoiseSettings().name_min_logprob == -0.9
    assert NoiseSettings().answer_deaf_voice_ms == 100
    assert NoiseSettings().answer_below_request_db == 15.0


def test_an_answer_far_below_the_request_is_passed_on_as_nothing() -> None:
    far = answer_to_question("sì", below_request_db=15.1)
    assert far.text == "" and far.reason == "quiet_answer"
    assert answer_to_question("sì", below_request_db=15.0).text == "sì"


def test_the_request_level_wins_over_the_fixed_floor() -> None:
    # 14/11 15:13: Windows volume low, a true yes at -44 dBFS, 6.5 dB under the request.
    assert answer_to_question("sì", speech_dbfs=-44.0, below_request_db=6.5).text == "sì"
    far = answer_to_question("sì", speech_dbfs=-20.0, below_request_db=21.8)
    assert far.reason == "quiet_answer"


def test_without_the_request_level_the_fixed_floor_holds() -> None:
    assert answer_to_question("sì", speech_dbfs=-40.0).reason == "quiet_answer"
    assert answer_to_question("sì", speech_dbfs=-30.0).text == "sì"


@pytest.mark.parametrize("text", ["sì", "Va bene.", "Confermo.", "Sì, Claudio."])
def test_a_yes_whisper_is_unsure_of_is_passed_on_as_nothing(text: str) -> None:
    decision = answer_to_question(text, FLOOR, segments=[SURE, WEAK])  # the weakest counts
    assert decision.kind is Kind.ANSWER and decision.text == ""
    assert decision.reason == "unsure_yes"


def test_a_yes_above_the_floor_or_without_figures_is_a_yes() -> None:
    assert answer_to_question("sì", FLOOR, segments=[FAIR]).text == "sì"
    assert answer_to_question("sì", FLOOR).text == "sì"  # no segments, no floor


def test_with_no_floor_a_weak_yes_runs() -> None:
    assert answer_to_question("Sì.", segments=[Segment(0.01, -1.5)]).text == "Sì."


def test_a_no_below_the_floor_is_still_a_no() -> None:
    decision = answer_to_question("no", FLOOR, segments=[Segment(0.01, -1.0)])
    assert decision.text == "no" and decision.reason == ""


def test_an_unclear_phrase_below_the_floor_is_passed_on_as_it_is() -> None:
    assert answer_to_question("che ore sono", FLOOR, segments=[WEAK]).text == "che ore sono"


def test_a_weak_yes_is_a_weak_yes_at_level_3_too() -> None:
    decision = answer_to_question("confermo", FLOOR, segments=[WEAK])
    assert decision.text == "" and decision.reason == "unsure_yes"


@pytest.mark.parametrize("text", ["No.", "aspetta", "no, aspetta", "no, chiudi Chrome"])
def test_a_no_after_voice_lost_while_deaf_is_a_no_and_nothing_more(text: str) -> None:
    """21/12 13:43:35: a clear "No." was asked again. It runs nothing, whatever was lost; what
    follows it in a phrase without its head is not taken as a new request."""
    decision = answer_to_question(text, deaf_voice_ms=100)
    assert decision.kind is Kind.ANSWER and decision.text == "no" and decision.reason == ""


@pytest.mark.parametrize("text", ["va bene", "sì", "confermo", "che ore sono"])
def test_voice_lost_while_deaf_is_no_answer_at_all(text: str) -> None:
    decision = answer_to_question(text, deaf_voice_ms=100)
    assert decision.kind is Kind.ANSWER and decision.text == ""
    assert decision.reason == "deaf_answer"


def test_a_little_voice_while_deaf_is_the_echo_not_a_lost_head() -> None:
    assert answer_to_question("va bene", deaf_voice_ms=99).text == "va bene"
    assert answer_to_question("va bene", deaf_voice_ms=0).text == "va bene"


def test_a_quiet_answer_keeps_its_own_reason() -> None:
    decision = answer_to_question("sì", speech_dbfs=-40.0, segments=[WEAK], deaf_voice_ms=500)
    assert decision.reason == "quiet_answer"


# -- a sentence of Whisper's own prompt, heard on too short a voice --

# The shipped initial_prompt and the names on the PC, as Whisper gets them.
PROMPT = (
    "Ehi Claudio, che ore sono? Claudio, raccontami una storia breve. "
    "Apri Chrome e la cartella Download, poi alza il volume. Cartelle: Tesi, PSS."
)
WHAT_TIME = "Ehi Claudio, che ore sono?"


@pytest.mark.parametrize("voice_ms", [63, 352])  # 26/10 00:43:34 and 15/11 02:40:51
def test_a_prompt_sentence_on_a_short_voice_is_noise(voice_ms: int) -> None:
    decision = decide(WHAT_TIME, voice_ms=voice_ms, prompt=PROMPT)
    assert decision == Decision(Kind.NOISE, WHAT_TIME, "prompt_copy")
    assert decision.dropped


@pytest.mark.parametrize("voice_ms", [1024, 1248, 3000])  # 26/11, 30/11; the slowest: 608 a word
def test_the_same_sentence_said_whole_is_a_request(voice_ms: int) -> None:
    assert decide(WHAT_TIME, voice_ms=voice_ms, prompt=PROMPT) == Decision(Kind.ANSWER, WHAT_TIME)


def test_a_prompt_sentence_for_a_voice_far_too_long_is_noise() -> None:
    """22/12 22:06:39: 12.8 s of a video were written as those five words, and he told the time."""
    decision = decide(WHAT_TIME, voice_ms=12832, prompt=PROMPT, wake_word=CONVERSATION)
    assert decision == Decision(Kind.NOISE, WHAT_TIME, "prompt_copy")
    # After a wake word the name was heard by itself: he asked, with the video under his voice.
    assert decide(WHAT_TIME, voice_ms=12832, prompt=PROMPT).kind is Kind.ANSWER


INVENTED = "Ehi Claudio, che cosa stai facendo?"  # no sentence of the prompt


@pytest.mark.parametrize(
    ("wake_word", "voice_ms", "segment"),
    [
        (CONVERSATION, 11520, Segment(0.354, -0.895)),  # 23/12 00:31:21, over a video
        ("hey_claudio", 4864, Segment(0.144, -0.897)),  # 02/12 01:21:21
    ],
)
def test_a_phrase_whisper_doubts_with_far_too_much_voice_is_noise(
    wake_word: str, voice_ms: int, segment: Segment
) -> None:
    """The audio said something else, for much longer than those words take: he answered it."""
    f = RequestFilter(noise=NOISE, claude_min_words=3, only_addressed=False)
    said = {"f": f, "wake_word": wake_word, "segments": [segment], "prompt": PROMPT}
    decision = decide(INVENTED, voice_ms=voice_ms, **said)
    assert decision == Decision(Kind.NOISE, INVENTED, "too_much_voice")
    assert decision.reason in NEVER_GUESSED  # its words would read as a sure request


def test_a_slow_phrase_is_a_request_when_whisper_is_sure_or_the_voice_fits() -> None:
    f = RequestFilter(noise=NOISE, claude_min_words=3, only_addressed=False)
    session = {"f": f, "wake_word": CONVERSATION}
    # 22/12 22:01:36, the user's own words, 1,014 ms each
    slow = "Sto vedendo se sta sentendo, se ascolta e riesce a capire la voce."
    sure = decide(slow, voice_ms=13184, segments=[Segment(0.066, -0.177)], **session)
    assert sure.kind is Kind.ANSWER
    # his slowest long request took 561 ms a word: at that pace the doubt alone drops nothing
    fits = decide(INVENTED, voice_ms=561 * 6, segments=[Segment(0.354, -0.895)], **session)
    assert fits.kind is Kind.ANSWER


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        (INVENTED, ""),
        ("No, lascia stare, non lo fare adesso.", "No, lascia stare, non lo fare adesso."),
    ],
)
def test_a_phrase_with_far_too_much_voice_is_no_answer_but_a_no(text: str, kept: str) -> None:
    """Claudio asks again: the invented phrase has the name, and would drop the action."""
    decision = answer_to_question(text, voice_ms=11520, segments=[Segment(0.354, -0.895)])
    assert decision.kind is Kind.ANSWER and decision.text == kept


@pytest.mark.parametrize(
    "invented",
    [
        {"voice_ms": 11520, "segments": [Segment(0.354, -0.895)]},
        {"voice_ms": 13000, "prompt": INVENTED},
        {"speech_dbfs": -48.0},
        {"speech_dbfs": -30.0, "below_request_db": 20.0},
    ],
    ids=["too much voice", "the prompt", "far away", "far below the request"],
)
def test_an_invented_name_does_not_stand_for_the_one_an_action_waits_for(invented: dict) -> None:
    """Passed on as an unclear answer it counted as the name: the next "sì", the video's too, ran
    the action. Dropped, the action keeps waiting for the name."""
    waiting = Commands()
    waiting.awaiting = waiting.name_needed = True
    waiting.confirms = lambda text: False
    said = {"responder": waiting, "wake_word": CONVERSATION}
    assert decide(INVENTED, **said, **invented).dropped
    assert decide("Claudio, sì.", **said).kind is Kind.ANSWER
    no = "No, Claudio, lascia stare, non lo fare adesso."
    slow = {"voice_ms": 11520, "segments": [Segment(0.354, -0.895)]}
    assert decide(no, **said, **slow).kind is Kind.ANSWER  # a no is always a no


def test_a_number_takes_longer_than_one_word() -> None:
    """Whisper doubts how to write the digits, and counts them as one word each."""
    f = RequestFilter(noise=NOISE, claude_min_words=3, only_addressed=False)
    sums = "Quanto fa 123456 per 789123?"
    said = {"f": f, "wake_word": CONVERSATION, "segments": [Segment(0.1, -0.85)]}
    assert decide(sums, voice_ms=4600, **said).kind is Kind.ANSWER
    # but a digit does not excuse 11.5 s of a video
    video = decide("Alle 16 ci vediamo da Marco.", voice_ms=11520, **said)
    assert video.dropped and video.reason == "too_much_voice"


def test_a_long_invented_phrase_is_noise_though_whisper_is_sure_of_a_voice() -> None:
    """22/12 22:06:39: 12.8 s of a video, no_speech 0.026. The voice is there, not the words."""
    f = RequestFilter(noise=NOISE, claude_min_words=3, only_addressed=False)
    heard = {"voice_ms": 12800, "segments": [Segment(0.026, -0.85)]}
    decision = decide(INVENTED, f=f, wake_word=CONVERSATION, **heard)
    assert decision.kind is Kind.NOISE and decision.reason == "too_much_voice"


@pytest.mark.parametrize(
    "noise", [{"speech_dbfs": -60.0}, {"segments": [Segment(0.9, -0.3)]}], ids=["quiet", "unsure"]
)
def test_noise_is_no_request_for_an_action_that_waits_for_the_name(noise: dict) -> None:
    """A "barra" out of noise showed the command, and "confermo" needed no name after it."""
    waiting = Commands()
    waiting.awaiting = waiting.name_needed = True
    waiting.confirms = lambda text: False
    said = {"responder": waiting, "wake_word": CONVERSATION}
    assert decide("apri chrome", **said).kind is Kind.ANSWER
    assert decide("apri chrome", **said, **noise).dropped
    assert decide("no", **said, **noise).kind is Kind.ANSWER  # a no is always a no


def test_a_video_does_not_cancel_an_action_that_waits_for_the_name() -> None:
    waiting = Commands()
    waiting.awaiting = waiting.name_needed = True
    waiting.confirms = lambda text: False
    f = RequestFilter(claude_min_words=3, only_addressed=False, noise=NOISE)
    video = "e adesso noi due cosa facciamo qui?"
    said = {"responder": waiting, "f": f, "wake_word": CONVERSATION}
    assert decide(video, **said).kind is Kind.ANSWER  # nobody else was heard talking so far
    assert decide(video, others_talking=True, **said).dropped
    assert decide("no", others_talking=True, **said).kind is Kind.ANSWER  # a no is always a no


def test_after_the_silence_only_a_phrase_that_begins_with_a_no_is_one() -> None:
    """23/12 20:33:52: a voice far away, written "È vero o no?", cancelled the action."""
    waiting = Commands()
    waiting.awaiting = waiting.name_needed = True
    waiting.confirms = lambda text: False
    f = RequestFilter(claude_min_words=3, only_addressed=False, noise=NOISE)
    said = {"responder": waiting, "f": f, "wake_word": CONVERSATION}
    doubt = {"segments": [Segment(0.197, -0.91)]}
    assert decide("È vero o no?", **said, **doubt).dropped
    for others in ("Ma no.", "Ok, non c'è problema.", "Come si annulla un abbonamento?"):
        waiting.confirms = lambda text: True  # as the router says of a no inside
        assert decide(others, **said).dropped
    waiting.confirms = lambda text: False
    nos = ("No.", "Non farlo.", "Lascia stare.", "Aspetta un attimo.", "Eh, no.", "Ehm, eh no.")
    for no in (*nos, "Ok, annulla.", "Va bene, annulla."):
        assert decide(no, **said, **doubt).kind is Kind.ANSWER
    waiting.name_needed = False  # right after "Confermi?" a no is a no anywhere
    assert decide("Eh, no.", **said, **doubt).kind is Kind.ANSWER


def test_unmeasured_voice_is_not_judged() -> None:
    assert decide(WHAT_TIME, voice_ms=None, prompt=PROMPT) == Decision(Kind.ANSWER, WHAT_TIME)


def test_a_prompt_copy_in_the_answer_window_is_no_answer() -> None:
    """Claudio asks again: the copy never confirms nor refuses the action."""
    decision = answer_to_question(WHAT_TIME, voice_ms=63, prompt=PROMPT)
    assert decision == Decision(Kind.ANSWER, "", "prompt_copy")


def test_a_copied_list_of_names_is_noise() -> None:
    decision = decide("Cartelle: Tesi, PSS.", voice_ms=200, prompt=PROMPT)
    assert decision == Decision(Kind.NOISE, "Cartelle: Tesi, PSS.", "prompt_copy")


@pytest.mark.parametrize(
    ("text", "kind"),
    [("", Kind.EMPTY), ("Claudio.", Kind.RELISTEN), ("Ehi Claudio", Kind.RELISTEN)],
)
def test_the_name_alone_is_never_a_prompt_copy(text: str, kind: Kind) -> None:
    """The prompt split on its full stops ends with an empty piece, and a sentence may be only
    the name: nothing, or the lone name, still waits for the request."""
    decision = decide(text, voice_ms=0, prompt=f"Claudio. Ehi Claudio. {PROMPT}")
    assert decision.kind is kind and decision.reason == ""


def test_prompt_copy_is_never_guessed() -> None:
    assert "prompt_copy" in NEVER_GUESSED


# -- before decide() --


def test_closed_list_skips_questions_and_long_phrases() -> None:
    f, r = RequestFilter(closed_list_max_words=5), Commands()
    assert f.wants_closed_list("apri crom", r)
    assert not f.wants_closed_list("come ti chiami?", r)  # a question: for Claude
    assert not f.wants_closed_list("apri chrome", r)  # already understood
    assert not f.wants_closed_list("uno due tre quattro cinque sei", r)
    assert not f.wants_closed_list("Hey Claudio", r)


# -- the short yes (level 2) --


@pytest.mark.parametrize("text", ["sì", "Sì, va bene", "sì sì, va bene"])
def test_short_yes(text: str) -> None:
    assert parse_answer(text) is Answer.YES


@pytest.mark.parametrize("text", ["sì, ma poi è andato via", "ok allora ci vediamo domani"])
def test_long_yes_is_the_tv(text: str) -> None:
    assert parse_answer(text) is Answer.UNCLEAR


def test_long_refusal_still_refuses() -> None:
    assert parse_answer("no aspetta un attimo che ci penso") is Answer.NO


# -- in the Assistant --


def request(make_frames):
    return make_frames("silence", 80) + make_frames("speech", 800) + make_frames("silence", 800)


async def test_noise_never_reaches_the_responder(fake_vad, vad_settings, make_frames) -> None:
    assistant, _, speaker, _ = build(fake_vad, vad_settings, FakeStt("Tremi un podcast"), {1})
    responder = Commands()
    assistant.responder = responder
    assistant.intake.noise = NOISE
    assistant.stt_segments = lambda: [UNSURE]
    await run_frames(assistant, request(make_frames))
    assert responder.seen == [] and speaker.spoken == []
    assert speaker.beeps == ["wake", "cancel"]
    row = assistant.history[-1]
    assert row["outcome"] == "noise" and row["drop_reason"] == "noise"
    assert row["noise"] == "unsure" and row["stt_no_speech"] == 0.7


async def test_figures_logged_on_every_request(fake_vad, vad_settings, make_frames) -> None:
    assistant, _, speaker, _ = build(fake_vad, vad_settings, FakeStt(), {1})
    assistant.intake.noise = NOISE
    assistant.stt_segments = lambda: [SURE]
    await run_frames(assistant, request(make_frames))
    assert speaker.spoken == ["Apro Chrome."]
    row = assistant.history[-1]
    assert row["stt_logprob"] == -0.2 and "drop_reason" not in row


async def test_far_answer_is_not_counted(fake_vad, vad_settings, make_frames) -> None:
    """The test tone peaks around -9 dBFS: with the floor at -5 it is "far away"."""
    assistant, _, _, responder = build(fake_vad, vad_settings, FakeStt("sì"), {1})
    responder.awaiting = True
    assistant.intake.noise = NoiseSettings(answer_min_dbfs=-5.0)
    await run_frames(assistant, request(make_frames))
    assert responder.seen == [""]
    assert assistant.history[-1]["intake"] == "quiet_answer"


@pytest.mark.parametrize(
    ("speech_ms", "seen", "noise"), [(192, [], "prompt_copy"), (800, [WHAT_TIME], None)]
)
async def test_the_assistant_judges_a_prompt_copy_on_its_voice(
    fake_vad, vad_settings, make_frames, speech_ms: int, seen: list[str], noise: str | None
) -> None:
    """Silero's voice and Whisper's prompt reach decide(): 192 ms is too short for 5 words."""
    stt = FakeStt(WHAT_TIME)
    stt.last_prompt = PROMPT
    assistant, _, _, _ = build(fake_vad, vad_settings, stt, {1})
    responder = Commands()
    assistant.responder = responder
    frames = make_frames("silence", 80) + make_frames("speech", speech_ms)
    await run_frames(assistant, frames + make_frames("silence", 800))
    assert responder.seen == seen
    assert assistant.history[-1].get("noise") == noise


async def test_a_prompt_sentence_left_halfway_is_still_a_request(
    fake_vad, vad_settings, make_frames
) -> None:
    """Nothing more said after the "...": the same text and prompt are decided again, on an
    endpointer that resumed the first part without judging its voice: not measured."""
    said = "Claudio, raccontami una storia breve..."
    stt = FakeStt(said)
    stt.last_prompt = PROMPT
    assistant, _speaker, responder = build_continuing(fake_vad, vad_settings, stt)
    frames = make_frames("silence", 80) + make_frames("speech", 800) + make_frames("silence", 3200)
    await run_frames(assistant, frames)
    assert responder.seen == [said]
    assert len(stt.heard) == 1  # the same audio is not transcribed twice
    assert "noise" not in assistant.history[-1]


# -- the transcriber's figures --


def test_transcriber_keeps_the_segments_figures() -> None:
    from tests.unit.test_responder_metrics_stt import make_stt

    stt = make_stt()
    speech = (np.sin(np.arange(16000) / 5) * 0.1).astype(np.float32)
    stt.transcribe(speech)
    assert stt.last_segments == [Segment(0.01, -0.2)]
    stt.transcribe(speech, quick=True)  # the second chance leaves them alone
    assert stt.last_segments == [Segment(0.01, -0.2)]
    stt.transcribe(np.zeros(16000, dtype=np.float32))
    assert stt.last_segments == []


# -- retention --


def test_old_logs_are_deleted(tmp_path) -> None:
    now = time.time()
    old_t = now - 40 * 86400
    sessions, audio = tmp_path / "sessions", tmp_path / "audio"
    old_session, new_session, current = sessions / "old", sessions / "new", sessions / "now"
    for folder in (old_session, new_session, current):
        folder.mkdir(parents=True)
        (folder / "console.log").write_text("x")
    (audio / "rejected").mkdir(parents=True)
    old_wav, new_wav = audio / "a_near_miss.wav", audio / "b_ok.wav"
    old_rejected = audio / "rejected" / "c_no_name.wav"  # a second chance's, kept apart
    for wav in (old_wav, new_wav, old_rejected):
        wav.write_bytes(b"x")
    live, rotated = tmp_path / "metrics.jsonl", tmp_path / "metrics.jsonl.2"
    live.write_text("{}")
    rotated.write_text("{}")
    for path in (old_session, current, old_wav, old_rejected, live, rotated):
        os.utime(path, (old_t, old_t))

    assert purge_old_logs(tmp_path, 30, current=current, now=now) == 4
    assert not old_session.exists() and not old_wav.exists() and not rotated.exists()
    assert not old_rejected.exists()
    assert new_session.exists() and new_wav.exists() and current.exists() and live.exists()
    assert purge_old_logs(tmp_path / "missing", 30) == 0


def test_purge_old_logs_removes_old_notes(tmp_path) -> None:
    now = time.time()
    audio = tmp_path / "audio"
    (audio / "rejected").mkdir(parents=True)
    old, new = audio / "a_ok.json", audio / "rejected" / "b_no_name.json"
    for note in (old, new):
        note.write_text("{}")
    os.utime(old, (now - 40 * 86400,) * 2)
    assert purge_old_logs(tmp_path, 30, now=now) == 1
    assert not old.exists() and new.exists()


def test_interjections_are_not_words() -> None:
    assert content_words("Mm-hmm.") == 0
    assert content_words("Ehm, che ore sono?") == 3
    assert content_words("aspetta un attimo") == 3


# -- a forced wake (W, task 6): the name was scored, not written --


def forced(text: str, responder=None, **heard):
    """A phrase after a wake the forced name score opened: only the wake word's own sound."""
    f = RequestFilter(verify_wake=True, noise=NOISE)
    return decide(text, responder, f=f, name_scored=True, name_sure=False, **heard)


@pytest.mark.parametrize("text", ["Grazie.", ""])
def test_after_a_forced_wake_an_unclear_phrase_relistens(text: str) -> None:
    assert forced(text).kind is Kind.RELISTEN


def test_after_a_forced_wake_a_phrase_without_the_name_is_a_false_wake() -> None:
    assert forced("ok vediamo").kind is Kind.FALSE_WAKE


def test_after_a_forced_wake_a_command_is_kept() -> None:
    assert forced("apri chrome").kind is Kind.ANSWER


@pytest.mark.parametrize("relistened", [False, True])
@pytest.mark.parametrize("text", ["sì", "confermo", "Grazie."])  # level 2 yes, level 3 yes
def test_a_forced_wake_never_answers_an_open_question(text: str, relistened: bool) -> None:
    """The filter sees only that a question is open: its level is the same to it."""
    responder = Commands()
    responder.awaiting = True
    assert forced(text, responder, relistened=relistened).kind is Kind.FALSE_WAKE


@pytest.mark.parametrize(("relistened", "kind"), [(False, Kind.RELISTEN), (True, Kind.EMPTY)])
def test_a_forced_wake_with_an_open_question_and_no_words_listens_once(
    relistened: bool, kind: Kind
) -> None:
    responder = Commands()
    responder.awaiting = True
    assert forced("", responder, relistened=relistened).kind is kind


def test_only_one_relisten_after_a_forced_wake() -> None:
    assert forced("Grazie.").kind is Kind.RELISTEN
    assert forced("", relistened=True).kind is Kind.EMPTY
