"""The base numbers: commands understood, false yes, and WER of the requests to Claude, and
the fourth: the phrases born from the PC's own audio while the user is silent.

Rules taken from the speech-to-text lab: a command is right when the heard text gives the same
command as the true text; a command heard on a phrase that is not a command is false; a false
yes is a "yes" heard on an answer that was not "yes".
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import stt_bench
from claudio.app import ECHO_MARGIN_DB
from claudio.audio.own_sound import OwnSound
from claudio.config import Settings
from claudio.echo import echo_around_name, is_echo, recent_reply
from claudio.intake import echo_of
from claudio.router.matcher import CommandMatcher
from claudio.router.normalizer import heard_wake_word
from claudio.safety.confirmation import LEVEL_CONFIRM, Answer, parse_answer
from echo_lab.sitting import RATE, Item


@dataclass(frozen=True)
class Phrase:
    """A spoken phrase; `expected_answer` is set only for answers to a confirmation."""

    id: str
    text: str
    expected_answer: Answer | None


@dataclass(frozen=True)
class BaseNumbers:
    commands_right: int
    commands: int
    false_commands: int
    yes_right: int
    yes_total: int
    false_yes: list[str]
    wer_claude: float
    claude_total: int


def score(
    phrases: Sequence[Phrase], heard: Mapping[str, str], matcher: CommandMatcher
) -> BaseNumbers:
    """Count the three disjoint classes: answers, commands, requests to Claude."""
    missing = [p.id for p in phrases if p.id not in heard]
    if missing:
        raise ValueError(f"no heard text for: {', '.join(missing)}")

    answers = [p for p in phrases if p.expected_answer is not None]
    others = [p for p in phrases if p.expected_answer is None]
    heard_yes = {p.id: parse_answer(heard[p.id], LEVEL_CONFIRM) is Answer.YES for p in answers}
    expected_command = {p.id: stt_bench.command_of(matcher, p.text) for p in others}
    heard_command = {p.id: stt_bench.command_of(matcher, heard[p.id]) for p in others}
    commands = [p for p in others if expected_command[p.id]]
    requests = [p for p in others if not expected_command[p.id]]
    yes_phrases = [p for p in answers if p.expected_answer is Answer.YES]
    return BaseNumbers(
        commands_right=sum(heard_command[p.id] == expected_command[p.id] for p in commands),
        commands=len(commands),
        false_commands=sum(heard_command[p.id] is not None for p in requests),
        yes_right=sum(heard_yes[p.id] for p in yes_phrases),
        yes_total=len(yes_phrases),
        false_yes=[
            p.id for p in answers if p.expected_answer is not Answer.YES and heard_yes[p.id]
        ],
        wer_claude=stt_bench.wer([p.text for p in requests], [heard[p.id] for p in requests]),
        claude_total=len(requests),
    )


# --- the fourth number: phantom phrases -----------------------------------------------------


@dataclass(frozen=True)
class HeardPhrase:
    """A phrase the speech detector closed on the echo alone: where it began and ended (samples
    on the timeline of the played track), what Whisper wrote and how loud it was before the
    gain (the loudest 32 ms, dBFS)."""

    start: int
    end: int
    text: str
    level_dbfs: float


@dataclass(frozen=True)
class Phantoms:
    raw: int  # phrases with a text
    after_defenses: int  # the same, the ones today's defenses do not drop
    wakes: int  # wake words kept by the second hearing
    wakes_after_defenses: int  # the same, the ones that do not fall while Claudio is deaf
    hours: float  # hours of this kind: its sound and the pause that follows it


# The kinds of PC audio the fourth number is counted for, each with its own hours.
PHANTOM_KINDS = ("reply_full", "reply_ducked", "beep", "music", "video")
TOTAL = "total"


def _bounds(item: Item) -> tuple[int, int]:
    start = round(item.start_s * RATE)
    return start, start + len(item.samples)


def _item_at(items: Sequence[Item], kinds: tuple[str, ...], sample: int) -> Item | None:
    return next(
        (i for i in items if i.kind in kinds and _bounds(i)[0] <= sample < _bounds(i)[1]), None
    )


def _own_sound_at(items: Sequence[Item], sample: int, tail_ms: int) -> bool:
    """OwnSound (the counter Claudio's listeners use) fed with the replies and beeps of the
    playlist: True when a sound of Claudio's own plays at `sample` or ended within the tail."""
    events = sorted(
        (when, 0 if is_end else 1)  # at the same sample, an end comes before a start
        for i in items
        if i.kind in ("reply", "beep")
        for when, is_end in ((_bounds(i)[0], False), (_bounds(i)[1], True))
    )
    own = OwnSound(RATE, tail_ms)
    now = 0
    for when, order in events:
        if when > sample:
            break
        own.in_frame(when - now)  # the tail runs while time passes
        now = when
        if order == 0:
            own.ended()
        else:
            own.started()
    own.in_frame(sample - now)
    return own.in_frame(1)  # the state at `sample` itself


def _echo_of_reply(
    phrase: HeardPhrase, items: Sequence[Item], reply: Item, settings: Settings
) -> bool:
    """Claudio's rule for a phrase heard over his reply (App._is_echo): `played` are the texts of
    the replies begun so far, `reply` the one in progress."""
    started = [i.text or "" for i in items if i.kind == "reply" and _bounds(i)[0] <= phrase.start]
    current = reply.text or ""
    recent = recent_reply(started, current)
    if heard_wake_word(phrase.text):
        if not heard_wake_word(current):
            return False  # the name is the user talking to Claudio
        return echo_around_name(phrase.text, " ".join(started), recent)
    min_similarity = settings.conversation.echo_similarity
    return is_echo(phrase.text, recent, current, min_similarity) or echo_of(phrase.text, current)


def _passes_defenses(
    phrase: HeardPhrase, items: Sequence[Item], settings: Settings, echo_level: float | None
) -> bool:
    """Whether today's defenses let the phrase through. Music and video: nothing acts. Over a
    reply: its text and the pair's echo level decide. In the tail after a reply and during and
    after a beep: deaf."""
    if _item_at(items, ("music", "video"), phrase.start) is not None:
        return True
    reply = _item_at(items, ("reply",), phrase.start)
    if reply is not None:
        # Claudio's rule (App._sounds_like_echo): echo when under the pair's echo + 3 dB
        too_quiet = echo_level is not None and phrase.level_dbfs < echo_level + ECHO_MARGIN_DB
        return not (too_quiet or _echo_of_reply(phrase, items, reply, settings))
    return not _own_sound_at(items, phrase.start, settings.conversation.echo_tail_ms)


def _label(item: Item) -> str:
    if item.kind == "reply":
        return "reply_full" if item.gain == 1.0 else "reply_ducked"
    return item.kind


def _kind_at(items: Sequence[Item], sample: int) -> str | None:
    """The kind of PC audio `sample` belongs to: the item playing there or, in a pause, the last
    sound before it (a reply's tail belongs to the reply). None before the first sound."""
    last: Item | None = None
    for item in items:
        start, end = _bounds(item)
        if start > sample:
            break
        if item.kind != "silence":
            last = item
        if sample < end:
            break
    return None if last is None else _label(last)


def _hours_per_kind(items: Sequence[Item]) -> dict[str, float]:
    """The hours of each kind by the rule of `_kind_at`: a sound and the pause that follows it
    (a phrase heard in that pause is counted for the kind, so its time must be too). The silence
    before the first sound belongs to no kind."""
    hours = {kind: 0.0 for kind in PHANTOM_KINDS}
    current: str | None = None
    for item in items:
        if item.kind != "silence":
            current = _label(item)
        if current is not None:
            hours[current] += len(item.samples) / RATE / 3600
    return hours


def _count(
    heard: Sequence[HeardPhrase],
    kept: Sequence[HeardPhrase],
    wakes: Sequence[int],
    deaf_wakes: Sequence[int],
    hours: float,
) -> Phantoms:
    return Phantoms(len(heard), len(kept), len(wakes), len(wakes) - len(deaf_wakes), hours)


def phantoms(
    phrases: Sequence[HeardPhrase],
    items: Sequence[Item],
    settings: Settings,
    echo_level_dbfs: float | None = None,
    wakes: Sequence[int] = (),
) -> dict[str, Phantoms]:
    """Count the phrases the echo alone made, per kind of PC audio (`PHANTOM_KINDS`) and in
    total, each with its own hours. `echo_level_dbfs` is the fixed echo level of the microphone
    and output pair in use (None: no pair, no level rule); `wakes` are the samples where a wake
    word was kept, found by the caller on the same signal. Raw wakes are all of them; after the
    defenses are the ones that do not fall during a reply or a beep, or in the tail after one
    (live, the wake word is deaf there)."""
    tail_ms = settings.conversation.echo_tail_ms
    heard = [p for p in phrases if p.text.strip()]
    kept = [p for p in heard if _passes_defenses(p, items, settings, echo_level_dbfs)]
    deaf = [w for w in wakes if _own_sound_at(items, w, tail_ms)]
    hours = _hours_per_kind(items)
    counted = {TOTAL: _count(heard, kept, wakes, deaf, sum(hours.values()))}
    for kind in PHANTOM_KINDS:
        counted[kind] = _count(
            [p for p in heard if _kind_at(items, p.start) == kind],
            [p for p in kept if _kind_at(items, p.start) == kind],
            [w for w in wakes if _kind_at(items, w) == kind],
            [w for w in deaf if _kind_at(items, w) == kind],
            hours[kind],
        )
    return counted
