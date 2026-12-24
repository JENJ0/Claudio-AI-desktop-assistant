"""Entry point: python -m claudio  (or: uv run claudio)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import math
import sys
import threading
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from claudio import __version__
from claudio.config import (
    ConfigError,
    Settings,
    TtsSettings,
    load_settings,
)
from claudio.gpu import GpuMemory, GpuSampler, has_room, read_gpu
from claudio.logging_setup import enable_crash_log, loading_trace, setup_logging
from claudio.presence.follow import (
    CHAT_DB,
    STYLE_FILE,
    follow,
    load_style,
    start_presence,
    wide_bar,
)
from claudio.session_log import drop_old_lines

if TYPE_CHECKING:
    import numpy as np

    from claudio.app import Assistant, BargeIn
    from claudio.audio.capture import AudioCapture
    from claudio.audio.echo_cancel import EchoCanceller
    from claudio.audio.level import AutoGain
    from claudio.audio.loopback import LoopbackReference
    from claudio.audio.recorder import UtteranceRecorder
    from claudio.audio.tape import TapeRecorder
    from claudio.audio.vad import Endpointer, SileroVad, VoiceMeter
    from claudio.brain.claude import ClaudeBrain
    from claudio.chat.launcher import ChatWindow
    from claudio.cost.tracker import CostTracker
    from claudio.memory.store import MemoryStore
    from claudio.memory.tools import MemoryTools
    from claudio.metrics import MetricsWriter
    from claudio.pc.tools import Desktop, PcTools
    from claudio.presence.link import Presence
    from claudio.protocols import Speaker
    from claudio.router.actions import ActionContext
    from claudio.router.command_tool import CommandTool
    from claudio.router.matcher import CommandMatcher
    from claudio.router.responder import LocalResponder
    from claudio.single_instance import Calls
    from claudio.stt.recovery import CommandRecovery, Rescorer
    from claudio.stt.transcriber import WhisperTranscriber
    from claudio.system import SystemControl
    from claudio.tts.elevenlabs import ElevenLabsSynth
    from claudio.tts.jack import JackSynth
    from claudio.tts.speaker import StreamingSpeaker
    from claudio.wakeword.detector import OpenWakeWordDetector

log = logging.getLogger("claudio")

Photo = Callable[[], contextlib.AbstractContextManager[None]]
BARGE_LEAD_MS = 250  # kept before a voice heard over the reply: its soft first sound
CLOSE_POLL_S = 0.5  # how often close_when_idle looks for "chiuditi"
CLOSE_GRACE_S = 1.0  # a microphone sends a frame every 80 ms: this long means none is coming
# Wake word and voice threads imported scipy together; the start fell 17/11, 18/11, 19/11.
PRELOAD: tuple[str, ...] = ("scipy.signal",)  # brings scipy.stats and scipy.spatial too
PRELOAD_LOCK = threading.Lock()  # taken by the wake word and voice loaders only


def build_tracker(settings: Settings) -> CostTracker:
    from claudio.cost.pricing import load_pricing
    from claudio.cost.tracker import open_tracker

    cost = settings.cost
    return open_tracker(
        load_pricing(settings.resolve(cost.pricing_file)),
        settings.resolve(cost.db_file),
        cost.daily_budget,
        cost.warn_at,
    )


def build_memory(
    settings: Settings, clock: Callable[[], float] | None = None
) -> MemoryStore | None:
    """The long-term memory; None when it is off or its database cannot be opened (Claudio
    then works as before, without memories). `clock`: the store's wall clock (the replay gate
    fixes it: a memory's date reaches Claude's prompt)."""
    import sqlite3

    from claudio.memory.store import MemoryStore

    memory = settings.memory
    if not memory.enabled:
        log.info("Memoria spenta ([memory] enabled = false)")
        return None
    path = settings.resolve(memory.db_file)
    try:
        store = MemoryStore(
            path, memory.max_items, memory.max_chars, **({} if clock is None else {"clock": clock})
        )
    except (OSError, sqlite3.Error) as exc:
        log.error("Memoria non disponibile (%s): %s", path, exc)
        return None
    log.info("Memoria: %d ricordi in %s", len(store), path)
    return store


def build_responder(
    settings: Settings,
    ctx: ActionContext,
    system: SystemControl | None = None,
    chat: ChatWindow | None = None,
    tracker: CostTracker | None = None,
    client: Any | None = None,
    desktop: Desktop | None = None,
    home: Path | None = None,
    memory_clock: Callable[[], float] | None = None,
    clock: Callable[[], float] | None = None,
    presence: Presence | None = None,
    photo: Photo | None = None,
) -> LocalResponder:
    """`tracker`: open it on the thread that runs the requests (its SQLite connection only
    works there) when this runs in a loader thread. `client`, `desktop`, `home` and
    `memory_clock` are the replay gate's edges (a cassette client, a fake desktop, a fake home,
    a fixed clock); `clock` is the brain's own clock; None: as in production."""
    from claudio.memory.voice import MemoryVoice
    from claudio.router.actions import ActionRunner
    from claudio.router.command_tool import CommandTool
    from claudio.router.matcher import CommandMatcher, load_commands
    from claudio.router.responder import LocalResponder

    commands = load_commands(settings.resolve(settings.router.commands_file))
    matcher = CommandMatcher(commands, settings.router.fuzzy_threshold)
    log.info("Router: %d comandi locali", len(commands))
    if tracker is None:
        tracker = build_tracker(settings)
    store = build_memory(settings, memory_clock)
    memory = MemoryVoice(store) if store is not None else None
    actions = ActionRunner(
        ctx, system=system, tracker=tracker, chat=chat, memory=memory, presence=presence
    )
    # Claude runs the commands it recognises in garbled words through the same actions.
    own_commands = CommandTool(commands, actions, matcher.threshold)
    brain = build_brain(
        settings,
        tracker,
        chat,
        own_commands,
        store,
        client=client,
        desktop=desktop,
        home=home,
        clock=clock,
        photo=photo,
    )
    if brain is not None:  # off, Claude asks no question
        brain.silenced = lambda: actions.system.off
        if brain.tools is not None:
            actions.ctx = replace(
                ctx, front_window=partial(brain.tools.front_for_router, ctx.front_window)
            )
    guesser = None
    if brain is not None and settings.guess.enabled:
        from claudio.brain.guess import Guesser
        from claudio.cost.pricing import PricingError

        try:
            tracker.pricing.price(settings.guess.model)  # no price: the spend would not count
        except PricingError as exc:
            log.error("Ipotesi di Claude spente: %s", exc)
        else:
            # Same client as the replies, its own cheap model ([guess] model): ~0.0001 $ a call.
            guesser = Guesser(brain.client, tracker, settings.claude, settings.guess, commands)
    return LocalResponder(
        matcher,
        actions,
        settings.router.unknown_reply,
        settings.router.error_reply,
        fallback=brain.ask if brain else None,
        fallback_info=(lambda: brain.last_call) if brain else None,
        on_prepare=brain.warm_up if brain else None,
        fallback_awaiting=(lambda: brain.awaiting) if brain else None,
        fallback_question=(lambda: brain.question_waiting) if brain else None,
        fallback_cancel=brain.cancel_pending if brain else None,
        fallback_repeats=brain.repeats_waiting if brain else None,
        fallback_stop=brain.stop_acting if brain else None,
        fallback_note=brain.note_local if brain else None,
        fallback_cut=brain.reply_cut if brain else None,
        fallback_dropped=brain.dropped_action if brain else None,
        fallback_heard=brain.heard if brain else None,
        fallback_shown=brain.command_shown if brain else None,
        fallback_guess=guesser,
        fallback_guess_info=(lambda: guesser.last_call) if guesser else None,
        guess=settings.guess,
        memory=memory,
        private_words=settings.pc.private_windows,
    )


def build_pc_tools(
    settings: Settings,
    commands: CommandTool | None = None,
    memory: MemoryTools | None = None,
    desktop: Desktop | None = None,
    home: Path | None = None,
    photo: Photo | None = None,
) -> PcTools | None:
    """The tools Claude acts on the PC with: Windows only, and only with [pc] enabled.
    `commands`: Claudio's own commands (volume, chat, off...) as one more tool; `memory`:
    "remember" and "forget". `desktop` and `home`: a fake desktop and home (the replay gate);
    None: Windows and the user's folder. `photo`: inside it Claudio's own windows
    leave the pictures Claude looks at."""
    if not settings.pc.enabled:
        log.info("Azioni sul PC spente ([pc] enabled = false)")
        return None
    if sys.platform != "win32":
        log.info("Azioni sul PC: solo su Windows")
        return None
    from claudio.pc.tools import PcTools

    if desktop is None:
        from claudio.pc.windows import WindowsDesktop

        desktop = WindowsDesktop(photo=photo) if photo else WindowsDesktop()
    tools = PcTools(desktop, settings.pc, home=home, commands=commands, memory=memory)
    log.info(
        "Azioni sul PC: %d strumenti, cartelle %s, %d tasti senza conferma",
        len(tools.definitions()),
        ", ".join(settings.pc.roots),
        len(tools.safe_keys),
    )
    return tools


def build_brain(
    settings: Settings,
    tracker: CostTracker,
    chat: ChatWindow | None = None,
    commands: CommandTool | None = None,
    memory: MemoryStore | None = None,
    client: Any | None = None,
    desktop: Desktop | None = None,
    home: Path | None = None,
    clock: Callable[[], float] | None = None,
    photo: Photo | None = None,
) -> ClaudeBrain | None:
    """Claude for what no command understands; None when it is switched off. A missing key
    still builds it: Claudio then says where the key goes instead of "I can't do that".
    With a `memory`, Claude sees the memories and may save and forget them. `client`,
    `desktop`, `home`, `clock`: the replay gate's edges (None: the real ones)."""
    from claudio.brain.claude import ClaudeBrain, make_client, reply_cap
    from claudio.brain.personality import load_personality
    from claudio.cost.pricing import PricingError
    from claudio.memory.prompt import MemoryPrompt
    from claudio.memory.tools import MemoryTools

    claude = settings.claude
    if not claude.enabled:
        log.info("Claude spento ([claude] enabled = false): solo comandi locali")
        return None
    try:
        tracker.pricing.price(claude.model)  # no prices, no calls: the spend must be counted
    except PricingError as exc:
        log.error("Claude spento: %s", exc)
        return None
    key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else ""
    if not key.strip() and client is None:
        log.warning("ANTHROPIC_API_KEY mancante nel file .env: Claude non risponderà")
    if client is None and key.strip():
        client = make_client(key.strip(), claude.timeout_s, claude.keepalive_s)
    personality = load_personality(
        settings.resolve(claude.personality_file), claude.personality_max_chars
    )
    remember = settings.memory
    brain = ClaudeBrain(
        client,
        tracker,
        claude,
        tools=build_pc_tools(
            settings,
            commands,
            MemoryTools(memory, remember.learn) if memory is not None and remember.tools else None,
            desktop=desktop,
            home=home,
            photo=photo,
        ),
        pc=settings.pc,
        clock=clock if clock is not None else time.monotonic,
        personality=personality,
        on_show=chat.show_command if chat is not None else None,  # read before «confermo»
        hides_command=(lambda: chat.hides_command) if chat is not None else None,
        memory=(
            MemoryPrompt(memory, remember.block_chars, remember.relevant)
            if memory is not None
            else None
        ),
    )
    log.info(
        "Claude: %s, max %d token (con strumenti %d), thinking %s, "
        "cache %s, budget %.2f al giorno, personalità %d caratteri",
        claude.model,
        reply_cap(claude, settings.pc, with_tools=False),
        reply_cap(claude, settings.pc, with_tools=True),
        "on" if claude.thinks else "off",
        "on" if claude.cache else "off",
        tracker.daily_budget,
        len(personality),
    )
    return brain


def make_jack(settings: Settings, session: Path | None = None) -> JackSynth:
    """The Qwen3-TTS worker, not started yet; its fallback voice is set by build_synth(). With a
    `session` folder (and logging.save_voice) every piece Qwen3-TTS says is saved and checked
    there, in jack/. Takes are checked before they are played (jack_take_check) and each
    text keeps the seed of its good take in data/jack_takes.json."""
    from claudio.tts.jack import JackSynth, worker_command
    from claudio.tts.takes import TakeStore, voice_profile
    from claudio.tts.voice_check import TakeJudge, VoiceMonitor

    tts = settings.tts
    models = settings.resolve(settings.models_dir)
    target = tts.jack_lufs or -24.0  # with the level guard off, still the reference
    judge = TakeJudge(target_lufs=target, usual_hz=tts.jack_usual_hz)
    takes = TakeStore(settings.resolve(settings.data_dir) / "jack_takes.json", voice_profile(tts))
    jack = JackSynth(
        worker_command(models, tts),
        None,
        tts.jack_startup_timeout_s,
        tts.jack_sentence_timeout_s,
        rvc=tts.jack_rvc,
        words=tts.jack_words,
        first_wait_s=tts.jack_first_wait_s,
        monitor=VoiceMonitor(session / "jack", judge=judge)
        if session is not None and settings.logging.save_voice
        else None,
        judge=judge if tts.jack_take_check else None,
        takes=takes,
        seed=tts.jack_seed,
        retries=tts.jack_take_retries,
        first_retries=tts.jack_first_retries,
    )
    need = tts.jack_min_free_vram_mb
    if need:  # loads on demand and restarts after a failure wait while the card has no room
        # (the start at launch is not held back: replies just do not wait for it)
        jack.can_start = lambda: has_room(need)
    return jack


def build_synth(settings: Settings, jack: JackSynth | None = None) -> tuple[Any, str]:
    """The configured voice; Piper if Kokoro cannot start, so Claudio always speaks.
    With engine "jack" that voice is the fallback of the Qwen3-TTS worker. With "elevenlabs" the
    online voice is on top, Qwen3-TTS (or the base voice) is its fallback, and it is probed at
    build (a failed probe keeps it in the chain). `jack` is the worker made by run_assistant
    (already starting in the background, or not started yet when it loads on demand); without
    it one is made here: started and waited for (--text), or left unstarted on demand."""
    if not settings.tts.jack_in_chain:
        return build_base_synth(settings)
    synth, name = _jack_over_base(settings, jack)
    if settings.tts.engine == "elevenlabs" and (online := make_elevenlabs(settings, synth)):
        if problem := online.probe_at_start():  # kept in the chain: the network may come back
            log.warning("Voce online non disponibile (%s): parla %s", problem, name)
        return online, f"ElevenLabs (fallback {name})"
    return synth, name


def _jack_over_base(settings: Settings, jack: JackSynth | None) -> tuple[Any, str]:
    """Qwen3-TTS with the base voice as its fallback; the base voice alone if it does not start.
    On demand (engine "elevenlabs") a worker made here is returned unstarted: it loads at the
    first need."""
    from claudio.tts.jack import WorkerError

    fallback, fallback_name = build_base_synth(settings)
    if jack is None:
        jack = make_jack(settings)
        if not jack_on_demand(settings):  # on demand: it starts by itself at the first need
            try:
                jack.start()
            except WorkerError as exc:
                log.warning("Qwen3-TTS non disponibile (%s): uso %s", exc, fallback_name)
                return fallback, fallback_name
    jack.fallback = fallback
    return jack, f"Qwen3-TTS (fallback {fallback_name})"


def make_elevenlabs(settings: Settings, fallback: Any) -> ElevenLabsSynth | None:
    """The online voice over `fallback`; None (a warning) without ELEVENLABS_API_KEY."""
    from claudio.tts.elevenlabs import ElevenLabsSynth

    if settings.elevenlabs_api_key is None:
        log.warning("ELEVENLABS_API_KEY manca in .env: parla la voce locale")
        return None
    key = settings.elevenlabs_api_key.get_secret_value()
    # A bad character makes httpx2 raise at build time or h11 print the key in its error.
    if not key or not key.isascii() or not key.isprintable() or key != key.strip():
        log.warning(
            "ELEVENLABS_API_KEY in .env non valida (vuota, spazi o caratteri non ammessi): "
            "parla la voce locale"
        )
        return None
    from claudio.cost.ledger import VoiceLedger
    from claudio.cost.voice import VoiceCredits

    tts = settings.tts
    credits = VoiceCredits(
        VoiceLedger(settings.resolve(settings.cost.db_file)), settings.cost.warn_at
    )
    from claudio.tts.eleven_cache import TakeCache, eleven_profile
    from claudio.tts.fixed import fixed_pieces

    cache = TakeCache(settings.resolve(settings.data_dir) / "eleven_cache", eleven_profile(tts))
    return ElevenLabsSynth(
        key,
        tts.eleven_voice_id,
        tts.eleven_model,
        fallback,
        stability=tts.eleven_stability,
        similarity=tts.eleven_similarity,
        timeout_s=tts.eleven_timeout_s,
        lufs=tts.jack_lufs,
        credits=credits,
        cache=cache,
        fixed=fixed_pieces(settings),
        fallback_idle_s=tts.jack_idle_close_s if tts.jack_on_demand else 0.0,
    )


def startup_credit_notice(synth: Any) -> str | None:
    """The credits notice of the online voice (None for other voices). Call it once: it
    claims the notice, so a second call returns nothing."""
    from claudio.tts.elevenlabs import ElevenLabsSynth

    if isinstance(synth, ElevenLabsSynth) and synth.credits is not None:
        return synth.credits.startup_notice()
    return None


def announcer(assistant: Any, loop: asyncio.AbstractEventLoop) -> Callable[[str], None]:
    """A `notify` for the online voice: says `text` through the assistant, after the reply.
    Safe from any thread, including the loop's own; it never waits for the announcement."""
    tasks: set[asyncio.Task[None]] = set()  # a task nobody references can be garbage collected

    def schedule(text: str) -> None:
        task = loop.create_task(assistant.announce(text))
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    def notify(text: str) -> None:
        loop.call_soon_threadsafe(schedule, text)

    return notify


def announce_after(ready: asyncio.Future[None], assistant: Any) -> Callable[[str], Awaitable[bool]]:
    """A `say` for a notice found while Claudio runs: never ahead of "Sono pronto." (`ready`
    is announce_ready's task), and like it between two requests and never while off. True
    once heard; closing before "Sono pronto." cancels it, so it is not taken as said."""

    async def say(text: str) -> bool:
        with contextlib.suppress(Exception):  # "Sono pronto." failed: this one is said anyway
            await asyncio.shield(ready)  # shielded: cancelling this never cancels "Sono pronto."
        await assistant.announce(text)
        # "Chiuditi" came while it waited: the closing may have cut it short.
        return not assistant.system.stopping

    return say


SWITCH_NOTICE = "Passo {target}."


def switch_target(full_name: str, names: dict[str, str]) -> str:
    """How the notice names a microphone: the first key of `names` (in its order) found in its
    Windows name, any case; otherwise "al microfono" and the device in it."""
    from claudio.audio.effects import spoken_name

    name = full_name.casefold()
    return next(
        (said for key, said in names.items() if key.casefold() in name),
        f"al microfono {spoken_name(full_name)}",
    )


def switch_notice(
    say: Callable[[str], Awaitable[bool]], system: SystemControl, names: dict[str, str]
) -> Callable[[str], None]:
    """capture.on_switch: says the microphone Claudio moved to on his own, with `say`
    (announce_after). Off at the switch: only the log, never later; going off
    drops the notice not said yet, and so does a newer switch. Never raises: it runs
    inside the capture's error handling, where an exception reads as a lost microphone."""
    from claudio.system import OFF

    waiting: list[asyncio.Future[bool]] = []  # the last notice, referenced or it may be collected

    def drop_when_silenced(what: str) -> None:
        """Never said after "accenditi"."""
        if what != OFF or not waiting:
            return
        if waiting.pop().cancel():  # False: said already
            log.info("Avviso del cambio di microfono non detto: spento")

    system.subscribe(drop_when_silenced)

    def notice(full_name: str) -> None:
        try:
            if waiting:
                waiting.pop().cancel()  # it named a microphone already left
            text = SWITCH_NOTICE.format(target=switch_target(full_name, names))
            if system.off:
                log.info("Avviso non detto, spento: %s", text)
                return
            log.info("Avviso a voce: %s", text)
            waiting.append(asyncio.ensure_future(say(text)))  # a task on the running loop
        except Exception:
            log.exception("Avviso del cambio di microfono non riuscito")

    return notice


def free_to_switch(assistant: Any) -> Callable[[], bool]:
    """capture.may_switch: a switch of microphone waits for Claudio to be free (idle, or a
    session nobody is speaking in), and not checking a wake word (still IDLE then). Off is free
    too: the switch is what lets him hear "accenditi" again."""
    return lambda: assistant.free and not assistant.checking_wake


def free_to_rescan(assistant: Any) -> Callable[[], bool]:
    """capture.may_rescan: after a microphone error the re-scan waits only while Claudio's own
    sound plays (a reply from its first sample to its last, an announcement, a beep): it closes
    PortAudio under the player. Listening it runs at once: with no microphone no frame comes to
    end the listening, so waiting for idle would leave Claudio deaf for good. After Windows'
    change it waits for both: idle comes back while the cancel beep is still written."""
    return lambda: not assistant.own_sound.playing


def build_base_synth(settings: Settings) -> tuple[Any, str]:
    from claudio.tts.speaker import PiperSynth, voice_path

    models = settings.resolve(settings.models_dir)
    if settings.tts.engine != "piper":
        try:
            from claudio.tts.kokoro import KokoroSynth

            return KokoroSynth(
                models / "kokoro", settings.tts
            ), f"Kokoro {settings.tts.kokoro_voice}"
        except Exception as exc:
            log.warning("Kokoro non disponibile (%s): uso Piper %s", exc, settings.tts.voice)
    synth = PiperSynth(voice_path(models / "piper", settings.tts.voice), settings.tts)
    return synth, f"Piper {settings.tts.voice}"


def build_speaker(
    settings: Settings, jack: JackSynth | None = None, start_player: bool = True
) -> StreamingSpeaker:
    """`start_player` False: the caller opens the audio output (run_assistant does it on the
    main thread, as this runs in a loader thread there)."""
    from claudio.audio.player import AudioPlayer
    from claudio.tts.speaker import StreamingSpeaker

    synth, name = build_synth(settings, jack)
    player = AudioPlayer(settings.audio.output_sample_rate, settings.audio.output_device)
    if start_player:
        player.start()
    speaker = StreamingSpeaker(
        synth,
        player,
        settings.audio.beep_volume,
        first_clause_chars=settings.tts.first_clause_chars,
        group_chars=group_chars(settings.tts, synth),
        group_first_chars=settings.tts.jack_group_first_chars,
        group_pause_s=settings.tts.jack_group_pause_ms / 1000,
    )
    speaker.warm_up()
    log.info("TTS: %s (%d Hz)", name, synth.sample_rate)
    return speaker


def group_chars(tts: TtsSettings, synth: Any) -> int:
    """How many characters of a reply go to the voice together (0 = sentence by sentence),
    by the voice actually on top of the chain: with no ElevenLabs key Qwen3-TTS speaks."""
    from claudio.tts.elevenlabs import ElevenLabsSynth
    from claudio.tts.jack import JackSynth

    if isinstance(synth, ElevenLabsSynth):
        return tts.eleven_group_chars
    return tts.jack_group_chars if isinstance(synth, JackSynth) else 0


def online_voice_ok(synth: Any) -> bool:
    """True when the voice on top is ElevenLabs and its startup probe found no problem."""
    from claudio.tts.elevenlabs import ElevenLabsSynth

    return isinstance(synth, ElevenLabsSynth) and synth.problem is None


def jack_on_demand(settings: Settings) -> bool:
    """True when the Qwen3-TTS worker is not loaded at start while ElevenLabs may answer."""
    return settings.tts.engine == "elevenlabs" and settings.tts.jack_on_demand


def jack_needed_now(synth: Any) -> bool:
    """True when Qwen3-TTS must load at start: the voice on top is not ElevenLabs (no key), its
    probe found a problem, or its credits are finished. Unreadable credits count as not
    finished (a line in the log): the first failed sentence starts Qwen3-TTS by itself."""
    if not online_voice_ok(synth):
        return True
    if synth.credits is None:
        return False
    try:
        return bool(synth.credits.exhausted())
    except Exception as exc:
        log.warning("Crediti ElevenLabs non leggibili all'avvio (%s): Qwen3-TTS non parte ora", exc)
        return False


def start_jack(jack: JackSynth, settings: Settings, jack_error: list[Exception | None]) -> bool:
    """Start the Qwen3-TTS worker in the background (the graphics card checked first); True when
    the card is busy and replies do not wait for it."""
    need = settings.tts.jack_min_free_vram_mb
    wait_s = jack_wait_s(settings, read_gpu() if need else None)
    jack.start_in_background(jack_error.append, wait_s)
    return wait_s is not None


def jack_wait_s(settings: Settings, gpu: GpuMemory | None) -> float | None:
    """How long replies may wait for the Qwen3-TTS worker while it loads: not at all when the
    graphics card is already full (a game): it loaded in 21 s, or never (30/10), and every
    reply meanwhile waited up to jack_first_wait_s. None = the configured wait."""
    need = settings.tts.jack_min_free_vram_mb
    if gpu is None or not need or gpu.free_mb >= need:
        return None
    log.warning(
        "Scheda video occupata (libera %d MB su %d%s): finché Qwen3-TTS non è pronto "
        "risponde la voce di riserva",
        gpu.free_mb,
        gpu.total_mb,
        f", calcolo al {gpu.busy_pct}%" if gpu.busy_pct is not None else "",
    )
    return 0.0


def startup_notices(
    settings: Settings,
    jack_running: bool,
    stt_device: str,
    gpu_busy: bool = False,
    online_ok: bool = True,
    credit_notice: str | None = None,
    tape_on: bool = False,
) -> list[str]:
    """What Claudio says out loud at startup when it runs degraded: a warning in the console
    alone went unnoticed (on 23/10 the Qwen3-TTS worker failed and Kokoro answered all evening)."""
    notices: list[str] = []
    if settings.tts.engine == "elevenlabs" and not online_ok:
        notices.append("La voce online non è partita: uso quella locale.")
    if settings.tts.jack_in_chain and not jack_running:
        notices.append("La voce locale non è partita: uso quella di riserva.")
        if gpu_busy:  # a fact, maybe not the cause: the cause is in the log
            notices.append("All'avvio la scheda video era quasi piena.")
    if settings.stt.device == "auto" and stt_device == "cpu":
        notices.append("La scheda video non è disponibile: ti capisco più lentamente.")
    failed = bool(notices)
    if credit_notice:
        notices.append(credit_notice)
    if failed:  # the credits notice alone is not a failure
        notices.append("Il motivo è nel log.")
    if tape_on:
        notices.append(
            "Il nastro è acceso: registro il microfono e l'audio del PC per un'ora al massimo."
        )
    return notices


def preload(modules: tuple[str, ...] = PRELOAD) -> None:
    """Import `modules` one loader at a time: the loaders that use scipy call this first."""
    with PRELOAD_LOCK:
        for name in modules:
            import_module(name)


def after_preload(load: Callable[[], Any]) -> Callable[[], Any]:
    """`load` as a loader that runs preload() before its own work."""

    def run() -> Any:
        preload()
        return load()

    return run


def load_all(tasks: dict[str, Callable[[], Any]], parallel: bool = True) -> dict[str, Any]:
    """Run the loaders, at the same time when `parallel` (threads: the models load in C code
    that releases the GIL, so they overlap), and log how long each took. An error is raised
    once every loader has ended, so none is left half way."""
    took: dict[str, float] = {}

    def timed(name: str, load: Callable[[], Any]) -> Any:
        start = time.perf_counter()
        try:
            return load()
        finally:
            took[name] = time.perf_counter() - start

    if parallel:
        with ThreadPoolExecutor(max_workers=len(tasks), thread_name_prefix="load") as pool:
            futures = {name: pool.submit(timed, name, load) for name, load in tasks.items()}
            wait(futures.values())
        results = {name: future.result() for name, future in futures.items()}
    else:
        results = {name: timed(name, load) for name, load in tasks.items()}
    log.info(
        "Avvio: %s (in parallelo: %s)",
        ", ".join(f"{name} {took[name]:.1f} s" for name in tasks),
        "sì" if parallel else "no",
    )
    return results


async def run_text(settings: Settings, text: str) -> None:
    """Router + TTS on typed text: tests the reply path without microphone or STT."""
    from claudio.router.actions import ActionContext

    responder = build_responder(settings, ActionContext.real())
    speaker = build_speaker(settings)
    start = time.perf_counter()
    first: list[float] = []
    await speaker.speak(
        responder.respond(text),  # as if Whisper heard it
        on_first_audio=lambda: first.append(time.perf_counter()),
    )
    if first:
        log.info("Prima parola dopo %.0f ms (router + TTS)", (first[0] - start) * 1000)
    speaker.player.close()


def build_vocabulary(settings: Settings) -> Any:
    """The folder, program and open window names for Whisper's prompt (folders and programs
    read now in a thread)."""
    from claudio.stt.vocabulary import Vocabulary, default_folders, default_shortcut_folders

    folders = default_folders(Path.home())
    windows = None
    if sys.platform == "win32":
        from claudio.pc.windows import window_titles

        windows = window_titles
    vocabulary = Vocabulary(
        lambda: folders,
        lambda: default_shortcut_folders(folders[0]),
        words=settings.stt.vocabulary_words,
        max_folders=settings.stt.vocabulary_folders,
        max_programs=settings.stt.vocabulary_programs,
        windows=windows,
        max_windows=settings.stt.vocabulary_windows,
    )
    vocabulary.refresh()
    return vocabulary


def build_recovery(
    settings: Settings, whisper: Rescorer, matcher: CommandMatcher
) -> CommandRecovery | None:
    """Whisper's second opinion on a short phrase no command understands (stt/recovery.py);
    None when [recovery] is off, and when Whisper fell back to the CPU: there the small model
    adds 1-3 s to every short request and the thresholds were measured on large-v3."""
    from claudio.router.matcher import load_commands
    from claudio.stt.recovery import CommandRecovery

    if not settings.recovery.enabled:
        return None
    device, model = getattr(whisper, "device", "cuda"), getattr(whisper, "model_name", "")
    if device != "cuda" or model != settings.stt.model:
        log.info("Seconda opinione di Whisper spenta: Whisper %s su %s", model, device)
        return None
    commands = load_commands(settings.resolve(settings.router.commands_file))
    return CommandRecovery(whisper, matcher, commands, settings.recovery)


def build_barge_in(
    settings: Settings, transcriber: Any, cancel_run: Callable[[], int | None] = lambda: None
) -> BargeIn:
    """The listener used while CLAUDIO speaks: a second Silero VAD (its own state) that
    closes a phrase after a short pause, or every barge_in_max_s of continuous speech."""
    from claudio.app import BargeIn
    from claudio.audio.vad import Endpointer, SileroVad

    vad = SileroVad(
        settings.resolve(settings.models_dir) / "vad" / "silero_vad.onnx",
        settings.audio.sample_rate,
    )
    c = settings.conversation
    vad_settings = settings.vad.model_copy(
        update={
            "threshold": c.barge_in_vad,  # stricter than for a request: the reply is playing
            "min_speech_ms": c.barge_in_min_speech_ms,
            "end_silence_ms": 300,
            "long_end_silence_ms": 0,
            # The voice that started the phrase and BARGE_LEAD_MS before it: the request's
            # 800 ms were mostly the reply's echo, and filled 2/3 of every slice (30/10).
            "pre_roll_ms": c.barge_in_min_speech_ms + BARGE_LEAD_MS,
            # barge_in_max_s of voice in a slice: what came before the voice does not count.
            "max_utterance_s": c.barge_in_max_s + BARGE_LEAD_MS / 1000,
        }
    )
    return BargeIn(
        Endpointer(vad, vad_settings, settings.audio.sample_rate),
        lambda audio: transcriber.transcribe(audio, quick=True),
        mode=c.barge_in_mode,
        min_dbfs=c.barge_in_min_dbfs,
        answer_over_echo_db=c.answer_over_echo_db,
        answer_over_echo_pairs=tuple(c.answer_over_echo_pairs),
        cancelled_pairs=tuple(settings.echo.measured_pairs),
        cancel_run=cancel_run,
        duck_volume=c.duck_volume,
        duck_volume_by_pair=tuple(c.duck_volume_by_pair),
        echo_level_by_pair=tuple(c.echo_level_by_pair),
        cancelled_echo_level_by_pair=tuple(settings.echo.echo_level_by_pair),
        cancelled_tail_level_by_pair=tuple(settings.echo.tail_level_by_pair),
        echo_level_margin_db=c.echo_level_margin_db,
        needs_name=c.barge_in_needs_name,
        echo_similarity=c.echo_similarity,
        resume_s=c.resume_s,
        rest_s=settings.claude.history_reset_s,
        resume_min_chars=c.resume_min_chars,
    )


def build_room(settings: Settings) -> Endpointer | None:
    """What closes the phrases said at rest: a Silero VAD of its own (it has a state) and the
    pauses of a request. None: only the wake word models wake CLAUDIO."""
    if not settings.wakeword.name_anywhere:
        return None
    from claudio.assistant.kinds import REST_MAX_S
    from claudio.audio.vad import Endpointer, SileroVad

    rate = settings.audio.sample_rate
    vad = SileroVad(settings.resolve(settings.models_dir) / "vad" / "silero_vad.onnx", rate)
    return Endpointer(vad, settings.vad.model_copy(update={"max_utterance_s": REST_MAX_S}), rate)


def build_voice_meter(settings: Settings, vad: SileroVad) -> VoiceMeter:
    """At the endpointer's "not silence" level: a name clipped by the headset's gate stays
    above [vad] threshold for 64 ms only (30/10: 128 ms or more here, clicks and the gate 0)."""
    from claudio.audio.vad import VoiceMeter

    threshold = max(settings.vad.threshold - 0.15, 0.01)
    return VoiceMeter(vad, threshold, settings.audio.sample_rate)


def build_assistant(
    settings: Settings,
    *,
    wake: OpenWakeWordDetector,
    vad: SileroVad,
    wake_vad: SileroVad,
    transcriber: WhisperTranscriber,
    responder: LocalResponder,
    speaker: Speaker,
    system: SystemControl,
    level: AutoGain | None = None,
    metrics: MetricsWriter | None = None,
    audio_sink: UtteranceRecorder | None = None,
    rejected_sink: UtteranceRecorder | None = None,
    clock: Callable[[], float] | None = None,
    cancel_run: Callable[[], int | None] = lambda: None,
    room_log: Callable[[str], None] | None = None,
) -> Assistant:
    """The Assistant exactly as production wires it from the settings (run_assistant) and as
    the replay gate does (scripts/replay_gate.py): only what the caller owns is passed in.
    `clock=None` leaves the Assistant its own."""
    from claudio.app import Assistant
    from claudio.audio.vad import Endpointer

    voice_meter = build_voice_meter(settings, wake_vad)
    room = build_room(settings)
    transcriber.voice_meter = voice_meter
    return Assistant(
        wake=wake,
        endpointer=Endpointer(vad, settings.vad, settings.audio.sample_rate),
        transcriber=transcriber,
        responder=responder,
        speaker=speaker,
        metrics=metrics,
        audio_sink=audio_sink,
        level=level,
        system=system,
        second_chance=(transcriber.hear_name if settings.wakeword.second_chance else None),
        conversation_s=settings.conversation.window_s,
        barge_in=(
            build_barge_in(settings, transcriber, cancel_run)
            if settings.conversation.barge_in
            else None
        ),
        verify_wake=settings.wakeword.verify,
        closed_list=(
            (lambda audio: transcriber.candidates(audio)) if settings.stt.closed_list else None
        ),
        closed_list_max_words=settings.stt.closed_list_max_words,
        claude_min_words=settings.claude.conversation_min_words if responder.fallback else None,
        only_addressed=settings.conversation.only_addressed,
        noise=settings.noise,
        confirm_below=settings.wakeword.confirm_below,
        always_confirm=wake.confirmed,
        name_fit_texts=tuple(settings.wakeword.name_fit_texts),
        name_fit=wake.name_fit,
        unclear_min=settings.wakeword.unclear_min,
        stt_segments=lambda: transcriber.last_segments,
        unsure_logprob=settings.stt.unsure_logprob if responder.fallback else None,
        alternatives=settings.stt.alternatives if settings.stt.closed_list else 0,
        on_heard=responder.heard,
        continue_s=settings.vad.continue_s,
        echo_tail_ms=settings.conversation.echo_tail_ms,
        answer_echo_tail_ms=settings.conversation.answer_echo_tail_ms,
        answer_echo_tail_by_output=settings.conversation.answer_echo_tail_by_output,
        guess=responder.guess if responder.fallback_guess else None,
        command_recovery=build_recovery(settings, transcriber, responder.matcher),
        voice_meter=voice_meter,
        wake_min_voice_ms=settings.wakeword.min_voice_ms,
        free_min_voice_ms=settings.wakeword.free_min_voice_ms,
        rejected_sink=rejected_sink,
        input_gain_db=settings.audio.input_gain_db,
        room=room,
        hear_at_rest=transcriber.hear_at_rest if room is not None else None,
        room_log=room_log,
        errors_dir=settings.resolve(Path("samples") / "errori"),
        light_off=getattr(transcriber, "device", "cpu") == "cuda",
        **({} if clock is None else {"clock": clock}),
    )


WASAPI_SUFFIX = "(Windows WASAPI)"  # how describe_device() ends for a WASAPI output
ECHO_STATS_EVERY_S = 600.0  # the line with the canceller's CPU time, in the main thread


class TapeProbes(NamedTuple):
    """What the tape asks the running assistant, each a plain function."""

    speaking: Callable[[], bool]
    off: Callable[[], bool]
    gain_db: Callable[[], float]
    microphone: Callable[[], str]
    output: Callable[[], str]


def tape_probes(late: dict[str, Any], system: Any, player: Any) -> TapeProbes:
    """Wires the tape to objects that exist only later (`late`: assistant and capture)."""

    def speaking() -> bool:
        from claudio.app import State

        assistant = late.get("assistant")
        return assistant is not None and assistant.state == State.SPEAKING

    return TapeProbes(
        speaking,
        lambda: system.off,
        lambda: 20 * math.log10(late["capture"].gain),
        lambda: late["capture"].microphone,
        lambda: player.output_name,
    )


def build_tape(settings: Settings, enabled: bool, probes: TapeProbes | None) -> TapeRecorder | None:
    """The tape in a new folder under samples/nastro, only when `--nastro` asked for it."""
    if not enabled or probes is None:
        return None
    from claudio.audio.tape import TapeRecorder

    folder = settings.resolve(Path("samples") / "nastro") / time.strftime("%Y-%m-%d_%H-%M-%S")
    log.warning("Nastro acceso: registro il microfono e l'audio del PC in %s", folder)
    echo = settings.echo
    return TapeRecorder(
        folder,
        settings.audio.sample_rate,
        probes.speaking,
        probes.off,
        gain_db=probes.gain_db,
        settings={
            "cancel": echo.cancel,
            "raw_microphones": list(echo.raw_microphones),
            "no_echo_outputs": list(echo.no_echo_outputs),
            "reference_delay_ms": echo.reference_delay_ms,
        },
        microphone=probes.microphone,
        output=probes.output,
    )


def build_capture(settings: Settings, canceller: EchoCanceller | None) -> AudioCapture:
    from claudio.audio.capture import AudioCapture
    from claudio.audio.devices import MicrophoneForOutput, WindowsDefaultOutput

    return AudioCapture(
        settings.audio.sample_rate,
        settings.audio.block_size,
        settings.audio.input_device,
        gain_db=settings.audio.input_gain_db,
        windows_default=MicrophoneForOutput(settings.audio.microphone_by_output),
        windows_output=WindowsDefaultOutput(),
        raw_names=settings.echo.raw_microphones if settings.echo.cancel else (),
        canceller=canceller,
    )


def build_echo(
    settings: Settings,
    output_name: Callable[[], str],
    tape: Callable[[np.ndarray, np.ndarray], None] | None = None,
) -> tuple[LoopbackReference | None, EchoCanceller | None]:
    """The loopback reference (started) and the echo canceller; (None, None) with the
    cancellation off and no tape. `output_name` gives the output Claudio speaks on, empty until
    the player has opened one: the loopback follows it by its exact Windows name. With a `tape`
    the loopback opens anyway and the canceller, if `cancel` is off, only passes the blocks
    through (the tape still sees them)."""
    if not settings.echo.cancel and tape is None:
        return None, None
    from claudio.audio import loopback
    from claudio.audio.devices import device_name, has_name
    from claudio.audio.echo_cancel import EchoCanceller

    def endpoint() -> str | None:
        described = output_name()  # read once: the player may open an output in between
        if not described:
            return None
        if not described.endswith(WASAPI_SUFFIX):  # e.g. MME's fallback: not an endpoint's name
            return ""  # Windows' default output
        return device_name(described)

    reference = loopback.LoopbackReference(
        endpoint=endpoint,
        sample_rate=settings.audio.sample_rate,
    )
    reference.start()
    try:
        canceller = EchoCanceller(
            reference.take,
            settings.audio.sample_rate,
            settings.audio.block_size,
            settings.echo.reference_delay_ms,
            enabled=settings.echo.cancel,
            tap=tape,
            reference_generation=lambda: reference.opens,
            no_echo=lambda: has_name(output_name(), settings.echo.no_echo_outputs),
        )
    except BaseException:  # e.g. a block size AEC3 cannot take: the loopback thread must stop
        reference.close()
        raise
    canceller.prepare()  # livekit and the first AEC3 load here, not in the microphone callback
    return reference, canceller


def log_echo_stats(
    canceller: EchoCanceller | None, reference: LoopbackReference | None = None
) -> None:
    """One line with the canceller's CPU time per 80 ms block and the reference's resyncs;
    nothing before any block."""
    stats = canceller.stats() if canceller is not None else None
    if stats is not None:
        log.info(
            "Cancellazione dell'eco: CPU mediana %.2f ms, p95 %.2f ms ogni 80 ms, "
            "salti del riferimento %d, pause del loopback %d",
            stats.median_ms,
            stats.p95_ms,
            reference.jumps if reference is not None else 0,
            reference.pauses if reference is not None else 0,
        )


async def echo_stats_every(
    canceller: EchoCanceller,
    reference: LoopbackReference | None,
    seconds: float = ECHO_STATS_EVERY_S,
) -> None:
    while True:
        await asyncio.sleep(seconds)
        log_echo_stats(canceller, reference)


async def run_assistant(
    settings: Settings,
    session: Path,
    chat_window: ChatWindow | None = None,
    tape_on: bool = False,
    calls: Calls | None = None,
) -> None:
    # The tape and the loopback are born early in _run_assistant and registered here: whatever
    # fails after that, they close (the tape first: the loopback feeds it), once.
    with contextlib.ExitStack() as cleanup:
        await _run_assistant(settings, session, chat_window, tape_on, calls, cleanup)


async def _run_assistant(
    settings: Settings,
    session: Path,
    chat_window: ChatWindow | None,
    tape_on: bool,
    calls: Calls | None,
    cleanup: contextlib.ExitStack,
) -> None:
    from claudio import bundle
    from claudio.audio.devices import resolve_device
    from claudio.audio.level import AutoGain
    from claudio.audio.recorder import UtteranceRecorder
    from claudio.audio.vad import SileroVad
    from claudio.chat.store import ChatStore
    from claudio.metrics import MetricsWriter
    from claudio.router.actions import ActionContext
    from claudio.session_log import REST_LOG, ConversationLog, RestLog, purge_old_logs
    from claudio.stt.transcriber import WhisperTranscriber
    from claudio.supervisor import close_marker
    from claudio.system import SHUTDOWN, SystemControl
    from claudio.tray import start_tray
    from claudio.wakeword.detector import OpenWakeWordDetector

    models = settings.resolve(settings.models_dir)
    t0 = time.perf_counter()
    # The Qwen3-TTS worker is a process of its own. With engine "jack" it starts here and loads
    # (8-30 s) while everything else does; with ElevenLabs on demand it starts only below,
    # after the probe, if the online voice fails. Either way Claudio listens without waiting
    # for it (a reply meanwhile waits jack_first_wait_s from its start, or not at all when a
    # game fills the card).
    jack = make_jack(settings, session) if settings.tts.jack_in_chain else None
    jack_error: list[Exception | None] = []
    on_demand = jack_on_demand(settings)
    gpu_busy = (
        start_jack(jack, settings, jack_error) if jack is not None and not on_demand else False
    )
    system = SystemControl()
    # Before the tray, which can close CLAUDIO while it loads: the supervisor must know.
    system.subscribe(close_marker(settings.resolve(settings.logs_dir)))
    data = settings.resolve(settings.data_dir)
    look = load_style(data / STYLE_FILE, settings.presence)
    presence = start_presence(look)  # "Mi sto avviando…" on the screen
    wide, photo = None, None
    if presence is not None:
        cleanup.callback(presence.close)
        photo = presence.photo
        if chat_window is not None:
            chat_window = wide = wide_bar(presence, chat_window, look, data)
            cleanup.callback(wide.stop)
            photo = wide.photo
    tray = start_tray(settings.startup.tray, system, chat_window, presence)  # blue while loading
    if calls is not None:
        loop = asyncio.get_running_loop()  # busy until the models are there: a click waits
        calls.start(lambda: loop.call_soon_threadsafe(answer_click, system, chat_window))
        # Told to close, he is no longer there: a click starts a new one.
        system.subscribe(lambda what: calls.close() if what == SHUTDOWN else None)
    tracker = build_tracker(settings)  # SQLite: opened on the thread that uses it
    library = data / "bundle"
    if bundle.use(library):
        log.info("Libreria di Claude: da un file solo")
    loaded = loading_trace(session / "loading.txt")(load_all)(
        {
            "whisper": lambda: WhisperTranscriber(settings.stt, models / "whisper"),
            "wake word": after_preload(
                lambda: (
                    SileroVad(models / "vad" / "silero_vad.onnx", settings.audio.sample_rate),
                    OpenWakeWordDetector(
                        settings.wakeword, models / "wakeword", settings.audio.block_size
                    ),
                )
            ),
            "voce": after_preload(lambda: build_speaker(settings, jack, start_player=False)),
            "claude": lambda: build_responder(
                settings,
                ActionContext.real(),
                system,
                chat_window,
                tracker,
                presence=presence,
                photo=photo,
            ),
        },
        parallel=settings.startup.parallel,
    )
    transcriber: WhisperTranscriber = loaded["whisper"]
    if settings.stt.vocabulary:
        transcriber.vocabulary = build_vocabulary(settings).text
    vad, wake = loaded["wake word"]
    speaker: StreamingSpeaker = loaded["voce"]
    if jack is not None and on_demand:
        if jack_needed_now(speaker.synth):
            log.info("Voce online non disponibile all'avvio: carico Qwen3-TTS")
            gpu_busy = start_jack(jack, settings, jack_error)
        else:
            log.info("Qwen3-TTS su richiesta: non lo carico finché ElevenLabs risponde")
    responder: LocalResponder = loaded["claude"]
    speaker.player.start_when_there()
    log.info(
        "STT: %s su %s",
        transcriber.model_name,
        transcriber.device.upper(),
    )
    resolve_device(settings.audio.input_device, "input")  # fail fast on a wrong name
    late: dict[str, Any] = {}  # the assistant and the capture exist only after the canceller
    tape = build_tape(settings, tape_on, tape_probes(late, system, speaker.player))
    try:
        reference, canceller = build_echo(
            settings, lambda: speaker.player.output_name, tape.write if tape else None
        )
    except BaseException:  # build_echo closes its own loopback; the tape is ours
        if tape is not None:
            tape.close()
        raise
    if reference is not None:
        cleanup.callback(reference.close)
    if tape is not None:
        cleanup.callback(tape.close)  # last in, first out: the tape closes before the loopback
    capture = build_capture(settings, canceller)
    late["capture"] = capture
    level = (
        AutoGain(
            settings.audio.input_gain_db,
            capture.set_gain_db,
            settings.resolve(settings.data_dir) / "audio_level.json",
            settings.audio.input_device,
        )
        if settings.audio.auto_gain
        else None
    )
    if level is not None:
        capture.on_device = level.use  # every microphone keeps its own gain

    logs = settings.resolve(settings.logs_dir)
    chat = ChatStore(settings.resolve(settings.data_dir) / CHAT_DB, session.name)
    if purged := chat.purge_older_than(settings.logging.retention_days):
        log.info(
            "Chat: %d messaggi più vecchi di %d giorni eliminati",
            purged,
            settings.logging.retention_days,
        )
    kept = settings.logging
    if purged := purge_old_logs(logs, kept.retention_days, session, rest_days=kept.rest_days):
        log.info(
            "Log: %d file più vecchi di %d giorni eliminati",
            purged,
            settings.logging.retention_days,
        )
    recorder = (
        UtteranceRecorder(logs / "audio", settings.logging.keep_audio, settings.audio.sample_rate)
        if settings.logging.save_audio
        else None
    )
    rejected = (
        UtteranceRecorder(
            logs / "audio" / "rejected", settings.logging.keep_rejected, settings.audio.sample_rate
        )
        if settings.logging.save_audio and settings.logging.keep_rejected
        else None
    )
    wake_vad = SileroVad(models / "vad" / "silero_vad.onnx", settings.audio.sample_rate)
    assistant = build_assistant(
        settings,
        wake=wake,
        vad=vad,
        wake_vad=wake_vad,
        transcriber=transcriber,
        responder=responder,
        speaker=speaker,
        system=system,
        level=level,
        metrics=MetricsWriter(
            logs / "metrics.jsonl", ConversationLog(session), chat, gpu=GpuSampler()
        ),
        audio_sink=recorder,
        rejected_sink=rejected,
        cancel_run=lambda: None if canceller is None else canceller.run,
        room_log=RestLog(logs / REST_LOG, kept.rest_days).add,
    )
    late["assistant"] = assistant
    if presence is not None:
        if wide is not None:
            wide.waiting = lambda: responder.needs_voice
        follow(presence, assistant, system, speaker, wide, lambda: responder.yes_with_name)
    if tray is not None:
        tray.set_ready()
    log.info(
        'Modelli caricati in %.1f s. Di\' "%s" per iniziare (Ctrl+C per uscire).',
        time.perf_counter() - t0,
        '" o "'.join(wake.names),
    )
    inbox = (
        asyncio.create_task(serve_inbox(assistant, chat, settings)) if settings.chat.typed else None
    )
    from claudio.tts.elevenlabs import ElevenLabsSynth

    if isinstance(speaker.synth, ElevenLabsSynth):
        speaker.synth.notify = announcer(assistant, asyncio.get_running_loop())
    ready = asyncio.create_task(
        announce_ready(
            assistant,
            settings,
            jack,
            jack_error,
            transcriber.device,
            t0,
            gpu_busy,
            online_ok=online_voice_ok(speaker.synth),
            credit_notice=startup_credit_notice(speaker.synth),
            tape_on=tape is not None,
        )
    )
    bundle.make_later(library)
    if sys.platform == "win32":  # Windows' own effects on every microphone the capture opens
        from claudio.audio.effects import EffectsGuard

        effects = EffectsGuard(
            announce_after(ready, assistant),
            settings.resolve(settings.data_dir) / "microphone_effects.json",
        )
        capture.on_device_name = effects.check
    capture.may_switch = free_to_switch(assistant)
    capture.may_rescan = free_to_rescan(assistant)
    capture.on_switch = switch_notice(
        announce_after(ready, assistant), system, settings.audio.microphone_names
    )
    stats_task = (
        asyncio.create_task(echo_stats_every(canceller, reference))
        if canceller is not None
        else None
    )
    run = asyncio.create_task(assistant.run(capture.frames()))
    closer = asyncio.create_task(close_when_idle(assistant, system, run))
    try:
        await run
    except asyncio.CancelledError:
        task = asyncio.current_task()
        if task is not None and task.cancelling():  # Ctrl+C: not close_when_idle's doing
            raise
    finally:
        closer.cancel()
        ready.cancel()
        if inbox is not None:
            inbox.cancel()
        if stats_task is not None:
            stats_task.cancel()
        log_echo_stats(canceller, reference)
        if canceller is not None:
            canceller.close()  # the loopback closing under it is no news for the log
        speaker.player.close()
        if chat_window is not None:
            chat_window.close()  # "chiuditi" or Ctrl+C: the window goes with Claudio


def answer_click(system: SystemControl, chat_window: ChatWindow | None) -> None:
    """His icon was clicked while he is there: on again if he was off, and the conversation, that
    a second click closes."""
    from claudio.system import ON

    woken = system.apply(ON)
    if chat_window is not None:
        chat_window.click(only_open=woken)


async def close_when_idle(assistant: Any, system: SystemControl, run: asyncio.Task[None]) -> None:
    """ "Chiuditi" or the tray menu end the run at the next microphone frame. With no
    microphone (unplugged, switched off) no frame comes: the run is cancelled instead, once
    CLAUDIO is idle and a frame had CLOSE_GRACE_S to end it."""
    from claudio.app import State

    while not (system.stopping and assistant.state is State.IDLE):
        await asyncio.sleep(CLOSE_POLL_S)
    await asyncio.sleep(CLOSE_GRACE_S)
    if not run.done():
        log.info("Nessun audio dal microfono: chiudo senza aspettarlo")
        run.cancel()


async def announce_ready(
    assistant: Any,
    settings: Settings,
    jack: JackSynth | None,
    jack_error: list[Exception | None],
    stt_device: str,
    t0: float,
    gpu_busy: bool = False,
    online_ok: bool = True,
    credit_notice: str | None = None,
    tape_on: bool = False,
) -> None:
    """Once the Qwen3-TTS worker has loaded too (or failed), say so: the notices of a degraded start
    and a short "ready", in the Qwen3-TTS voice when it is there. Claudio already listens."""
    if jack is not None:
        await asyncio.to_thread(jack.wait_started)
    jack_running = jack is not None and not (jack_error and jack_error[0])
    if jack is not None and not jack_running:
        log.warning(
            "Qwen3-TTS non disponibile (%s): uso %s", jack_error[0], type(jack.fallback).__name__
        )
    log.info("Avvio completo in %.1f s", time.perf_counter() - t0)
    notices = startup_notices(
        settings, jack_running, stt_device, gpu_busy, online_ok, credit_notice, tape_on
    )
    for notice in notices:
        log.warning("Avviso a voce: %s", notice)
    if settings.startup.announce_ready:
        notices.append("Sono pronto.")
    if notices:
        await assistant.announce(" ".join(notices))


async def serve_inbox(assistant: Any, chat: Any, settings: Settings) -> None:
    """Answer what is written in the chat window (`claudio --ui`), one message at a time."""
    while True:
        try:
            pending = await asyncio.to_thread(chat.take_pending, settings.chat.max_age_s)
            for _, text in pending:
                await assistant.handle_typed(text, speak=settings.chat.speak_typed)
        except Exception:  # a locked or broken database: try again at the next poll
            log.exception("Messaggi della finestra non letti")
        await asyncio.sleep(settings.chat.poll_s)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="claudio", description="Assistente vocale CLAUDIO")
    parser.add_argument("--config", type=Path, help="file TOML (default config/claudio.toml)")
    parser.add_argument("--text", help="salta microfono e STT: rispondi a questa frase")
    parser.add_argument(
        "--check", action="store_true", help="verifica configurazione, comandi e modelli, poi esci"
    )
    parser.add_argument("--ui", action="store_true", help="apri la finestra con le conversazioni")
    parser.add_argument(
        "--nastro",
        action="store_true",
        help="registra microfono e audio del PC per la prova (al massimo 60 minuti)",
    )
    parser.add_argument("--version", action="version", version=f"CLAUDIO {__version__}")
    args = parser.parse_args(argv)

    try:
        settings = load_settings(args.config)
    except ConfigError as exc:
        print(f"Errore di configurazione: {exc}", file=sys.stderr)
        return 2
    logs_dir = settings.resolve(settings.logs_dir)
    log_name = "chat-window.log.jsonl" if args.ui else "claudio.log.jsonl"
    # Before setup_logging: Windows will not replace a file our own handler holds open.
    # Only the real run and the chat window: `--check` and `--text` often start while Claudio is on.
    trimmed = 0
    if args.ui or not (args.check or args.text):
        trimmed = drop_old_lines(
            logs_dir / log_name, time.time() - settings.logging.retention_days * 86400
        )
    setup_logging(logs_dir, settings.logging.level, log_name)
    if trimmed:
        log.info(
            "Log: %d righe più vecchie di %d giorni tolte da %s",
            trimmed,
            settings.logging.retention_days,
            log_name,
        )
    if args.ui:
        from claudio.chat.window import open_window

        data = settings.resolve(settings.data_dir)
        open_window(data / CHAT_DB, load_style(data / STYLE_FILE, settings.presence).color)
        return 0
    session = None
    instance = calls = None
    if not args.check and not args.text:
        from claudio.session_log import start_session
        from claudio.single_instance import EXIT_ALREADY_RUNNING, Calls, SingleInstance

        instance = SingleInstance()  # one CLAUDIO per microphone: login task, a terminal...
        if not instance.acquire():
            log.warning("CLAUDIO è già acceso: questa copia si chiude")
            return EXIT_ALREADY_RUNNING
        calls = Calls()
        session = start_session(settings.resolve(settings.logs_dir), settings.logging.keep_sessions)
        enable_crash_log(logs_dir)
    log.info("CLAUDIO %s", __version__)
    if session is not None:
        log.info("Sessione salvata in %s", session)

    try:
        if args.check:
            from claudio.checks import run_checks

            return 0 if run_checks(settings) else 1
        if args.text:
            asyncio.run(run_text(settings, args.text))
        else:
            from claudio.chat.launcher import ChatLauncher, window_command

            assert session is not None
            chat_window = ChatLauncher(window_command(args.config))
            asyncio.run(run_assistant(settings, session, chat_window, args.nastro, calls))
    except KeyboardInterrupt:
        log.info("Chiusura richiesta: arrivederci")
    except (FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        return 1
    except Exception:  # pythonw has no console: without this the reason would be lost
        log.exception("CLAUDIO si è fermato per un errore")
        return 1
    finally:
        if calls is not None:
            calls.close()
        if instance is not None:
            instance.release()
            # Who is still running as Python ends: a native library busy in one of them is
            # the first suspect of a crash at exit (logs/crash.log).
            alive = [t for t in threading.enumerate() if t is not threading.main_thread()]
            log.info(
                "Uscita: thread ancora vivi: %s",
                ", ".join(f"{t.name}{' (daemon)' if t.daemon else ''}" for t in alive) or "nessuno",
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
