"""Settings loaded from config/claudio.toml, overridable by environment and .env."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    SettingsError,
    TomlConfigSettingsSource,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "claudio.toml"


class ConfigError(Exception):
    """Configuration file missing or invalid, with a readable message."""


def _echo_levels(
    value: list[tuple[str, str, float]], info: ValidationInfo
) -> list[tuple[str, str, float]]:
    if any(not mic.strip() or not out.strip() for mic, out, _ in value):
        raise ValueError(f"{info.field_name}: un nome vuoto varrebbe per ogni microfono o uscita")
    if any(not -60 <= level <= 0 for _, _, level in value):
        raise ValueError(f"{info.field_name}: il livello va da -60 a 0 dBFS")
    return value


# [microphone part, output part, dBFS before the gain]
EchoLevels = Annotated[list[tuple[str, str, float]], AfterValidator(_echo_levels)]


class AudioSettings(BaseModel):
    input_device: str | int = ""
    output_device: str | int = ""
    sample_rate: Literal[16000] = 16000
    block_ms: int = Field(default=80, gt=0, multiple_of=10)
    output_sample_rate: int = Field(default=24000, gt=0)
    beep_volume: float = Field(default=0.25, ge=0, le=1)
    input_gain_db: float = Field(
        default=0.0, ge=0, le=30
    )  # digital boost (the start, with auto_gain)
    auto_gain: bool = True  # Claudio adjusts input_gain_db itself after every request
    # How a switch of microphone made on his own is said ("Passo alle cuffie."): part of the
    # microphone's Windows name = the words after "Passo". The first key found in the name (any
    # case, in this order) wins; a microphone with none is "al microfono" and its name.
    microphone_names: dict[str, str] = Field(
        default_factory=lambda: {"C270": "alla webcam", "Wireless Stereo Headset": "alle cuffie"}
    )

    # With input_device "" or "auto": the microphone that goes with the output Windows is using,
    # {part of the output's name = part of the microphone's}, any case; the first output found
    # wins. An output with none, or a microphone not connected: Windows' microphone.
    microphone_by_output: dict[str, str] = Field(default_factory=dict)

    @field_validator("microphone_by_output")
    @classmethod
    def _microphone_by_output(cls, value: dict[str, str]) -> dict[str, str]:
        if any(not name.strip() for pair in value.items() for name in pair):
            raise ValueError(
                "microphone_by_output: un nome vuoto varrebbe per ogni uscita o microfono"
            )
        return value

    @field_validator("microphone_names")
    @classmethod
    def _microphone_names(cls, value: dict[str, str]) -> dict[str, str]:
        if any(not name.strip() for name in value):
            raise ValueError("microphone_names: un nome vuoto varrebbe per ogni microfono")
        return value

    @property
    def block_size(self) -> int:
        return self.sample_rate * self.block_ms // 1000


class WakeWordModel(BaseModel):
    name: str
    threshold: float = Field(default=0.5, gt=0, lt=1)
    # Every detection of this model is checked by Whisper first (the name must be heard): for
    # a model that fires often on noise, like "claudio" alone. No near misses are logged.
    confirm: bool = False
    # The check wakes on the forced score of the name when Whisper wrote something else
    # ("Grazie." for a lone "Claudio."): the best mean log-probability of the name texts (stt/
    # recovery.Fit.mean) must reach this. None = this model never wakes on it.
    name_fit_min: float | None = None
    # The model's own score must reach this too, for the forced score to count.
    name_fit_score_min: float = Field(default=0.0, ge=0, le=1)


class WakeWordSettings(BaseModel):
    # Any of these wakes CLAUDIO; each has its own threshold.
    models: list[WakeWordModel] = Field(
        default_factory=lambda: [WakeWordModel(name="hey_jarvis")], min_length=1
    )
    # A peak between this and the threshold is a missed wake word: it is logged and, with
    # second_chance, Whisper listens to the last 2.5 s and wakes CLAUDIO if it hears the name.
    near_miss_floor: float = Field(default=0.15, gt=0, lt=1)
    # The texts the forced score of the name is asked for (the best of them counts).
    name_fit_texts: list[str] = Field(
        default_factory=lambda: ["Claudio.", "Ehi Claudio.", "Ehi, Claudio."]
    )
    # A wake scoring below this is confirmed by Whisper first (the second chance, ~130 ms with
    # turbo, more with large-v3):
    # a weak detection on Claudio's own voice or the TV stays silent. 0 = off.
    confirm_below: float = Field(default=0.45, ge=0, lt=1)
    second_chance: bool = True
    # At rest every phrase in the room goes through Whisper, on the graphics card only, and the
    # word "claudio" anywhere in it wakes CLAUDIO: the models hear it only at the start.
    name_anywhere: bool = True
    # After a wake, keep the request only if Whisper heard the name at the start or it is a
    # local command: "Hey, ciao, come stai?" wakes the model but ends in silence.
    verify: bool = True
    # A "claudio" (confirm) detection at least this strong that Whisper hears as nothing or
    # "Grazie." (its guess on a lone word) still wakes, and the request is verified: it needs
    # the name or a local command. 1 = off.
    unclear_min: float = Field(default=0.6, gt=0, le=1)
    # While off ("spegniti") every model must score at least this: each call brings Whisper back
    # to the graphics card. 0 = the usual thresholds.
    off_threshold: float = Field(default=0.6, ge=0, lt=1)
    # A second chance needs this much voice (Silero, in the audio it hears) before Whisper
    # listens: a click, a key or the headset's gate opening is rejected for free. 0 = off.
    # 30/10: every name Whisper heard had 128 ms or more, the misfires on silence 0.
    min_voice_ms: int = Field(default=96, ge=0, le=2500)
    # A clear detection (score from confirm_below) with less voice than this still goes through
    # Whisper's check, like a weak one: a brief click or noise is not a wake. 0 = off.
    free_min_voice_ms: int = Field(default=0, ge=0, le=2500)


class VadSettings(BaseModel):
    threshold: float = Field(default=0.4, gt=0, lt=1)
    min_speech_ms: int = Field(default=64, ge=0)
    end_silence_ms: int = Field(default=400, gt=0)
    pre_roll_ms: int = Field(default=800, ge=0)
    no_speech_timeout_s: float = Field(default=4.0, gt=0)
    max_utterance_s: float = Field(default=29.9, gt=0)
    # A longer phrase (a question for Claude) gets a longer pause before it is closed: people
    # stop to think mid-sentence. 0 = always end_silence_ms.
    long_end_silence_ms: int = Field(default=800, ge=0)
    long_after_s: float = Field(default=1.5, ge=0)  # speech after which the longer pause applies
    # A phrase left halfway ("apri Chrome e cerca...", Whisper's "...") waits this long for
    # the rest before it is answered. 0 = off.
    continue_s: float = Field(default=2.0, ge=0, le=10)


class SttSettings(BaseModel):
    model: str = "large-v3"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    compute_type: str = "float16"
    fallback_model: str = "small"
    fallback_compute_type: str = "int8"
    # A request no command understands: Whisper proposes 5 transcriptions and the first known
    # command wins (one more Whisper pass, only on requests not understood).
    closed_list: bool = True
    closed_list_max_words: int = Field(default=5, ge=0)  # longer requests skip it (0 = no limit)
    # A request for Claude that Whisper was unsure of (a segment's avg_logprob below this) goes
    # with a note and up to `alternatives` other transcriptions from Whisper's n-best (one more
    # pass, ~0.2 s, only on these requests; reused when the closed list already ran), so
    # Claude can work out what the user said. 0 alternatives: only the note.
    unsure_logprob: float = Field(default=-0.2, le=0)
    alternatives: int = Field(default=2, ge=0, le=4)
    beam_size: int = Field(default=1, ge=1)
    initial_prompt: str = ""  # Whisper's prompt, read as the words said just before
    answer_prompt: str = ""  # in its place while a question waits; "": initial_prompt
    # The names on the PC in Whisper's prompt (stt/vocabulary.py): the most recent folders of
    # Desktop and Documents and the programs of the Desktop and Start menu, so "Tesi" is not
    # written "desi". vocabulary_words: the user's own names, always first.
    vocabulary: bool = True
    vocabulary_words: list[str] = Field(default_factory=list)
    vocabulary_folders: int = Field(default=25, ge=0, le=60)
    vocabulary_programs: int = Field(default=12, ge=0, le=40)
    vocabulary_windows: int = Field(default=8, ge=0, le=20)
    no_speech_threshold: float = Field(default=0.6, ge=0, le=1)
    # A text of 5 words or more said faster than this was invented by Whisper (0 = off).
    max_words_per_s: float = Field(default=10.0, ge=0)
    cpu_threads: int = Field(default=4, ge=1)


class TtsSettings(BaseModel):
    engine: Literal["kokoro", "piper", "jack", "elevenlabs"] = "kokoro"
    kokoro_voice: str = "im_nicola"
    voice: str = "it_IT-paola-medium"  # Piper: engine "piper", and the fallback
    length_scale: float = Field(default=1.0, gt=0)
    noise_scale: float | None = Field(default=None, ge=0)  # None = the voice's own default
    noise_w_scale: float | None = Field(default=None, ge=0)
    use_cuda: bool = False
    # Engine "jack": a worker process with its own venv; paths are relative to models_dir.
    jack_python: Path = Path("voices/jack/worker/env/Scripts/python.exe")
    jack_checkpoint: Path = Path("voices/jack/ft/1.7B-calmo/checkpoint-epoch-7")  # 29/10
    jack_rvc_model: Path = Path("voices/jack/rvc/Applio/logs/jack/jack_100e_2800s.pth")
    jack_applio: Path = Path("voices/jack/rvc/Applio")
    jack_startup_timeout_s: float = Field(default=90.0, gt=0)
    jack_sentence_timeout_s: float = Field(default=15.0, gt=0)
    # Claudio listens while the Qwen3-TTS worker is still loading: a reply in that time waits for
    # Qwen3-TTS until this long after the worker started (Claudio's own loading counts too),
    # then the fallback voice speaks it (0 = fallback at once).
    jack_first_wait_s: float = Field(default=30.0, ge=0)
    # Free graphics memory needed to load Qwen3-TTS (alone, with Whisper already loaded: 6132 MiB
    # measured). With less (a game holding the card) replies do not wait for Qwen3-TTS and it is
    # not loaded on demand: the fallback voice speaks. 0 = never check.
    jack_min_free_vram_mb: int = Field(default=6000, ge=0)
    # The Qwen3-TTS worker loads on first need instead of at start (only with engine "elevenlabs"),
    # and ElevenLabs closes it after this many seconds without audio once the online voice
    # works (0 = never close; only with jack_on_demand). The real values are in claudio.toml;
    # here both are off.
    jack_on_demand: bool = False
    jack_idle_close_s: float = Field(default=0.0, ge=0)
    # The local voice's pace: < 1 slower (0.9 = 10% slower, 23/10); the pitch stays the same. With
    # RVC the audio is resampled before it and RVC raises the pitch back; without RVC
    # ("none") a time stretch (WSOLA) changes the pace only.
    jack_speed: float = Field(default=1.0, ge=0.7, le=1.3)  # 28/10: no slowing
    # Qwen3-TTS says a reply's sentences together, up to this many characters per piece: one
    # generation keeps one voice, sentence by sentence the tone drifts (28/10; measured
    # on long paragraphs: same-voice score 0.69 vs 0.63). Long replies start a little later.
    # A piece much longer than 12 s loses the voice's tone (29/10),
    # so a longer reply goes out in several pieces. 220 chars came out at 13-13.5 s (30/10);
    # A/B on 8 long replies, 170 vs 220: pieces over 12 s 1 vs 3, loudness drift inside a
    # piece 1.8 vs 2.5 dB, same Whisper WER, a third more pieces (the user chose 170, 31/10).
    # 0 = sentence by sentence.
    jack_group_chars: int = Field(default=170, ge=0, le=2000)
    # A piece takes only the text already written by Claude: the first one leaves once it
    # has this many characters (or the reply is over), the rest of the reply follows in one
    # piece while it plays (29/10: end of speech to first sound up to 3.4 s waiting for 220
    # characters).
    jack_group_first_chars: int = Field(default=40, ge=0, le=2000)
    # ...or once Claude's text has stopped for this long, shorter: Claude is running a tool
    # (30/10: "Ci guardo." waited 2.1 s for three calls). 0 = always wait for
    # jack_group_first_chars.
    jack_group_pause_ms: int = Field(default=200, ge=0, le=5000)
    # Qwen3 sampling: lower is steadier (fewer odd stresses), higher is livelier.
    jack_temperature: float = Field(default=0.7, ge=0.1, le=1.5)  # The user's pick by ear, 24/10
    # Every generation draws its own take of the voice, so the timbre changed from one reply to
    # the next (29/10). The same seed before each piece gives the same draws: the
    # voice stays one. -1 = a new draw each time (the old behaviour).
    jack_seed: int = Field(default=7, ge=-1)
    # Nucleus sampling on Qwen3's codes: the rare codes cut off are where the odd, robotic
    # or too high takes come from. 1.0 = off.
    jack_top_p: float = Field(default=0.9, gt=0, le=1.0)
    # How RVC converts Qwen3's voice: "blocks" of 250 ms as it is generated (first
    # audio ~0.3 s, more mangled words), "sentence" whole (clearer, the audio waits for the
    # sentence), "auto" blocks for a reply's first sentence and whole for the next ones,
    # "none" Qwen3 alone: right stress and melody (the user's A/B, 28/10), timbre as the
    # checkpoint makes it.
    jack_rvc: Literal["blocks", "sentence", "auto", "none"] = "none"  # 28/10
    # RVC pitch cleanup against the "robotic at times" tone: the pitch buckets of the
    # streamed first sentence as in training (Applio's realtime path had them ~2 semitones
    # off) and octave errors, jitter and tiny unvoiced holes removed from whole sentences.
    jack_pitch_fix: bool = False  # off until the user's A/B (scripts/jack_variants.py C vs F)
    # Words Qwen3-TTS says wrong, written as it should say them (any case): English words read
    # in English, "PC" merged into "pace". Edit in claudio.toml [tts.jack_words].
    jack_words: dict[str, str] = Field(default_factory=dict)
    # Level guard in the worker: every take is brought to this loudness as it is generated,
    # its peaks limited instead of clipped (30/10: takes from -28 to -9.5 LUFS, jumps of
    # +15.7 dB inside a reply). -24 is the median of that day: Windows' volume stays right
    # (30/10). 0 = off.
    jack_lufs: float = Field(default=-24.0, ge=-40, le=0)
    # Every take is checked before it is played: one too high, too loud or babbling is
    # generated again with the next seed (8 of the 36 takes of 30/10). Pieces after the first
    # are checked whole while the one before plays; the first piece of a reply on its first
    # chunk, and generated again only when that shows it is bad (30/10: accepted).
    jack_take_check: bool = True
    jack_take_retries: int = Field(default=2, ge=0, le=5)
    # ...for the first piece of a reply, which the listener waits for: each costs ~0.8 s
    # (measured 30/10). 0 = the first piece is never held back.
    jack_first_retries: int = Field(default=1, ge=0, le=2)
    # The local voice's usual register, the reference of "too high". Another checkpoint
    # may need its own: scripts/jack_takes.py prints the Hz of the take it keeps for each
    # reply, and the median of the good takes.
    jack_usual_hz: float = Field(default=132.0, gt=50, lt=400)
    # The first piece of a reply may end at a comma once it is this long: the voice starts
    # before the whole first sentence has arrived from Claude (0 = whole sentences only).
    first_clause_chars: int = Field(default=25, ge=0, le=200)
    # Engine "elevenlabs": the online voice; Qwen3-TTS, then Kokoro/Piper, take over when it fails.
    # The key is ELEVENLABS_API_KEY in .env (Settings.elevenlabs_api_key).
    # The voice is a placeholder: everyone puts their own in .env (CLAUDIO_TTS__ELEVEN_VOICE_ID).
    eleven_voice_id: str = Field(default="YourVoiceIdHere", pattern=r"^[A-Za-z0-9]{1,64}$")
    eleven_model: str = Field(default="eleven_v4_turbo", min_length=1)
    # None = the voice's own saved settings; a value is sent as voice_settings.
    eleven_stability: float | None = Field(default=None, ge=0, le=1)
    eleven_similarity: float | None = Field(default=None, ge=0, le=1)
    # Connection and read timeout: past it the reply is spoken by the fallback voice.
    eleven_timeout_s: float = Field(default=3.0, gt=0, le=30)
    # Like jack_group_chars, for this engine (0 = sentence by sentence).
    eleven_group_chars: int = Field(default=0, ge=0, le=2000)

    @property
    def jack_in_chain(self) -> bool:
        """The Qwen3-TTS worker is in the voice chain (as the voice or as ElevenLabs' fallback)."""
        return self.engine in ("jack", "elevenlabs")


UNKNOWN_REPLY = "Questo non lo so ancora fare."
ERROR_REPLY = "Non ci sono riuscito."


class RouterSettings(BaseModel):
    commands_file: Path = Path("config/commands.toml")
    fuzzy_threshold: float = Field(default=85, ge=0, le=100)
    unknown_reply: str = UNKNOWN_REPLY
    error_reply: str = ERROR_REPLY


class StartupSettings(BaseModel):
    # Load Whisper, wake word, voice and Claude at the same time (threads) instead of one
    # after the other. Off = the old sequential start, if a model misbehaves when loaded so.
    parallel: bool = True
    # Say a short "ready" once everything, the Qwen3-TTS voice included, has loaded.
    announce_ready: bool = True
    # The icon in the system tray (tray.py): the state by its color and a menu.
    tray: bool = True


class PresenceSettings(BaseModel):
    """The brain on the desktop and the bar at the top (presence/), in a process of their own."""

    enabled: bool = True
    size: Literal["normal", "small", "hidden"] = "normal"  # of the bar, at startup
    color: Literal["ghiaccio", "plasma", "neon", "smeraldo", "oro", "argento", "rubino"] = (
        "ghiaccio"
    )
    shape: Literal["nucleo", "esagoni"] = "nucleo"  # of the brain
    # Of the wide bar with the conversation: percent of the screen (presence/messages.py, WIDTHS).
    wide: int = Field(default=38, ge=25, le=55)
    high: float = Field(default=56, ge=25, le=88)  # the conversation, of the height: HEIGHTS there
    # The wide bar closes by itself after this long without clicks, keys or requests (0 = never).
    panel_idle_s: float = Field(default=60.0, ge=0)
    # Pictures a second: waiting for his name, and while he listens, thinks or speaks.
    fps_rest: int = Field(default=30, ge=1, le=60)
    fps_active: int = Field(default=30, ge=1, le=60)


class ConversationSettings(BaseModel):
    # The listening session: after a reply CLAUDIO listens this long without the wake word
    # (0 = off). A request starts it again, a line said to others does not.
    window_s: float = Field(default=60.0, ge=0, le=300)
    # Listen while speaking: "basta" / "stop" cuts the reply short (best with headphones).
    barge_in: bool = True
    # Speech over the reply is checked for "basta" every this many seconds of voice; the
    # whole phrase is judged when it ends.
    barge_in_max_s: float = Field(default=1.2, gt=0, le=8)
    # What a voice heard while speaking does: "duck" lowers the reply at once and stops it when
    # Whisper hears real words (back to full volume if it was noise); "stop" stops at once;
    # "confirm" keeps speaking until Whisper hears words. Then what was said is the next request.
    barge_in_mode: Literal["duck", "stop", "confirm"] = "duck"
    # Quieter voices (the TV, the echo) are ignored. Measured before the microphone's gain,
    # which AutoGain moves (30/10: 4.8-12.5 dB in 8 minutes): the user over the reply -22..-31,
    # the reply's echo -47 at most. -42 is the old -30 at the usual +12 dB.
    barge_in_min_dbfs: float = Field(default=-42.0, le=0)
    # A voice over "Confermi?", or in the deaf start of the window for its answer, counts only
    # this many dB over the question's echo measured while it played (before the gain), never
    # under barge_in_min_dbfs. 10: the echo measurement (17/11), see claudio.toml.
    answer_over_echo_db: float = Field(default=10.0, ge=0, le=30)
    # Only on these [microphone, output] pairs (part of each name, any case: the microphone in
    # use, the output the question came out of) the rule above holds: the question's echo was
    # measured with the headset's microphone, on the monitor and on the headset. On any other
    # pair (the webcam with the monitor: [echo] measured_pairs) a voice over the question, or in
    # that deaf start, is left as before the answer over the question (an echo never measured
    # may be louder).
    # The microphone part is short: the app knows only its first 31 characters (microphone_key).
    answer_over_echo_pairs: list[tuple[str, str]] = Field(
        default_factory=lambda: [
            ("Wireless Stereo", "Odyssey G80SD"),
            ("Wireless Stereo", "Wireless Stereo Headset"),
        ]
    )
    barge_in_vad: float = Field(
        default=0.6, gt=0, lt=1
    )  # speech probability needed (stricter than [vad])
    barge_in_min_speech_ms: int = Field(
        default=256, ge=0
    )  # voice this long before anything happens
    duck_volume: float = Field(default=0.3, ge=0, le=1)  # the reply's volume while Whisper checks
    # [microphone part, output part, volume]: on the first pair in use (parts as in
    # answer_over_echo_pairs) the reply is lowered to that volume instead of duck_volume.
    duck_volume_by_pair: list[tuple[str, str, float]] = Field(default_factory=list)
    # [microphone part, output part, dBFS before the gain]: on the first pair in use the reply's
    # echo is expected at that level: it replaces the level learnt per reply, and none is learnt.
    echo_level_by_pair: EchoLevels = Field(default_factory=list)
    # A phrase taken for echo sets the echo level only within this many dB of the echo measured
    # in the reply (None: no cap).
    echo_level_margin_db: float | None = Field(default=None, ge=0, le=30)
    # true: a new request over the reply needs the name ("Claudio, che ore sono") or a local
    # command; "basta" always works. With speakers the echo is never a request (26/10).
    barge_in_needs_name: bool = True
    # 0-100: a phrase this close (letter by letter) to what was just said is the reply's echo.
    echo_similarity: float = Field(default=70.0, ge=0, le=100)
    # After any sound of its own (reply, beep) has come out of the speakers, the wake word and
    # the windows after it (conversation, the answer to "Confermi?") ignore this much audio:
    # the room still echoes it. 0 = deaf only while the sound plays.
    echo_tail_ms: int = Field(default=400, ge=0, le=2000)
    # The same for the window that listens for the answer to "Confermi?", on an output not in
    # answer_echo_tail_by_output. Never longer than echo_tail_ms. 200: measured on 16/11, see
    # claudio.toml.
    answer_echo_tail_ms: int = Field(default=200, ge=0, le=2000)
    # The answer tail of an output by its name: the first key found in it, any case, wins.
    answer_echo_tail_by_output: dict[str, int] = Field(default_factory=dict)
    # A reply cut by a new request ("che ore sono?") goes on after it is answered ("Dicevo:
    # ..."), if that took less than this many seconds (0 = never; 25/10) and the reply
    # had at least resume_min_chars: a story or an explanation, never an answer or a question.
    resume_s: float = Field(default=60.0, ge=0, le=600)
    resume_min_chars: int = Field(default=200, ge=0, le=5000)
    # true: in the window only questions, "dimmi..." or the name reach Claude (the TV costs
    # nothing). false: everything is answered until "basta" or silence.
    only_addressed: bool = False

    @field_validator("answer_over_echo_pairs")
    @classmethod
    def _measured_pairs(cls, value: list[tuple[str, str]]) -> list[tuple[str, str]]:
        if any(not name.strip() for pair in value for name in pair):
            raise ValueError(
                "answer_over_echo_pairs: un nome vuoto varrebbe per ogni microfono o uscita"
            )
        return value

    @field_validator("duck_volume_by_pair")
    @classmethod
    def _duck_pairs(cls, value: list[tuple[str, str, float]]) -> list[tuple[str, str, float]]:
        if any(not mic.strip() or not out.strip() for mic, out, _ in value):
            raise ValueError(
                "duck_volume_by_pair: un nome vuoto varrebbe per ogni microfono o uscita"
            )
        if any(not 0 <= volume <= 1 for _, _, volume in value):
            raise ValueError("duck_volume_by_pair: il volume va da 0 a 1")
        return value

    @field_validator("answer_echo_tail_by_output")
    @classmethod
    def _answer_tails(cls, value: dict[str, int]) -> dict[str, int]:
        if any(not name.strip() for name in value):
            raise ValueError("answer_echo_tail_by_output: un nome vuoto varrebbe per ogni uscita")
        if any(not 0 <= ms <= 2000 for ms in value.values()):
            raise ValueError("answer_echo_tail_by_output: ogni coda va da 0 a 2000 ms")
        return value


class NoiseSettings(BaseModel):
    """Noise transcribed as words (the TV, a cough, "Tremi un podcast"): a phrase no command
    understands is not sent to Claude when it is short and Whisper was unsure of all of it, or
    when it was too quiet to be someone talking to the microphone. Local commands are free and
    never judged. Every drop is logged as drop_reason=noise with the figures, to tune these."""

    enabled: bool = True
    max_words: int = Field(
        default=4, ge=0
    )  # only phrases this short are judged on Whisper's confidence
    no_speech_prob: float = Field(default=0.5, ge=0, le=1)  # a segment is unsure above this...
    avg_logprob: float = Field(default=-0.8, le=0)  # ...or below this
    min_speech_dbfs: float = Field(default=-45.0, le=0)  # loudest 32 ms below this: not a request
    # The answer to "Confermi?": quieter than this is the TV, not the user (treated as unclear).
    answer_min_dbfs: float = Field(default=-35.0, le=0)  # used only when no request level is known
    # An answer this much quieter than the request of the same conversation is the TV or the
    # echo, not the user (measured 15/11).
    answer_below_request_db: float = Field(default=15.0, ge=0)
    # A yes whose weakest segment is below this is not run: Claudio asks once more (Task 3).
    # None: no floor.
    answer_min_logprob: float | None = Field(default=None, le=0)
    # A lone name ("Ehi Claudio.") over an open question counts as the name only at or above this.
    name_min_logprob: float = Field(default=-0.9, le=0)
    # Voice heard while the window was deaf, at or above this: the head of the answer is lost.
    answer_deaf_voice_ms: int = Field(default=100, ge=1)


class GuessSettings(BaseModel):
    """A phrase about to be dropped (false wake, not addressed to Claudio, noise) that sounds
    like a command: Haiku guesses what the user said and how likely it is (brain/guess.py).
    Only those phrases cost a call (1-1.5 s, ~0.0001 $); the others are dropped for free."""

    model_config = ConfigDict(extra="forbid")  # a removed or misspelled key stops the start

    enabled: bool = True  # needs [claude] enabled
    near_floor: float = Field(
        default=65.0, ge=0, le=100
    )  # closeness (letters or sound) to a command
    act_at: float = Field(
        default=0.8, gt=0, le=1
    )  # Claude this sure: the request is answered at once
    ask_at: float = Field(default=0.5, gt=0, le=1)  # from here up to act_at: "Hai detto: ...?"
    candidates: int = Field(default=4, ge=1, le=10)  # closest commands told to Claude
    model: str = "claude-haiku-5-5"  # not the main model: a short, cheap call; must be priced
    max_tokens: int = Field(default=120, ge=32, le=512)
    timeout_s: float = Field(default=3.0, gt=0, le=30)  # then the phrase is dropped as before

    @model_validator(mode="after")
    def _ask_below_act(self) -> GuessSettings:
        if self.ask_at > self.act_at:
            raise ValueError("ask_at non può superare act_at")
        return self


class RecoverySettings(BaseModel):
    """A short phrase no command understands may be a command the headset clipped ("Scaniti."
    for "Spegniti.", 30/10): Whisper hears it again with the commands as its prompt and the
    command it proposes is judged on the sound alone (stt/recovery.py). Local and free, about
    0.2 s, only on those phrases. Each attempt is in metrics.jsonl (recovery_*), to tune
    these. The gap is in log-probability: how much likelier the proposal sounds than the
    first hearing."""

    enabled: bool = True
    max_words: int = Field(default=6, ge=1, le=12)  # longer phrases are questions for Claude
    min_mean: float = Field(
        default=-1.75, le=0
    )  # a proposal Whisper hears worse than this is noise
    act_gap: float = Field(default=2.0, ge=-20, le=20)  # this much likelier: done at once
    ask_gap: float = Field(
        default=-6.0, ge=-20, le=20
    )  # from here up to act_gap: "Hai detto: ...?"

    @model_validator(mode="after")
    def _ask_below_act(self) -> RecoverySettings:
        if self.ask_gap > self.act_gap:
            raise ValueError("ask_gap non può superare act_gap")
        return self


class CostSettings(BaseModel):
    pricing_file: Path = Path("config/pricing.toml")  # prices and cache multipliers
    db_file: Path = Path("data/spend.db")  # the ledger: one row per Claude call
    daily_budget: float = Field(default=1.0, gt=0)  # in the currency of the prices file (USD)
    warn_at: float = Field(default=0.8, gt=0, lt=1)  # share of the budget that is announced aloud


class ClaudeSettings(BaseModel):
    """Claude answers what no local command understands (Phase 2)."""

    model_config = ConfigDict(extra="forbid")  # a removed or misspelled key stops the start

    enabled: bool = True  # false: Claudio stays local-only ("Questo non lo so ancora fare")
    model: str = "claude-sonnet-5-6"  # must be in the prices file
    max_tokens: int = Field(default=300, ge=16, le=4096)  # a spoken reply: a few sentences
    effort: Literal["low", "medium", "high"] = "low"  # low: fastest first word
    # True: adaptive thinking, capped by thinking_max_tokens. False: off, only for the models in
    # thinking_off; any other always thinks (Sonnet 5.6 answers 400 to every off switch).
    thinking: bool = True
    # The `thinking` type that turns it off (only at effort high or below: `effort` is capped).
    thinking_off: dict[str, Literal["between_tools", "disabled"]] = {
        "claude-sonnet-5-5": "between_tools",
        "claude-haiku-5-5": "disabled",
    }
    thinking_max_tokens: int = Field(default=850, ge=64, le=8192)  # max_tokens with thinking on
    timeout_s: float = Field(default=10.0, gt=0, le=120)
    history_turns: int = Field(default=6, ge=0, le=50)  # question/answer pairs sent back as context
    history_reset_s: float = Field(
        default=300.0, gt=0
    )  # silence after which the context starts over
    conversation_min_words: int = Field(
        default=3, ge=1
    )  # without the wake word: shorter is not a request
    cache: bool = True  # prompt caching: from the 2nd turn the conversation is read at 10 %
    tell_time: bool = True  # the local date and time go with every request (after the cache)
    keepalive_s: float = Field(
        default=60.0, ge=0, le=600
    )  # keep the HTTPS connection open between turns
    # The personality (CLAUDIO.md), after the system prompt: read once at start, so it is
    # cached. Missing: copied from config/CLAUDIO.md. Longer than the limit: cut (it costs).
    personality_file: Path = Path("data/CLAUDIO.md")
    personality_max_chars: int = Field(default=3000, ge=0, le=20000)  # 0 = no personality

    @property
    def thinks(self) -> bool:
        """The model thinks: asked to, or not able to stop."""
        return self.thinking or self.model not in self.thinking_off


class PcSettings(BaseModel):
    """Claude acts on the PC with tools (Phase 3). The user chose "Equilibrata" (23/10): harmless
    keys without a question, apps from the Start menu, files only in the user folder."""

    model_config = ConfigDict(extra="forbid")  # a removed or misspelled key stops the start

    enabled: bool = True  # false (or not Windows): Claude answers but cannot act
    max_rounds: int = Field(default=4, ge=1, le=10)  # tool round trips per request
    # Level 2: only "Confermi?" (23/10). False: the action is read out first. Level 3
    # always says what will run: an explicit yes needs to know to what.
    confirm_brief: bool = True
    roots: list[str] = Field(default_factory=lambda: ["~"])  # "*" = any local drive
    safe_keys: list[str] = Field(
        default_factory=lambda: [
            *("up", "down", "left", "right", "page_up", "page_down", "home", "end"),
            *("tab", "shift+tab", "escape", "f5", "alt+tab", "alt+left", "alt+right", "win"),
            *("ctrl+c", "ctrl+t", "ctrl+f", "ctrl+tab", "ctrl+shift+tab"),
            *("ctrl+plus", "ctrl+minus", "ctrl+0"),
        ]
    )  # level 1; every other combination asks first. [] = always ask
    type_max_chars: int = Field(
        default=6000, ge=1, le=10000
    )  # must fit tools_max_tokens (3 chars a token)
    # The max_tokens of a request with tools, before the thinking room (a long tool input, such as
    # a typed text, must fit in one reply: a call cut at the limit does not run).
    tools_max_tokens: int = Field(default=2048, ge=64, le=8192)
    tools_timeout_s: float = Field(
        default=60.0, gt=0, le=300
    )  # a long tool input can arrive in one block
    read_chars: int = Field(default=1500, ge=100, le=10000)  # window text sent to Claude
    read_timeout_s: float = Field(default=2.0, gt=0, le=30)  # slow apps (Electron) stop here
    # How long a tool waits to see what it did (a window opening, typed text showing up).
    observe_wait_s: float = Field(default=1.0, ge=0, le=5)
    search_limit: int = Field(default=8, ge=1, le=50)
    search_timeout_s: float = Field(
        default=3.0, gt=0, le=30
    )  # folder walk without the Windows index
    # web_search (level 1): the results page; {query} is replaced by the encoded words.
    web_search_url: str = "https://www.google.com/search?q={query}"
    # Every folder name under the roots, read in the background at start and again after this
    # many seconds (0 = off): folders found at once, misheard names compared with all of them.
    folders_refresh_s: float = Field(default=900.0, ge=0)
    folders_max: int = Field(default=200_000, ge=1000)  # stop listing here (a huge drive with "*")
    max_windows: int = Field(default=25, ge=1, le=100)
    apps_refresh_s: float = Field(default=600.0, ge=0)
    # v0.3.2. The screenshot to Haiku (last resort): long side in pixels, JPEG quality.
    screenshot_side: int = Field(default=1024, ge=256, le=1568)
    screenshot_quality: int = Field(default=70, ge=30, le=95)
    # PowerShell commands: always level 3 (spoken "confermo"), never as administrator.
    commands: bool = True  # false: the tool is not even offered to Claude
    command_timeout_s: float = Field(default=30.0, gt=0, le=120)
    command_output_chars: int = Field(default=2000, ge=200, le=10000)  # output sent back to Claude
    bridge: bool = True  # "Ci guardo" before a slow action when Claude said nothing yet
    # Typing into these programs (their process name, any case) needs no yes (23/10).
    # "blocco note" is the app's name, which only predicts it: the process lets the keys through.
    free_typing: list[str] = Field(default_factory=lambda: ["blocco note", "notepad"])
    paste_min_chars: int = Field(
        default=40, ge=0
    )  # longer text (or with new lines) is pasted: faster
    # Windows never read (title or program): password managers and secret files, whose text
    # would otherwise reach Anthropic.
    private_windows: list[str] = Field(
        default_factory=lambda: [
            *("keepass", "bitwarden", "1password", "lastpass", "password"),
            *(".env", ".pem", ".key", ".ssh", "id_rsa", "id_ed25519", "id_ecdsa", "credentials"),
        ]
    )

    @field_validator("web_search_url")
    @classmethod
    def _search_url(cls, value: str) -> str:
        if not value.startswith("https://") or value.count("{query}") != 1:
            raise ValueError("web_search_url: un indirizzo https:// con {query} una volta")
        return value

    @field_validator("free_typing")
    @classmethod
    def _free_typing(cls, value: list[str]) -> list[str]:
        if any(not name.strip() for name in value):
            raise ValueError("free_typing: un nome vuoto renderebbe libero ogni programma")
        return value


class ChatSettings(BaseModel):
    """The chat window (`claudio --ui`): what is written there reaches the running assistant."""

    typed: bool = True  # answer the messages written in the window
    speak_typed: bool = False  # The user's choice (23/10): a written message gets a written reply
    poll_s: float = Field(default=0.3, ge=0.05, le=5)  # how often the assistant looks for new ones
    max_age_s: float = Field(
        default=120.0, gt=0
    )  # older ones (written while Claudio was off) are dropped


class MemorySettings(BaseModel):
    """Long-term memory (Phase 4): what the user asks Claudio to remember, in SQLite. Every
    standing rule and the newest facts go after the system prompt (cached); the facts that do
    not fit go with a request only when they share its words."""

    enabled: bool = True
    db_file: Path = Path("data/memory.db")
    block_chars: int = Field(
        default=2000, ge=0, le=20000
    )  # facts always sent; 0 = only matching ones
    relevant: int = Field(default=3, ge=0, le=10)  # facts outside the block sent with a request
    max_items: int = Field(default=500, ge=1, le=5000)
    max_chars: int = Field(default=300, ge=20, le=2000)  # one memory: a spoken sentence
    tools: bool = True  # Claude may save and forget too (needs [pc] enabled)
    # Claude saves lasting preferences without being asked, and says so (30/10)
    learn: bool = True


class LoggingSettings(BaseModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    save_audio: bool = True  # WAV of what CLAUDIO heard, in logs/audio/ (local only)
    keep_audio: int = Field(default=50, ge=1)
    # With save_audio: what the wake word's second chance rejected and what was heard over a
    # reply that was not for CLAUDIO, apart in logs/audio/rejected/, at most this many WAVs
    # (~80 KB each). They tune and retrain the wake word. 0 = none.
    keep_rejected: int = Field(default=200, ge=0)
    # Every piece Qwen3-TTS says, as a WAV in the session folder (jack/), with its pitch in the
    # log: the robotic or too high takes are flagged there (local only).
    save_voice: bool = True
    keep_sessions: int = Field(
        default=30, ge=1
    )  # logs/sessions/<date_time>/: console + conversation
    # What was said at rest without the name (logs/a-riposo.jsonl, the text alone): other people's
    # words too, so it goes sooner than the rest.
    rest_days: int = Field(default=7, ge=1)
    # Privacy: the chat (data/claudio.db), logs/sessions/, logs/audio/, the JSON logs
    # (claudio.log.jsonl, chat-window.log.jsonl, rotated too) and metrics.jsonl forget what is
    # older than this many days (at startup).
    retention_days: int = Field(default=30, ge=1)


class EchoSettings(BaseModel):
    """Taking out of the microphone what the PC plays (AEC3 on the loopback)."""

    model_config = ConfigDict(extra="forbid")  # a removed or misspelled key stops the start

    cancel: bool = True
    # Part of the Windows name of the microphones opened RAW (no Windows effects).
    raw_microphones: list[str] = ["C270"]
    # Part of the Windows name of the outputs no microphone hears: AEC3 gets silence there.
    no_echo_outputs: list[str] = ["Headset"]
    # [microphone, output] pairs added to answer_over_echo_pairs only while AEC3 is at work: their
    # echo is low enough only then.
    measured_pairs: list[tuple[str, str]] = [("C270", "Odyssey G80SD")]
    # [microphone, output, dBFS before the gain]: what AEC3 leaves of the reply's echo, in place
    # of [conversation] echo_level_by_pair while it is at work.
    echo_level_by_pair: EchoLevels = [("C270", "Odyssey G80SD", -30.0)]
    # The same, once the reply is over: a voice this loud right after it is the user's.
    tail_level_by_pair: EchoLevels = [("C270", "Odyssey G80SD", -36.0)]
    # Delay hint for AEC3, in ms: the loopback runs ahead of what the microphone hears.
    reference_delay_ms: int = Field(default=63, ge=0, le=500)

    @field_validator("raw_microphones", "no_echo_outputs")
    @classmethod
    def _no_blank(cls, value: list[str], info: ValidationInfo) -> list[str]:
        if any(not name.strip() for name in value):
            raise ValueError(f"{info.field_name}: un nome vuoto varrebbe per ogni dispositivo")
        return value

    @field_validator("measured_pairs")
    @classmethod
    def _both_names(cls, value: list[tuple[str, str]]) -> list[tuple[str, str]]:
        if any(not name.strip() for pair in value for name in pair):
            raise ValueError("measured_pairs: un nome vuoto varrebbe per ogni microfono o uscita")
        return value


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CLAUDIO_",
        env_nested_delimiter="__",
        env_file=PROJECT_ROOT / ".env",
        extra="forbid",
    )

    # Set by load_settings() before instantiation.
    _toml_path: ClassVar[Path] = DEFAULT_CONFIG

    models_dir: Path = Path("models")
    logs_dir: Path = Path("logs")
    data_dir: Path = Path("data")  # what Claudio learns and keeps (e.g. the microphone level)
    audio: AudioSettings = AudioSettings()
    wakeword: WakeWordSettings = WakeWordSettings()
    vad: VadSettings = VadSettings()
    stt: SttSettings = SttSettings()
    tts: TtsSettings = TtsSettings()
    router: RouterSettings = RouterSettings()
    conversation: ConversationSettings = ConversationSettings()
    startup: StartupSettings = StartupSettings()
    presence: PresenceSettings = PresenceSettings()
    noise: NoiseSettings = NoiseSettings()
    cost: CostSettings = CostSettings()
    claude: ClaudeSettings = ClaudeSettings()
    guess: GuessSettings = GuessSettings()
    recovery: RecoverySettings = RecoverySettings()
    pc: PcSettings = PcSettings()
    echo: EchoSettings = EchoSettings()
    # The Claude API key, only from .env or the environment (never in the TOML, never logged).
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    # The ElevenLabs key (the online voice), same rules as the Claude key.
    elevenlabs_api_key: SecretStr | None = Field(
        default=None, validation_alias="ELEVENLABS_API_KEY"
    )
    chat: ChatSettings = ChatSettings()
    memory: MemorySettings = MemorySettings()
    logging: LoggingSettings = LoggingSettings()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        toml = TomlConfigSettingsSource(settings_cls, toml_file=cls._toml_path)
        return (init_settings, env_settings, dotenv_settings, toml)

    def resolve(self, path: Path) -> Path:
        """Resolve a configured path against the project root."""
        return path if path.is_absolute() else PROJECT_ROOT / path


WHERE_TO_LOOK = "(in claudio.toml, nel .env o nell'ambiente)"  # a key can come from any of them


def load_settings(path: Path | None = None, **overrides: Any) -> Settings:
    """Load settings; raise ConfigError with a readable message on problems."""
    path = path or Path(os.environ.get("CLAUDIO_CONFIG", DEFAULT_CONFIG))
    if not path.is_file():
        raise ConfigError(f"File di configurazione non trovato: {path}")
    Settings._toml_path = path
    try:
        return Settings(**overrides)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: TOML non valido ({exc})") from exc
    except SettingsError as exc:  # a value in .env or the environment that cannot be read
        raise ConfigError(f"{path}: valori non validi {WHERE_TO_LOOK} -> {exc}") from exc
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
        )
        raise ConfigError(f"{path}: valori non validi {WHERE_TO_LOOK} -> {problems}") from exc
