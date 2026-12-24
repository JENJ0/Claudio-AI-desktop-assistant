from pathlib import Path

import pytest
from pydantic import ValidationError

from claudio.audio.devices import microphone_key
from claudio.config import (
    DEFAULT_CONFIG,
    PROJECT_ROOT,
    AudioSettings,
    ClaudeSettings,
    ConfigError,
    ConversationSettings,
    EchoSettings,
    PcSettings,
    PresenceSettings,
    Settings,
    load_settings,
)

MEASURED_PAIRS = [
    ("Wireless Stereo", "Odyssey G80SD"),
    ("Wireless Stereo", "Wireless Stereo Headset"),
]


def test_answers_over_the_echo_hold_only_on_the_pairs_with_a_measured_echo() -> None:
    """Measured on 23/11: the headset's microphone with the monitor and with the headset, shipped
    and by default. The webcam with the monitor was never measured."""
    assert ConversationSettings().answer_over_echo_pairs == MEASURED_PAIRS
    assert load_settings(DEFAULT_CONFIG).conversation.answer_over_echo_pairs == MEASURED_PAIRS


def test_the_margin_over_the_echo_is_10_db_by_default() -> None:
    """Without its line in claudio.toml an answer over the echo must still be 10 dB
    over it, the margin the 17/11 echo measurement was read with (as the shipped toml)."""
    assert ConversationSettings().answer_over_echo_db == 10.0
    assert load_settings(DEFAULT_CONFIG).conversation.answer_over_echo_db == 10.0


@pytest.mark.parametrize(
    ("device", "measured"),
    [
        ("Microfono (2- Wireless Stereo Headset) (Windows WASAPI)", True),
        ("Microfono (Wireless Stereo Headset) (Windows WASAPI)", True),  # the dongle's other port
        ("Microfono (Logi C270 HD WebCam) (Windows WASAPI)", False),
    ],
)
def test_the_measured_microphone_fits_in_the_name_the_app_knows(
    device: str, measured: bool
) -> None:
    """Measured on 23/11: the app knows only a microphone's first 31 characters (microphone_key, as
    AutoGain gets it). A pair's microphone part must be in what is left of the headset's name,
    or the rule dies in silence, and in no pair for the webcam's."""
    key = microphone_key(device).casefold()
    pairs = ConversationSettings().answer_over_echo_pairs
    assert any(microphone.casefold() in key for microphone, _ in pairs) is measured


@pytest.mark.parametrize(
    "pairs",
    [[("", "Odyssey G80SD")], [("Wireless Stereo Headset", "  ")], [("Wireless Stereo Headset",)]],
)
def test_answers_over_the_echo_refuse_a_pair_without_both_names(pairs: list) -> None:
    """A blank part is in every name: any microphone or output would count as measured."""
    with pytest.raises(ValidationError, match="answer_over_echo_pairs"):
        ConversationSettings(answer_over_echo_pairs=pairs)


def test_the_webcam_is_measured_only_under_the_cancellation() -> None:
    """21/11: on the webcam the question's own echo was taken for a "no". It is a measured pair
    only while AEC3 takes that echo out: never in the pairs that always hold."""
    webcam = microphone_key("Microfono (Logi C270 HD WebCam) (Windows WASAPI)").casefold()
    shipped = load_settings(DEFAULT_CONFIG)
    for echo, conversation in (
        (EchoSettings(), ConversationSettings()),
        (shipped.echo, shipped.conversation),
    ):
        assert echo.measured_pairs == [("C270", "Odyssey G80SD")]
        always = conversation.answer_over_echo_pairs
        assert not any(microphone.casefold() in webcam for microphone, _ in always)
    with pytest.raises(ValidationError, match="measured_pairs"):
        EchoSettings(measured_pairs=[("C270", " ")])


@pytest.mark.parametrize("key", ["raw_microphones", "no_echo_outputs"])
@pytest.mark.parametrize("name", ["", " "])
def test_the_echo_settings_refuse_a_blank_device_name(key: str, name: str) -> None:
    """A blank part is in every name: the cancellation would rest on every output, unsaid."""
    with pytest.raises(ValidationError, match=key):
        EchoSettings(**{key: ["Headset", name]})


def test_microphone_names_say_the_headset_and_the_webcam() -> None:
    names = {"C270": "alla webcam", "Wireless Stereo Headset": "alle cuffie"}
    assert AudioSettings().microphone_names == names
    assert load_settings(DEFAULT_CONFIG).audio.microphone_names == names


@pytest.mark.parametrize("key", ["", "  "])
def test_microphone_names_refuse_a_blank_name(key: str) -> None:
    """A blank part is in every microphone's name: every switch would be said the same."""
    with pytest.raises(ValidationError, match="microphone_names"):
        AudioSettings(microphone_names={key: "alle cuffie"})


def test_the_microphone_of_each_output_is_the_users_choice_and_none_by_default() -> None:
    """21/12: the webcam with the speakers, the headset's in the headset. Another PC has other
    names: the code follows Windows' microphone."""
    assert AudioSettings().microphone_by_output == {}
    assert load_settings(DEFAULT_CONFIG).audio.microphone_by_output == {
        "Odyssey G80SD": "C270",
        "Wireless Stereo Headset": "Wireless Stereo Headset",
    }


@pytest.mark.parametrize("pair", [{"": "C270"}, {"Odyssey": " "}])
def test_the_microphone_of_an_output_refuses_a_blank_name(pair: dict[str, str]) -> None:
    """A blank part is in every name: the first microphone found, or every output."""
    with pytest.raises(ValidationError, match="microphone_by_output"):
        AudioSettings(microphone_by_output=pair)


@pytest.mark.parametrize("names", [[""], ["notepad", "  "]])
def test_free_typing_refuses_a_blank_name(names: list[str]) -> None:
    """An empty name is contained in every program's name: everything would need no yes."""
    with pytest.raises(ValidationError, match="free_typing"):
        PcSettings(free_typing=names)


def test_project_config_loads() -> None:
    s = load_settings(DEFAULT_CONFIG)
    assert s.stt.model == "large-v3"
    assert s.stt.fallback_model == "small"
    assert s.tts.voice == "it_IT-paola-medium"
    assert s.audio.block_size == 1280
    assert s.wakeword.models[0].name == "hey_claudio"
    assert s.wakeword.models[0].threshold == 0.30


def test_the_shipped_hey_claudio_wakes_freely_from_0_9() -> None:
    """30/11: from 0.9 with name_fit_score_min 0.6, 16 of 32 live false wakes stop, 220 of
    226 true ones stay (0.9 alone: 15 of 32 and 221 of 226)."""
    assert load_settings(DEFAULT_CONFIG).wakeword.confirm_below == 0.9


def test_shipped_daily_budget_stays_within_80_dollars_a_month() -> None:
    assert load_settings(DEFAULT_CONFIG).cost.daily_budget * 31 <= 80


def test_type_max_chars_fits_the_tools_tokens() -> None:
    from claudio.brain.claude import CHARS_PER_TOKEN

    pc = load_settings(DEFAULT_CONFIG).pc
    assert pc.type_max_chars <= pc.tools_max_tokens * CHARS_PER_TOKEN


@pytest.mark.parametrize(
    "field", ["model", "thinking", "thinking_off", "effort", "thinking_max_tokens", "max_tokens"]
)
def test_claude_defaults_match_committed_toml(field: str) -> None:
    """Sonnet 5.6 is the main model: the code's defaults are the shipped values, so a
    toml without a line (or a test with no arguments) gets the same request."""
    assert getattr(ClaudeSettings(), field) == getattr(load_settings(DEFAULT_CONFIG).claude, field)


@pytest.mark.parametrize(
    "field",
    [
        "cancel",
        "raw_microphones",
        "no_echo_outputs",
        "measured_pairs",
        "echo_level_by_pair",
        "tail_level_by_pair",
        "reference_delay_ms",
    ],
)
def test_echo_defaults_match_committed_toml(field: str) -> None:
    assert getattr(EchoSettings(), field) == getattr(load_settings(DEFAULT_CONFIG).echo, field)


@pytest.mark.parametrize("field", list(PresenceSettings.model_fields))
def test_presence_defaults_match_committed_toml(field: str) -> None:
    ours = load_settings(DEFAULT_CONFIG).presence
    assert getattr(PresenceSettings(), field) == getattr(ours, field)


def test_the_wide_bar_never_closes_before_it_opens(tmp_path: Path) -> None:
    f = tmp_path / "c.toml"
    f.write_text("[presence]\npanel_idle_s = -1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"presence\.panel_idle_s"):
        load_settings(f)


def test_echo_section_refuses_unknown_keys(tmp_path: Path) -> None:
    f = tmp_path / "c.toml"
    f.write_text("[echo]\ncancle = true\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"echo\.cancle"):
        load_settings(f)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("claude", "smart_model", '"secret-value-123"'),
        ("claude", "escalate", "true"),
        ("claude", "offer_phrases", '["secret-value-123"]'),
        ("guess", "precall", "true"),
        ("pc", "retry_models", '["secret-value-123"]'),
        ("pc", "retry_max_tokens", "2048"),
        ("pc", "max_tokens", "400"),
    ],
)
def test_removed_claude_keys_are_rejected_by_name(
    tmp_path: Path, section: str, key: str, value: str
) -> None:
    """A line of the old Haiku-era path stops Claudio at start, naming the key and never
    showing its value (a valid one too: the key is what is wrong)."""
    f = tmp_path / "c.toml"
    f.write_text(f"[{section}]\n{key} = {value}\n", encoding="utf-8")
    with pytest.raises(ConfigError) as exc:
        load_settings(f)
    assert f"{section}.{key}" in str(exc.value)
    assert "secret-value-123" not in str(exc.value)


def test_a_removed_key_from_the_environment_stops_the_start_without_its_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The key can come from the environment too: the error names it, says where to look
    (toml, .env or environment) and never shows the value."""
    f = tmp_path / "c.toml"
    f.write_text("", encoding="utf-8")
    monkeypatch.setenv("CLAUDIO_CLAUDE__SMART_MODEL", "x-secret-value")
    with pytest.raises(ConfigError) as exc:
        load_settings(f, _env_file=None)
    message = str(exc.value)
    assert "claude.smart_model" in message
    assert "x-secret-value" not in message
    assert "claudio.toml, nel .env o nell'ambiente" in message


def test_defaults_when_sections_missing(tmp_path: Path) -> None:
    f = tmp_path / "c.toml"
    f.write_text('[stt]\ndevice = "cpu"\n', encoding="utf-8")
    s = load_settings(f)
    assert s.stt.device == "cpu" and s.vad.end_silence_ms == 400


def test_env_overrides_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "c.toml"
    f.write_text('[stt]\ndevice = "cuda"\n', encoding="utf-8")
    monkeypatch.setenv("CLAUDIO_STT__DEVICE", "cpu")
    assert load_settings(f).stt.device == "cpu"


def test_the_elevenlabs_key_comes_from_the_environment_and_stays_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = tmp_path / "c.toml"
    f.write_text("", encoding="utf-8")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "sk-eleven-test")
    s = load_settings(f)
    assert s.elevenlabs_api_key is not None
    assert s.elevenlabs_api_key.get_secret_value() == "sk-eleven-test"
    assert "sk-eleven-test" not in repr(s)


def test_a_dotenv_with_the_elevenlabs_key_is_accepted(tmp_path: Path) -> None:
    """With extra="forbid" an unknown .env line stops Claudio at startup (14/11)."""
    env = tmp_path / ".env"
    env.write_text("ELEVENLABS_API_KEY=sk-eleven-test\n", encoding="utf-8")
    s = Settings(_env_file=env)
    assert s.elevenlabs_api_key is not None
    assert s.elevenlabs_api_key.get_secret_value() == "sk-eleven-test"


def test_invalid_value_has_clear_message(tmp_path: Path) -> None:
    f = tmp_path / "c.toml"
    f.write_text('[vad]\nthreshold = 2\n[stt]\ndevice = "tpu"\n', encoding="utf-8")
    with pytest.raises(ConfigError) as exc:
        load_settings(f)
    assert "vad.threshold" in str(exc.value) and "stt.device" in str(exc.value)


def test_unknown_key_rejected(tmp_path: Path) -> None:
    f = tmp_path / "c.toml"
    f.write_text("typo_key = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="typo_key"):
        load_settings(f)


def test_broken_toml(tmp_path: Path) -> None:
    f = tmp_path / "c.toml"
    f.write_text("[stt\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="TOML"):
        load_settings(f)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="non trovato"):
        load_settings(tmp_path / "nope.toml")


def test_resolve_relative_to_project_root() -> None:
    s = load_settings(DEFAULT_CONFIG)
    assert s.resolve(Path("models")).is_absolute()


def test_replies_and_phrases_are_plain_text_and_lists(tmp_path: Path) -> None:
    s = load_settings(DEFAULT_CONFIG)
    assert s.router.unknown_reply == "Questo non lo so ancora fare."
    assert s.router.error_reply == "Non ci sono riuscito."
    f = tmp_path / "c.toml"
    f.write_text('[router]\nunknown_reply = "Non lo so."\n', encoding="utf-8")
    assert load_settings(f).router.unknown_reply == "Non lo so."


def test_plain_replies_in_env_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "c.toml"
    f.write_text("", encoding="utf-8")
    monkeypatch.setenv("CLAUDIO_ROUTER__UNKNOWN_REPLY", "Non lo so fare, scusa.")
    monkeypatch.setenv("CLAUDIO_ROUTER__ERROR_REPLY", "Ops.")
    s = load_settings(f)
    assert s.router.unknown_reply == "Non lo so fare, scusa."
    assert s.router.error_reply == "Ops."


@pytest.mark.parametrize(
    "line",
    [
        '[router]\nunknown_reply = { it = "Non lo so." }\n',
        '[claude]\nthinking_off = { it = ["claude-sonnet-5-5"] }\n',
    ],
)
def test_the_old_per_language_forms_are_rejected(tmp_path: Path, line: str) -> None:
    f = tmp_path / "c.toml"
    f.write_text(line, encoding="utf-8")
    with pytest.raises(ConfigError, match="valori non validi"):
        load_settings(f)


def test_unreadable_env_value_has_clear_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = tmp_path / "c.toml"
    f.write_text("", encoding="utf-8")
    monkeypatch.setenv("CLAUDIO_STT__VOCABULARY_WORDS", "non è JSON")
    with pytest.raises(ConfigError, match="valori non validi"):
        load_settings(f)


def test_initial_prompt_from_env_replaces_the_shipped_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLAUDIO_STT__INITIAL_PROMPT", "Hey Claudio, apri Spotify.")
    s = load_settings(DEFAULT_CONFIG)
    assert s.stt.initial_prompt == "Hey Claudio, apri Spotify."


def test_shipped_config_keeps_the_whisper_prompt() -> None:
    """The prompt moved from [stt.prompts] it to [stt] initial_prompt; an old [stt.prompts]
    left in a config would be ignored without an error, so the shipped one is pinned here."""
    assert load_settings(DEFAULT_CONFIG).stt.initial_prompt == (
        "Ehi Claudio, che ore sono? Claudio, chiudi la finestra. Claudio, chiuditi. "
        "Apri Chrome e la cartella Download, poi alza il volume."
    )


def test_shipped_config_keeps_the_old_whisper_prompt_for_the_answers() -> None:
    """23/12: the new sentences for the requests, the measured ones for a yes or a no."""
    assert load_settings(DEFAULT_CONFIG).stt.answer_prompt == (
        "Ehi Claudio, che ore sono? Claudio, raccontami una storia breve. "
        "Apri Chrome e la cartella Download, poi alza il volume."
    )


def test_configuration_error_is_printed_and_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from claudio.__main__ import main

    f = tmp_path / "c.toml"
    f.write_text("[stt]\nbeam_size = 0\n", encoding="utf-8")
    assert main(["--config", str(f), "--check"]) == 2  # supervisor.FINAL_EXITS relies on 2
    err = capsys.readouterr().err
    assert "Errore di configurazione" in err
    assert "stt.beam_size" in err


def test_an_old_effect_line_in_dotenv_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The voice effects are gone: a .env that still sets one must not stop Claudio."""
    env = tmp_path / ".env"
    env.write_text("CLAUDIO_TTS__EFFECT=none\nCLAUDIO_TTS__LENGTH_SCALE=0.9\n", encoding="utf-8")
    monkeypatch.setitem(Settings.model_config, "env_file", env)
    settings = load_settings(DEFAULT_CONFIG)
    assert settings.tts.length_scale == 0.9  # the file was read
    assert settings.tts.engine == "elevenlabs"


def test_tts_accepts_the_elevenlabs_engine_and_its_fields() -> None:
    from claudio.config import TtsSettings

    tts = TtsSettings(
        engine="elevenlabs",
        eleven_voice_id="abc123",
        eleven_model="eleven_v4_turbo",
        eleven_stability=0.5,
        eleven_similarity=0.8,
        eleven_timeout_s=2.5,
        eleven_group_chars=120,
    )
    assert tts.engine == "elevenlabs" and tts.eleven_group_chars == 120
    default = TtsSettings()
    assert default.eleven_voice_id == "YourVoiceIdHere"
    assert default.eleven_model == "eleven_v4_turbo"
    assert default.eleven_stability is None and default.eleven_similarity is None
    assert default.eleven_timeout_s == 3.0 and default.eleven_group_chars == 0


def test_the_voice_id_in_dotenv_wins_over_the_shipped_placeholder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CLAUDIO_TTS__ELEVEN_VOICE_ID", raising=False)
    env = tmp_path / ".env"
    monkeypatch.setitem(Settings.model_config, "env_file", env)
    assert load_settings(DEFAULT_CONFIG).tts.eleven_voice_id == "YourVoiceIdHere"
    env.write_text("CLAUDIO_TTS__ELEVEN_VOICE_ID=abc123\n", encoding="utf-8")
    assert load_settings(DEFAULT_CONFIG).tts.eleven_voice_id == "abc123"


def test_the_voice_line_of_the_env_example_can_be_uncommented_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CLAUDIO_TTS__ELEVEN_VOICE_ID", raising=False)
    lines = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    (line,) = [x for x in lines if x.startswith("# CLAUDIO_TTS__ELEVEN_VOICE_ID=")]
    env = tmp_path / ".env"
    env.write_text(line.removeprefix("# "), encoding="utf-8")
    monkeypatch.setitem(Settings.model_config, "env_file", env)
    assert load_settings(DEFAULT_CONFIG).tts.eleven_voice_id == "YourVoiceIdHere"


def test_a_voice_id_outside_letters_and_digits_is_refused() -> None:
    from claudio.config import TtsSettings

    with pytest.raises(ValidationError):
        TtsSettings(eleven_voice_id="../x")


@pytest.mark.parametrize(
    ("engine", "expected"),
    [("kokoro", False), ("piper", False), ("jack", True), ("elevenlabs", True)],
)
def test_jack_in_chain(engine: str, expected: bool) -> None:
    from claudio.config import TtsSettings

    assert TtsSettings(engine=engine).jack_in_chain is expected


def test_the_shipped_config_names_the_online_model_and_voice() -> None:
    import tomllib

    raw = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))["tts"]  # raw: a comment fails
    assert raw["eleven_model"] == "eleven_v4_turbo"
    assert raw["eleven_voice_id"] == "YourVoiceIdHere"
    assert raw["engine"] == "elevenlabs"


def test_the_shipped_free_wake_voice_rule_is_off() -> None:
    from claudio.config import WakeWordSettings

    assert load_settings(DEFAULT_CONFIG).wakeword.free_min_voice_ms == 0
    assert WakeWordSettings().free_min_voice_ms == 0


def test_jack_on_demand_settings_default_off_and_reject_negative() -> None:
    from claudio.config import TtsSettings

    tts = TtsSettings()
    assert tts.jack_on_demand is False and tts.jack_idle_close_s == 0.0
    with pytest.raises(ValidationError):
        TtsSettings(jack_idle_close_s=-1)
