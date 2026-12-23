"""Router table: >= 5 variants per command, typical Whisper errors, and negatives."""

from pathlib import Path

import pytest

from claudio.router.matcher import Command, CommandMatcher, load_commands
from tests.conftest import COMMANDS_FILE

POSITIVE = [
    # open_chrome
    ("Apri Chrome.", "open_chrome"),
    ("Apri il browser", "open_chrome"),
    ("Claudio, apri Google Chrome per favore", "open_chrome"),
    ("Avvia Chrome", "open_chrome"),
    ("apri crome", "open_chrome"),
    ("Apri Krome.", "open_chrome"),
    # open_downloads
    ("Apri la cartella Download", "open_downloads"),
    ("Apri i download.", "open_downloads"),
    ("Apri la cartella dei download", "open_downloads"),
    ("Apri la cartella Downloads", "open_downloads"),
    ("Mostrami i download", "open_downloads"),
    ("apri la cartella donload", "open_downloads"),
    # open_documents
    ("Apri Documenti", "open_documents"),
    ("Apri la cartella Documenti.", "open_documents"),
    ("Apri i documenti", "open_documents"),
    ("Mostrami i documenti", "open_documents"),
    ("Vai su Documenti", "open_documents"),
    ("Apri documento", "open_documents"),
    # open_explorer
    ("Apri Esplora file", "open_explorer"),
    ("Apri Esplora risorse.", "open_explorer"),
    ("Apri esplora files", "open_explorer"),
    ("Apri gestione file", "open_explorer"),
    ("Apri il File Explorer", "open_explorer"),
    # open_notepad
    ("Apri il Blocco note", "open_notepad"),
    ("Apri blocco note.", "open_notepad"),
    ("Apri il blocco notes", "open_notepad"),
    ("Apri Notepad", "open_notepad"),
    ("Avvia il blocco note", "open_notepad"),
    ("Apri il blocconote", "open_notepad"),
    ("Claudio, apre il blocco note.", "open_notepad"),
    # open_calculator
    ("Apri la calcolatrice", "open_calculator"),
    ("Apri calcolatrice.", "open_calculator"),
    ("Avvia la calcolatrice", "open_calculator"),
    ("Lancia la calcolatrice", "open_calculator"),
    ("Calcolatrice", "open_calculator"),
    ("Apri la calcolatrici", "open_calculator"),
    # volume_up
    ("Alza il volume", "volume_up"),
    ("Volume su", "volume_up"),
    ("Aumenta il volume.", "volume_up"),
    ("Alza il volume di 10", "volume_up"),
    ("Alza l'audio", "volume_up"),
    ("Alza il volum", "volume_up"),
    # volume_down
    ("Abbassa il volume", "volume_down"),
    ("Volume giù", "volume_down"),
    ("Diminuisci il volume.", "volume_down"),
    ("Abbassa l'audio", "volume_down"),
    ("Abbassa il volume di tre", "volume_down"),
    ("Abbasso il volume", "volume_down"),
    ("Ambasso il volume.", "volume_down"),
    # mute
    ("Togli l'audio", "mute"),
    ("Muto", "mute"),
    ("Silenzia", "mute"),
    ("Metti in muto.", "mute"),
    ("Disattiva l'audio", "mute"),
    # tell_time
    ("Che ore sono?", "tell_time"),
    ("Che ora è?", "tell_time"),
    ("Dimmi l'ora", "tell_time"),
    ("Mi dici l'ora?", "tell_time"),
    ("Claudio che ore sono", "tell_time"),
    ("Che ore sono adesso?", "tell_time"),
    # tell_date
    ("Che giorno è oggi?", "tell_date"),
    ("Che giorno è?", "tell_date"),
    ("Quanti ne abbiamo oggi?", "tell_date"),
    ("Dimmi la data", "tell_date"),
    ("Che data è oggi?", "tell_date"),
    # system: off ("spegniti", exact phrases only)
    ("Claudio, spegniti.", "off"),
    ("Spegniti pure", "off"),
    ("Puoi spegnerti, per favore?", "off"),
    ("Spengiti", "off"),
    # chat window
    ("Claudio, apri la chat", "open_chat"),
    ("Chat", "open_chat"),
    ("Fammi scrivere", "open_chat"),
    ("Voglio scrivere", "open_chat"),
    ("Mostra la chat", "open_chat"),
    ("Apri la finestra della chat", "open_chat"),
    ("Chiudi la chat", "close_chat"),
    ("Chiudi chat", "close_chat"),
    ("Chiudi la finestra della chat", "close_chat"),
    ("Nascondi la chat", "close_chat"),
    ("Claudio, chiudi la chat per favore", "close_chat"),
    ("Ora spegniti", "off"),
    ("Claudio, chiuditi.", "shutdown"),  # 25/10
    ("Chiuditi pure", "shutdown"),
    ("Ora chiuditi", "shutdown"),
    ("Puoi chiuderti?", "shutdown"),
    ("Claudio, esci dal programma.", "shutdown"),
    # the bar on the screen (exact phrases only)
    ("Barra", "show_bar"),
    ("Claudio, barra.", "show_bar"),
    ("Mostra la barra", "show_bar"),
    ("Claudio, mostra la barra.", "show_bar"),
    ("Mostra la barra per favore", "show_bar"),
    ("Togli la barra", "hide_bar"),
    ("Claudio, togli la barra.", "hide_bar"),
    ("Rimuovi la barra", "hide_bar"),
    ("Leva la barra", "hide_bar"),
    ("Togli la barra per favore", "hide_bar"),
    ("Rimpicciolisci la barra", "smaller_bar"),
    ("Claudio, rimpicciolisci la barra.", "smaller_bar"),
    ("Diminuisci la barra", "smaller_bar"),
    ("Claudio, diminuisci la barra.", "smaller_bar"),
    ("Rimpicciolisci la barra per favore", "smaller_bar"),
    ("Ingrandisci la barra", "bigger_bar"),
    ("Claudio, ingrandisci la barra.", "bigger_bar"),
    ("Aumenta la barra", "bigger_bar"),
    ("Claudio, aumenta la barra.", "bigger_bar"),
    ("Ingrandisci la barra per favore", "bigger_bar"),
    # system: on ("accenditi", exact phrases only)
    ("Claudio, accenditi.", "on"),
    ("Riaccenditi", "on"),
    ("Accenditi pure", "on"),
    ("Puoi accenderti?", "on"),
    ("Torna ad ascoltare", "on"),
    ("Claudio, smetti di ascoltare.", "off"),
    ("Chiudi", "close_panel"),  # alone; "Chiudi Chrome" is Claude's
    ("Claudio, chiudi.", "close_panel"),
    ("Chiudi!", "close_panel"),
    ("Hey Claudio, chiudi", "close_panel"),
    ("Chiudi, per favore.", "close_panel"),
    ("Espandi", "expand_bar"),
    ("Claudio, espandi.", "expand_bar"),
    ("Espandi la barra", "expand_bar"),
    ("Claudio, espandi la barra.", "expand_bar"),
    ("Espandi la barra, per favore", "expand_bar"),
    ("Claudio, apri la barra.", "expand_bar"),  # 22/12: the conversation, like the icon
    ("Claudio, apri barra.", "expand_bar"),
    ("Claudio, chiudi la barra.", "close_bar"),
    ("Chiudi la barra", "close_bar"),
    ("Chiudi barra", "close_bar"),
    ("Chiudi la barra per favore", "close_bar"),
    ("Hey Claudio, chiudi la barra", "close_bar"),
]

NEGATIVE = [
    "Scrivi una mail a Marco e poi chattiamo",
    "Che cos'è ChatGPT?",
    "Spegni",  # close to "spegniti", but shutting down needs the exact phrase
    "Spegniti il...",
    "La barra.",  # "chiudi la barra" with its verb lost (22/12, twice): never "barra"
    "Ok, la barra.",
    "Claudio, la barra.",
    "La bbarra.",  # by sound too
    "Spegni la luce",
    "Pausa",
    "Prenota un volo per Roma",
    "Apri il frigorifero",
    "Apri Spotify",
    "Che tempo fa domani?",
    "Chiudi Chrome",
    "Raccontami una barzelletta",
    "Apri la porta",
    "Chi è il presidente della Repubblica?",
    "Scrivi una mail a Marco",
    "",
    "Sì",
    "Grazie",
    "Chiuditi di dieci",  # an exact-only command followed by a number
    "Spegniti tre volte",
    # the command's verb was not heard: never its opposite (14-15/11)
    "Claudio KD, Blocco note.",
    "Claudio Chiedi, Blocco note.",
    "Claudio, chiudi la cartella Download.",
    # the bar of another program, or no bar at all
    "Chiudi la barra laterale",
    "Togli la barra laterale",
    "Mostra la barra degli strumenti",
    "Barra spaziatrice",
    "Togli la chat di WhatsApp",
    "Espandi la chat di gruppo",
    "Mostra la barca",
    "Ingrandisci",
    "Rimpicciolisci la finestra",
    "Claudio, dimmi la finestra della chat",  # not close_chat, nor the next one (open_chat)
]


@pytest.mark.parametrize(("text", "command_id"), POSITIVE)
def test_positive(matcher: CommandMatcher, text: str, command_id: str) -> None:
    match = matcher.match(text)
    assert match is not None, f"nessun comando per {text!r}"
    assert match.command.id == command_id


@pytest.mark.parametrize("text", NEGATIVE)
def test_negative(matcher: CommandMatcher, text: str) -> None:
    assert matcher.match(text) is None


def test_an_exact_phrase_written_with_its_article_is_still_a_command() -> None:
    own = Command(id="own", phrases=("la mia musica",), action="keys", exact=True)
    found = CommandMatcher([own]).match("Claudio, la mia musica.")
    assert found is not None and found.command is own


@pytest.mark.parametrize(
    ("text", "command_id"),
    [("Lo stop.", "stop"), ("Il basta.", "stop"), ("La spegniti.", "off"), ("L'accenditi.", "on")],
)
def test_an_article_in_front_never_loses_a_stop_or_a_switch(
    matcher: CommandMatcher, text: str, command_id: str
) -> None:
    match = matcher.match(text)
    assert match is not None and match.command.id == command_id


def test_only_the_word_bar_moves_the_bar() -> None:
    bars = [c for c in load_commands(COMMANDS_FILE) if c.action == "bar"]
    assert len(bars) == 4
    for command in bars:
        assert command.exact
        assert command.level == 1
        assert all({"barra", "chat"} & set(phrase.split()) for phrase in command.phrases)


def test_closing_the_chat_again_closes_the_conversation(matcher: CommandMatcher) -> None:
    """Not `close_bar`: that one does nothing without the graphics."""
    match = matcher.match("Richiudi la chat.")
    assert match is not None and match.command.id == "close_chat"


def test_claudio_calls_it_the_chat() -> None:
    """The user's choice (23/12). He may say either word."""
    for command in load_commands(COMMANDS_FILE):
        said = (command.reply, command.confirm, *map(str, command.params.values()))
        assert not any("barra" in words.lower() for words in said), command.id


@pytest.mark.parametrize(
    "verb",
    [
        *("togli", "rimuovi", "leva", "rimpicciolisci", "diminuisci"),
        *("ingrandisci", "aumenta", "rimetti", "espandi"),
    ],
)
def test_chat_and_bar_are_the_same_word(matcher: CommandMatcher, verb: str) -> None:
    chat, bar = (matcher.match(f"Claudio, {verb} la {word}.") for word in ("chat", "barra"))
    assert chat is not None and bar is not None and chat.command is bar.command


def test_every_command_has_five_variants() -> None:
    counts: dict[str, int] = {}
    for _, cid in POSITIVE:
        counts[cid] = counts.get(cid, 0) + 1
    assert all(n >= 5 for n in counts.values()), counts
    assert len(POSITIVE) + len(NEGATIVE) >= 60


def test_number_is_extracted(matcher: CommandMatcher) -> None:
    match = matcher.match("Alza il volume di 10")
    assert match is not None and match.number == 10


def test_exact_match_scores_100(matcher: CommandMatcher) -> None:
    match = matcher.match("Apri Chrome")
    assert match is not None and match.score == 100


def test_duplicate_phrase_across_commands_is_rejected(tmp_path: Path) -> None:
    f = tmp_path / "c.toml"
    f.write_text(
        '[[command]]\nid="a"\nphrases=["apri x"]\naction="open_app"\n'
        '[[command]]\nid="b"\nphrases=["Apri la X"]\naction="open_app"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ambigua"):
        CommandMatcher(load_commands(f))


def test_duplicate_id_is_rejected(tmp_path: Path) -> None:
    f = tmp_path / "c.toml"
    f.write_text('[[command]]\nid="a"\nphrases=["x"]\naction="t"\n' * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicato"):
        load_commands(f)


def test_keywords_gate_fuzzy_matches(tmp_path: Path) -> None:
    f = tmp_path / "c.toml"
    f.write_text(
        '[[command]]\nid="t"\nphrases=["che ore sono"]\nkeywords=["Ore"]\naction="tell_time"\n',
        encoding="utf-8",
    )
    (cmd,) = load_commands(f)
    assert cmd.keywords == frozenset({"ore"})
    matcher = CommandMatcher([cmd], threshold=75)
    assert matcher.match("che ora sono") is None  # close, but no keyword
    match = matcher.match("che ore sono?")
    assert match is not None and match.score == 100.0
    assert matcher.match("che ore son") is not None  # fuzzy, with the keyword


@pytest.mark.parametrize(
    ("text", "command_id"),
    [("stop", "stop"), ("play", "media_play_pause"), ("chat", "open_chat")],
)
def test_italian_loanwords_still_match(matcher: CommandMatcher, text: str, command_id: str) -> None:
    match = matcher.match(text)
    assert match is not None and match.command.id == command_id


@pytest.mark.parametrize("text", ["skip", "quit"])
def test_english_only_words_find_nothing(matcher: CommandMatcher, text: str) -> None:
    assert matcher.match(text) is None


# Measured 15/11: the verbs to keep are at 71 or more, those to drop at 67 or less.
@pytest.mark.parametrize(
    ("heard", "verb", "expected"),
    [
        ("apre", "apri", True),
        ("kiudi", "chiudi", True),
        ("ambasso", "abbassa", True),
        ("chiudere", "chiudi", True),
        ("alzi", "alza", True),
        ("chiedi", "apri", False),
        ("KD", "apri", False),
        ("chiudi", "apri", False),
        ("alza", "abbassa", False),
        ("accendi", "spegni", False),
        ("chiede", "chiudi", False),
    ],
)
def test_verb_min_separates_the_pairs_measured_on_15_11(
    matcher: CommandMatcher, heard: str, verb: str, expected: bool
) -> None:
    command = Command(id="x", phrases=(f"{verb} la cosa",), action="noop")
    assert matcher.verb_heard(f"Claudio, {heard} la cosa.", command) is expected


def test_a_word_split_by_whisper_still_carries_the_verb(matcher: CommandMatcher) -> None:
    assert matcher.verb_heard("Claudio, a prick roam", matcher.command("open_chrome"))  # sound
    # "ap" and "ri" are 67 from "apri" each: only the two joined carry the verb
    assert matcher.verb_heard("Claudio, ap ri chrome", matcher.command("open_chrome"))


def test_volume_up_and_down_never_swap(matcher: CommandMatcher) -> None:
    assert matcher.match("Volume giù.").command.id == "volume_down"
    assert matcher.match("Volume su.").command.id == "volume_up"
    assert matcher.match("Alza il volume.").command.id == "volume_up"


# Fuzzy, not exact (measured 15/11: 90.9 to 94.4): the opposite pairs keep their side.
@pytest.mark.parametrize(
    ("text", "command_id"),
    [
        ("Alzo il volume.", "volume_up"),
        ("Abbassi il volume.", "volume_down"),
        ("Brano successiva.", "media_next"),
        ("Brani precedente.", "media_previous"),
        ("Canzone successivo.", "media_next"),
        ("Canzoni precedente.", "media_previous"),
    ],
)
def test_fuzzy_opposites_never_swap(matcher: CommandMatcher, text: str, command_id: str) -> None:
    match = matcher.match(text)
    assert match is not None and match.score < 100
    assert match.command.id == command_id


@pytest.mark.parametrize(
    "text",
    [
        "Non aprire la cartella Download",
        "Dai, non aprire la cartella Download!",
        "Non aprire la calcolatrice",
        "Non abbassare il volume",
        "Claudio, non chiudere la finestra.",
        "Ti ho detto di non aprire la cartella Download.",
    ],
)
def test_a_not_that_no_command_has_goes_to_claude(matcher: CommandMatcher, text: str) -> None:
    assert matcher.match(text) is None


@pytest.mark.parametrize(
    ("text", "command_id"),
    [
        ("No, apri la cartella Download", "open_downloads"),
        ("Chiudi la finestra, no", "close_window"),
        ("Non ho capito.", "repeat"),
        ("Non ho capitto.", "repeat"),  # near, and the "non" is the command's
        ("Claudio, non parlare.", "stop"),
        ("Non aprire la calcolatrice. Claudio, stop.", "stop"),
    ],
)
def test_a_no_or_the_commands_own_not_change_nothing(
    matcher: CommandMatcher, text: str, command_id: str
) -> None:
    match = matcher.match(text)
    assert match is not None and match.command.id == command_id
