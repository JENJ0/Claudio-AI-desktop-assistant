import logging

import pytest

from claudio.tts import spoken_text
from claudio.tts.loanwords import UnknownWords
from claudio.tts.spoken_text import to_spoken_it
from claudio.tts.stress_it import StressLexicon

NO_STRESS = StressLexicon()  # the text alone, without the accents of mark_stress


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("Batteria al 35%.", "Batteria al trentacinque per cento."),
        ("Costa 5 €, anzi €12.", "Costa cinque euro, anzi dodici euro."),
        ("Fuori ci sono 18°C.", "Fuori ci sono diciotto gradi."),
        ("Il PC e la TV.", "Il pi ci e la ti vu."),
        ("Ti mando il PDF, OK?", "Ti mando il pi di effe, okay?"),
        ("Collega la chiavetta USB.", "Collega la chiavetta u esse bi."),
        ("BASTA, ho detto NO!", "basta, ho detto no!"),
        ("Fatto **subito**, capo. 😎", "Fatto subito, capo."),
        ("- primo punto", "primo punto"),
        ("Guarda [qui](https://example.com) o www.sito.it", "Guarda qui o il link"),
        ("Rock & roll", "Rock e roll"),
        ("3 + 4 = 7", "tre più quattro uguale sette"),
        ("Aspetta… ecco.", "Aspetta... ecco."),
        ("Sono le 10:30.", "Sono le dieci e trenta."),
        ("Un testo normale, senza nulla.", "Un testo normale, senza nulla."),
    ],
)
def test_text_becomes_italian_words(text: str, spoken: str) -> None:
    assert to_spoken_it(text, stress=NO_STRESS) == spoken


def test_a_snake_case_name_keeps_its_underscores() -> None:
    assert to_spoken_it("il file note_spesa.txt") == "il file note_spesa.txt"


def test_respellings_win_over_the_acronym_rule_and_keep_other_words() -> None:
    from claudio.tts.spoken_text import respell

    words = {"PC": "pi-ci", "file": "fàil"}
    assert to_spoken_it("Il PC ha tre file, anzi tre FILE.", words) == (
        "Il pi-ci ha tre fàil, anzi tre fàil."
    )
    assert respell("profile e pc-gaming", words) == "profile e pc-gaming"  # whole words only
    assert respell("niente", {}) == "niente"


def test_the_default_config_respells_the_words_the_user_heard_wrong() -> None:
    from claudio.config import DEFAULT_CONFIG, load_settings

    words = load_settings(DEFAULT_CONFIG).tts.jack_words
    assert {"PC", "file", "download", "Claude", "desktop"} <= set(words)
    assert to_spoken_it("Sul Desktop di Claude", words) == "Sul dèsk-top di clòdd"
    assert {"chat", "team", "on", "off"} <= set(words)  # The user took every proposal (31/10)


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("Cerco il nome.Nessuna cartella.", "Cerco il nome. Nessuna cartella."),
        ("dentro UNIVERSITA'. Aperta TESI", "dentro università. Aperta tesi"),
        ("la cartella PROGETTI sul Desktop", "la cartella progetti sul Desktop"),
        ("Aspetta un po' e vedrai.", "Aspetta un pò e vedrai."),
        ("l'acqua e dell'amico", "l'acqua e dell'amico"),
        ("Visita www.Sito.it", "Visita il link"),
    ],
)
def test_text_from_real_replies(text: str, spoken: str) -> None:
    assert to_spoken_it(text, stress=NO_STRESS) == spoken


def test_jack_writes_the_accent_on_the_sdrucciole() -> None:
    assert to_spoken_it("Amico, accenditi e chiudi Chrome.") == (
        "Amico, accènditi e chiudi Chrome."
    )
    assert to_spoken_it("Il socio è qui.") == "Il socio è qui."  # "sòcio" was heard "soccio"
    assert to_spoken_it("Sono le 13.") == "Sono le tredici."  # number words are left alone
    assert to_spoken_it("Sono le tredici.") == "Sono le tredici."  # also typed in letters


def test_the_users_table_wins_over_the_accents() -> None:
    assert to_spoken_it("Abitano qui.") == "Àbitano qui."
    assert to_spoken_it("Abitano qui.", {"abitano": "abitano"}) == "abitano qui."


def test_words_jack_may_misread_are_logged(monkeypatch, caplog) -> None:
    monkeypatch.setattr(spoken_text, "UNKNOWN", UnknownWords({"chat": "ciàt"}))
    with caplog.at_level(logging.INFO, logger="claudio.tts.loanwords"):
        to_spoken_it("Il PDF del subprime è in chat sul desktop.", {"desktop": "dèsk-top"})
    assert spoken_text.UNKNOWN.seen == {"subprime", "chat"}


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("Apro Claude.", "Apro clòdd."),  # "clòd." was heard "clado" 2 times in 5
        ("Apro Claude", "Apro clòdd"),  # the end of a piece is the end of a sentence
        ("Vai su **Claude**!", "Vai su clòdd!"),
        ("Chiedo a Claude, amico.", "Chiedo a clòd, amico."),  # inside the sentence
        ("Leggo Claude.ai ora.", "Leggo clòd.ai ora."),  # a dot that ends no sentence
        ("Inserisci la password.", "Inserisci la pàssuord."),  # after a consonant: as written
        ("Apro Chrome.", "Apro cròm."),  # m is not a plosive
    ],
)
def test_a_respelling_that_ends_the_sentence_is_closed(text: str, spoken: str) -> None:
    from claudio.config import DEFAULT_CONFIG, load_settings

    assert to_spoken_it(text, load_settings(DEFAULT_CONFIG).tts.jack_words) == spoken


def test_closed_doubles_only_a_plosive_after_a_vowel() -> None:
    from claudio.tts.spoken_text import closed

    assert [closed(w) for w in ("clòd", "dèsk-top", "becàp", "èpp", "pàssuord", "cròm")] == [
        "clòdd",
        "dèsk-topp",
        "becàpp",
        "èpp",
        "pàssuord",
        "cròm",
    ]
