"""The written text of a reply (the chat) as the voice says it: numbers, symbols and code."""

from __future__ import annotations

import pytest

from claudio.config import DEFAULT_CONFIG, load_settings
from claudio.tts.fixed import fixed_replies
from claudio.tts.written import say_words, spoken


@pytest.mark.parametrize(
    ("written", "said"),
    [
        # numbers
        ("Il totale è 75.767.", "Il totale è settantacinquemila settecentosessantasette."),
        ("Sono 75767 righe", "Sono settantacinquemila settecentosessantasette righe"),
        ("Fa 1.234.567, amico", "Fa un milione duecentotrentaquattromila cinquecentosessantasette,"
         " amico"),
        ("Fa 1.500,50 €.", "Fa mille cinquecento virgola 50 euro."),
        ("Misura 3,5 e 3,05", "Misura 3 virgola 5 e 3 virgola zero 5"),
        ("Fuori ci sono -5°C.", "Fuori ci sono meno 5 gradi."),
        # times and dates
        ("Sono le 14:35.", "Sono le 14 e 35."),
        ("Alle 9:05 o alle 15:00?", "Alle 9 e 5 o alle 15?"),
        ("Il 18/10/2026, alle 8", "Il 18 ottobre 2026, alle 8"),
        # symbols and units
        ("Siamo al 50%!", "Siamo al 50 per cento!"),
        ("Siamo al 50 %, 12,5%", "Siamo al 50 per cento, 12 virgola 5 per cento"),
        ("Costa €20 o $3,50.", "Costa 20 euro o 3 virgola 50 dollari."),
        ("Pesa 16 GB, va a 90 km/h", "Pesa 16 giga, va a 90 chilometri orari"),
        ("Schermo 1920x1080", "Schermo 1920 per 1080"),
        ("Testo & voce", "Testo e voce"),
        ("2+2=4", "2 più 2 uguale 4"),
        # code
        ("Ripulisci Program.cs.", "Ripulisci Program punto cs."),
        ("Mettila nel file .env.", "Mettila nel file punto env."),
        ("Usa StringSplitOptions.RemoveEmptyEntries),",
         "Usa String Split Options punto Remove Empty Entries),"),
        ("Scrivi testo.Split((char[]?)null, x)", "Scrivi testo punto Split char null, x)"),
        ("La funzione len() in C# è facile", "La funzione len in C sharp è facile"),
        ("Hai provato len()?", "Hai provato len?"),
        ("Se x != null", "Se x diverso da null"),
        ("Cambia long_end_silence_ms", "Cambia long end silence ms"),
        ("È la v0.5.0.", "È la v0 punto 5 punto 0."),
        ("Python 3.12 e 192.168.1.1", "Python 3 punto 12 e 192 punto 168 punto 1 punto 1"),
    ],
)  # fmt: skip
def test_what_the_voice_says(written: str, said: str) -> None:
    assert spoken(written) == said


@pytest.mark.parametrize(
    "text",
    [
        "Apri WhatsApp e PowerShell, amico.",
        "Gli U.S.A. e la S.p.A. restano, ecc.",
        "Prendi Length (senza parentesi).",
        "Nel 2026 ho aperto 1 file, 14 cartelle e 0 finestre...",
        "Perché? Sì: è così; punto!",
        "Vedi https://www.sito.it/pagina.html ora",
        "Chiama 3331234567 o 0432123456",
        "",
        "  due  spazi ",
    ],
)
def test_ordinary_text_is_not_touched(text: str) -> None:
    assert spoken(text) == text


def test_the_fixed_replies_are_said_as_they_are() -> None:
    """Their recordings are found by their text: a changed one would be paid again."""
    for reply in fixed_replies(load_settings(DEFAULT_CONFIG)):
        assert spoken(reply) == reply


def test_every_written_word_has_its_own_words() -> None:
    assert say_words(["Usa", "Program.cs", "al", "50", "%"]) == [
        "Usa",
        "Program punto cs",
        "al",
        "50",
        "per cento",
    ]
