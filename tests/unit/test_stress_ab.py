import sys

from claudio.config import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import stress_ab


def test_each_word_is_said_as_written_and_with_its_accent() -> None:
    jobs = stress_ab.make_jobs(["pronomi", "piane"], {})
    accenditi = [j for j in jobs if j["word"] == "accenditi"]
    assert [(j["arm"], j["text"]) for j in accenditi] == [
        ("scritta", "Amico, ho detto: accenditi. Chiaro?"),
        ("accentata", "Amico, ho detto: accènditi. Chiaro?"),
    ]
    amico = [j for j in jobs if j["word"] == "amico"]
    assert [j["arm"] for j in amico] == ["uguale"]  # a piana: mark_stress leaves it
    assert len({j["name"] for j in jobs}) == len(jobs)


def test_what_whisper_heard_in_place_of_the_word() -> None:
    sentence = "Amico, ho detto: accènditi. Chiaro?"
    assert stress_ab.heard_as("accenditi", sentence, "Amico, ho detto accendete. Chiaro?") == (
        "accendete"
    )
    assert stress_ab.heard_as("accenditi", sentence, "Amico ho detto accenditi chiaro") == (
        "accenditi"
    )
    assert stress_ab.heard_as("accenditi", sentence, "Amico, ho detto. Chiaro?") == "(niente)"
