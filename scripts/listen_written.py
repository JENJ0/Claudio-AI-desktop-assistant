"""Six written sentences as the online voice says them (tts/written.py), to be heard once: a long
number, a time, a percentage, brackets, a code name, "C#". Without --speak it only prints them:
no request, no sound.

  uv run python scripts/listen_written.py
  uv run python scripts/listen_written.py --speak            # about 80 credits, estimate
  uv run python scripts/listen_written.py --speak --only 5   # one of them again
"""

from __future__ import annotations

import argparse
import logging
import sys

import numpy as np

from claudio.tts.written import spoken

SENTENCES = (
    "Il totale giusto è 75.767, non 1.234.567.",
    "Sono le 14:35, il 1° gennaio la riunione è alle 9:05.",
    "Siamo al 50% del budget: hai speso 3,5 €.",
    "Adesso prendi Length (senza parentesi) e chiama Trim().",
    "Usa StringSplitOptions.RemoveEmptyEntries dentro Program.cs.",
    "In C# scrivi testo.Split, amico, e salva nel file .env.",
)
CREDITS_PER_CHAR = 16 / 78  # measured on 14/11


class NoFallback:
    """Only the online voice is on trial: another one speaking for it would mislead."""

    sample_rate = 24000

    def synthesize(self, text: str) -> np.ndarray:
        raise SystemExit("La voce online non ha risposto: vedi la riga del log qui sopra.")


def show(chosen: list[int]) -> None:
    for n in chosen:
        print(f"{n}. chat: {SENTENCES[n - 1]}\n   voce: {spoken(SENTENCES[n - 1])}")
    chars = sum(len(spoken(SENTENCES[n - 1])) for n in chosen)
    print(f"\n{chars} caratteri, circa {chars * CREDITS_PER_CHAR:.0f} crediti (stima)")


def speak(chosen: list[int]) -> None:
    from claudio.__main__ import make_elevenlabs
    from claudio.audio.player import AudioPlayer
    from claudio.config import load_settings

    settings = load_settings()
    synth = make_elevenlabs(settings, NoFallback())
    if synth is None:
        raise SystemExit("ELEVENLABS_API_KEY manca in .env: vedi .env.example")
    player = AudioPlayer(settings.audio.output_sample_rate, settings.audio.output_device)
    player.start()
    try:
        for n in chosen:
            input(f"\nInvio per sentire la {n}: {SENTENCES[n - 1]} ")
            synth.begin_reply()
            player.write(synth.synthesize(spoken(SENTENCES[n - 1])), synth.sample_rate)
            print(f"   {synth.last_cost} crediti")
    finally:
        player.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--speak", action="store_true", help="falle dire alla voce online")
    parser.add_argument("--only", type=int, nargs="+", choices=range(1, len(SENTENCES) + 1))
    args = parser.parse_args()
    chosen = args.only or list(range(1, len(SENTENCES) + 1))
    show(chosen)
    if args.speak:
        logging.basicConfig(level=logging.WARNING, format="%(message)s")
        speak(chosen)
    return 0


if __name__ == "__main__":
    sys.exit(main())
