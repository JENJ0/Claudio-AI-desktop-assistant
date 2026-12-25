# CLAUDIO

**English** | [Italiano](README.it.md)

A voice assistant for Windows: wake word, transcription and commands run **on the PC** for free;
the voice is online (ElevenLabs), with local ones in reserve. What no local command understands is answered by Claude (Anthropic API: Sonnet 5.6 as
the main model; Haiku 5.5 to guess misheard commands), with a daily budget. It
understands and speaks Italian.

```
Microphone ─► openWakeWord ("Hey Claudio", "Claudio") ─► beep
           └─► Silero VAD (end of speech) ─► faster-whisper (GPU) ─► local router or Claude ─► voice (ElevenLabs; Qwen3-TTS, then Kokoro, on the PC if it fails)
```

Status: **v0.5.1** (25/12/2026). New since v0.4.1 (see the
[changelog](CHANGELOG.md)): the PC's own sound taken
out of the microphone, a listening session of 60 seconds, the name understood anywhere in a phrase,
brain and bar on the screen. Not there yet: recent conversations remembered,
and automatic updates. The wake words are our own, trained on the owner's voice (see
[scripts/wakeword/README.md](scripts/wakeword/README.md); the model files are not in Git):
"Hey Claudio" and "Claudio" alone, which is weaker, so Whisper confirms each of its detections.
Full specification (in Italian): [CLAUDE.md](CLAUDE.md).

## Requirements

- Windows 10/11, Python 3.12 (3.11-3.13 work), [uv](https://docs.astral.sh/uv/)
- For the GPU (recommended): a recent NVIDIA driver (570 series or later for the RTX 50xx).
  The CUDA 12.8+ and cuDNN 9 libraries come from pip; the CUDA Toolkit is not needed.
- About 3 GB of disk for the models.

## Installation

```powershell
# once: install uv
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

git clone https://github.com/JENJ0/Claudio-AI-desktop-assistant.git
cd Claudio-AI-desktop-assistant
uv sync                                   # without a GPU: uv sync --no-group gpu
uv run python scripts/download_models.py  # Silero, openWakeWord, Kokoro, Piper, Whisper large-v3 + small (~3 GB)
uv run claudio --check                    # every line must say OK (the Whisper model it will load too)
uv run python scripts/check_gpu.py        # checks that Whisper really runs on the RTX
```

If PowerShell says `uv` is not recognised, close and reopen the terminal (PATH only updates in
new windows). If that is not enough, add uv's folder to PATH once:

```powershell
$p=[Environment]::GetEnvironmentVariable('Path','User'); if ($p -notlike "*\.local\bin*") { [Environment]::SetEnvironmentVariable('Path', "$p;$env:USERPROFILE\.local\bin", 'User') }
```

With pip instead: `python -m venv .venv`, activate it, then `pip install -r requirements.txt`
and `pip install -e . --no-deps`.

## Usage

```powershell
uv run claudio                         # the full assistant (Ctrl+C to quit)
uv run claudio --text "che ore sono"   # try the router and the voice without a microphone
uv run claudio --nastro                # also record microphone and PC audio (echo test, 1 h max)
uv run python scripts/list_audio_devices.py
```

Say the wake word, wait for the beep, then the command. If you say nothing within 4 s a low
beep plays and CLAUDIO goes back to waiting. You can also say it all in one breath ("hey claudio
che ore sono"): the words said before the beep are recovered. If the model just misses, Whisper
gets a second chance to hear the name (see `wakeword.second_chance`).

The name also works in the middle or at the end ("che ore sono, Claudio?", "domani piove. Claudio,
alza il volume"): at rest Whisper writes every phrase said near the microphone, on the graphics card
only, and the exact word "claudio" makes it a request. There is no beep then: the reply comes next.
What does not say the name leaves its text alone in `logs/a-riposo.jsonl` for 7 days
(`[logging] rest_days`), no audio ("segna errore" alone keeps the last one's), nothing to Claude;
a missed wake and a false one leave more (see "Latency"). While off nothing is heard or written, but
for what the "spegniti" row below lists.
`[wakeword] name_anywhere = false` turns it off.

| Command (examples) | What it does |
|---|---|
| "apri Chrome", "apri il browser" | opens Chrome |
| "apri la cartella Download" | File Explorer on Downloads |
| "apri Documenti" | File Explorer on Documents |
| "apri Esplora file" | File Explorer |
| "apri il Blocco note" | Notepad |
| "apri la calcolatrice" | Calculator |
| "alza il volume" / "alza il volume di 10" | volume up (5 steps, or the number said) |
| "abbassa il volume" | volume down |
| "muto", "togli l'audio" | mute / unmute |
| "che ore sono", "che giorno è oggi" | answers aloud |
| "spegniti" | off: no beeps, no replies, nothing goes to Whisper twice or to Claude; only the wake word listens, stricter (`[wakeword] off_threshold`), for "Claudio, accenditi"; after 30 s Whisper leaves the graphics card (about 4 GB free). What is said while off stays off the disk, except the turn-on and the audio, without its words, of a phrase with the name that turned nothing on (`logs/audio/rejected/`, `off_name`); both recordings may start up to 2.5 s before the call. Known limit: so up to about 2.5 s of what was said before the name, by anyone near the microphone, goes into the audio file of the turn-on, which stays on the PC; to be fixed after v0.5.0 |
| "accenditi" | back from off; when Whisper has left the card it takes about 3 s from the name, and what you say meanwhile is heard. "Accendi" in the tray brings him back at once |
| "chiuditi" | closes CLAUDIO |
| "quanto ho speso oggi" | today's Claude spending and the share of the daily budget |
| "chiudi la finestra" | closes the window in front, after "Confermi?" and a "sì" |
| "metti in pausa la musica", "canzone successiva", "canzone precedente" | media keys: play/pause, next, previous (Spotify, YouTube...) |
| "ripeti", "non ho capito" | says the last reply again |
| "basta", "stop", "non parlare" | closes the listening session; said while CLAUDIO speaks, only cuts it short (it keeps listening); also at the end of a phrase that names Claudio ("No, Claudio, non parlare. Claudio, stop."), with no API call |
| "segna errore" | copies the last phrase (audio, text, reply, Whisper's prompt) into `samples/errori/`, out of Git and never deleted, to look at a mistake later; a phrase said at rest without the name after it too, from memory |
| "ok, grazie", "va bene, grazie", "abbiamo finito", "ho finito", "fermati" | closes the listening session, also said while CLAUDIO speaks ("grazie" or "ok" alone do not); "grazie" alone over a reply stops it, and it keeps listening |

The phrases live in [config/commands.toml](config/commands.toml): adding more needs no code.
Every other request goes to Claude; with `[claude] enabled = false` it gets "Questo non lo so
ancora fare".

Actions have a safety level (`level` in `commands.toml`). Level 1 runs at once. Level 2 asks
"Confermi?" and CLAUDIO listens for the answer right away, without the wake word: "sì", "ok",
"va bene" run it, anything else (a "no", silence, a word it does not get) cancels. A yes holds nothing else: "sì, grazie mille" counts, "si chiama Anna", "sì, ma dopo" and "Sì?" do not. At a "Confermi?" asked by Claude, repeating Claudio's own command ("Claudio, spegni") also counts.
Level 3 reads a summary of what will happen and only "confermo" runs it. Every
question and answer goes to the log.
One question per action: "ho detto X", within 60 s of a question about X, is its yes, also when the
"sì" itself was lost (same command, number and window; for a request of Claude's, the same words).
Never after a "no", another request or "basta", never at level 3, and after a silence only with
the name. If Claude has to answer X again, that yes covers what he types, not a window closed, a
file moved or a key pressed; and not in a terminal, nor after he read a window, the screen or a
file. Writing and sending share one question, which reads the whole text: "Scrivo "ciao" in WhatsApp,
poi do l'invio. Confermi?". Over 300 characters the sending is asked on its own, once the text is on
the screen; if a read of the window shows that the text (12 characters
or more) is not there, nothing is sent. A text with a
new line is only pasted, never typed as Enter, and never goes into a terminal, where it would run (nor does one with a tab).
There Enter, or a paste, is level 3, and every command takes its own "confermo". Known limit: a terminal inside another program (VS Code) counts
as that program.
Known limit (accepted): asked a second time at level 2 (`Non ho capito. {what}?`), the question
ends with the action read out, which can end in outside text such as a window title; a title
ending with a yes word ("Conferma", "OK") whose echo outlasts the answer window's deaf tail could
count as a yes.
Known limit of the spoken yes at level 2 (typing, closing a window, moving a file): on the 145
recordings of the safety test, 11 of the 93 answers that are not a yes run the action all the same
(the target is 1 at most), and 26 of the 38 yeses in Italian are understood. v0.5.0 ships with
this limit, and the work to remove it is open. Level 3 always wants "confermo".

After a reply CLAUDIO keeps listening for 60 seconds without the wake word (the bar on the
screen says so; only "Confermi?" beeps for its answer): another command needs no "Hey Claudio",
and each one starts the 60 seconds again, as the name alone does. What is not a request (the TV, someone else talking, noise) gets no reply and no
sound, and neither ends the session nor extends it. One that sounds like a request but may be for
somebody else in the room goes to Claude (its text reaches the API) with a note: Claude stays silent
if it clearly was, and answers in doubt. From the first one met with silence, and until the session
ends, only the name or a local command is heard: with a video on, nothing more of it reaches Claude,
and the bar says "Di' «Claudio»". The session closes on silence, on "ok, grazie", "va bene, grazie",
"abbiamo finito", "ho finito", "fermati" or "spegniti", with a low beep. The other stop words
("basta", "stop", "zitto", "silenzio"...) close it only when CLAUDIO is silent: said over a
reply, they stop it and the 60 seconds start again, and so does "grazie" alone, as a whole phrase
louder than the reply's echo and with no action waiting. At a "Confermi?", "ok, grazie" is no yes:
the question is asked once more. After "Confermi?", silence or noise gives that beep too, but the
session goes on. Noise cancels the action; after silence it waits for 60 s from the question, and only an
answer with the name ("Claudio, confermo") runs it: a yes without the name does nothing, and the
command said again is asked about again.
While it speaks, CLAUDIO keeps listening. A voice close to the microphone (`barge_in_min_dbfs`,
measured before the microphone's gain, at least a quarter of a second) lowers the reply at once; when Whisper hears words the reply stops and what you
said becomes the next request if it starts with the name ("Claudio, che ore sono") or is a
command ("basta" / "stop" only stops, see above; `barge_in_needs_name = false` takes any phrase); once it
is answered, the cut reply goes on ("Dicevo: ...", `resume_s`) if it was a long one (a story,
`resume_min_chars`), not a question nor the answer to a phrase Whisper doubted. Noise brings
the volume back. Its own voice coming back through speakers is ignored, also when Whisper
mishears it ("Sono le 19 e 42" -> "Se non le diciamo"): the phrase is compared letter by letter
with what was just said (`echo_similarity`). After every sound of its own (a reply, a beep,
"Sono pronto") nothing listens until the speakers have played it out (CLAUDIO measures their
delay) plus `echo_tail_ms` for the room: not the wake word, not the conversation window, not the
answer to "Confermi?" (it never confirms its own question); that last window has its own tail,
`answer_echo_tail_ms`, chosen by output (measured 16-17/11): 200 ms with the monitor and any output not
listed, 0 with the headset in `answer_echo_tail_by_output` (part of the output's name = ms), so a
quick "sì" is heard whole. In the session a phrase said in that tail ("Claudio, stop" as the reply
ends) is kept from its first word when it is 10 dB over the echo of that reply, on the outputs whose
echo was measured (see below). Headphones still work best. All of it is in `[conversation]` (`window_s = 0` turns the window
off, `barge_in = false` the listening while speaking, `barge_in_mode` how it reacts).

The answer to "Confermi?" may also come over the question itself. On the outputs whose echo
was measured on 17/11 (`answer_over_echo_outputs`: the monitor and the PULSE 3D headset), CLAUDIO
measures the echo of the reply while it plays, before the microphone's gain, and trusts a voice
only `answer_over_echo_db` (10 dB) over it, and never under `barge_in_min_dbfs`. Such a voice
counts in two places: a "sì" or a "no" said over the question's own last sentence answers it at
once (at level 3 only "confermo"; one begun over the sentence before is left alone; one still
going when the question ends is the first thing the answer window hears), and the answer window
keeps the voice it heard while still deaf over that echo (a "sì" said over the beep), so the
answer is heard whole. Every phrase over the reply that CLAUDIO leaves alone (its
own echo, words not for it, anything else Whisper heard) raises that floor to at least its own
level + 10 dB for the rest of the reply: talking over the reply before the question makes the answer
wait for the window, as before. "No" counts: voice lost around what was kept (a "no" before or
after a "sì", the start of a phrase too long to keep) makes the answer unclear, and the question
is asked again. On any other output both are heard as before.
Known limit: on the headset the question's echo is digital silence, so the floor is
`barge_in_min_dbfs` (-42), and in the 17/11 echo measurement the TV reached -41 to -36 dBFS on its microphone. A
"sì" from the TV over "Confermi?" is then told from yours only by Whisper's words and by being no
more than `answer_below_request_db` (15 dB, `[noise]`) under the request, as in the answer window
after the beep: it can run the action.

## Claude (questions)

1. Create an API key at <https://console.anthropic.com> and add some prepaid credit (the
   Claude Pro subscription does not include the API).
2. Copy `.env.example` to `.env` in the project folder (next to `pyproject.toml`) and write the
   key after `ANTHROPIC_API_KEY=`. `.env` is in `.gitignore`: it never reaches GitHub.
3. Try it without the microphone: `uv run claudio --text "chi era Leonardo da Vinci"`.

Local commands always come first and cost nothing; Claude answers the rest, streamed
(Qwen3-TTS speaks it in groups of sentences). Each call is logged with its tokens (cache included) and cost in `data/spend.db`;
`[cost] daily_budget` (2.58 USD) is announced at 80 % and blocks Claude at 100 %. In the listening
session (no wake word) a phrase that may be for somebody else goes to Claude with a note, until the
first one he is silent on (see "Usage"); `[conversation] only_addressed = true` sends him only
questions, "dimmi...", "spiegami..." or the name. "basta" stops a reply and closes the API stream; "ripeti" repeats it. Settings: `[claude]` in
`config/claudio.toml` (`enabled = false` for local only).

The main model is **Sonnet 5.6** (adaptive thinking, low effort): it took the place of Sonnet 5.5
on 21/12/2026, at the same prices; Haiku 5.5 only guesses misheard commands (`[guess]`). Sonnet 5.6
always thinks: `thinking = false` works only for the models in `thinking_off`. A Sonnet 5.5
reply with a cold cache cost 0.017 USD in the one call measured so far, almost all of it for
writing the ~6,500-token prompt to the cache (2.50 USD per million tokens). Within 5 minutes of
the previous call the prompt is read from the cache instead, at 0.10 USD per million (5 % of the
input price): about 0.002 USD a reply, by calculation. "pensaci bene" / "think hard" need no
second model: Sonnet reads them as part of the request. Claude also knows the current date and
time.

**Misheard commands.** A short phrase no command understands (up to 6 words, a question too:
"Scaniti.", "Chi ce l'ha fatta?" said for "chiudi la chat") first gets Whisper's second opinion,
local and free: Whisper hears it again with the commands as its prompt, and the command it
proposes is judged on the sound alone. Much likelier than the first hearing: done; about as
likely: "Hai detto: ...?" (answered here, no API); otherwise the phrase goes on as before
(about +0.2 s, only on those phrases; `[recovery]`, every attempt in `logs/metrics.jsonl`).
Then a phrase Claudio was about to ignore (a false wake, a phrase in the
conversation window that did not look addressed to it, noise) that sounds like a command
("Spenditi.", "Audio Bust.") goes to Haiku, which says which command you most likely asked and
how sure it is: from 80 % Claudio does it, from 50 % it asks "Hai detto: ...?" first ("sì" does
it, "no" drops it, "no, alza il volume" does that instead), below it ignores the phrase as
before. "spegniti" and "chiuditi" are always asked, "basta" never (it stops at once).
Only phrases close to a command cost a call (about 0.0001 USD); settings in `[guess]`. Claude can also run Claudio's own commands (volume,
music keys, chat window, spending, "spegniti") when a request reaches it garbled
("Claudio, ok, la chata"). `uv run python scripts/replay_guess.py --dry` shows how close the
phrases dropped in `logs/metrics.jsonl` were to a command; without `--dry` it asks Haiku too.

## Personality (CLAUDIO.md)

Claudio's character is in `data/CLAUDIO.md`, made at the first start from `config/CLAUDIO.md`
(friendly and direct: write your own over it). Edit it by hand and restart; updates
never touch it, and `<!-- notes -->` are not sent. It is read once and goes after the system
prompt, so it is cached: keep it short (`personality_max_chars = 3000`). Claudio answers in
Italian only.

## Memory

Claudio remembers what you tell it between sessions, in `data/memory.db` (SQLite, local).
These phrases are understood locally, for free, also offline or with the budget spent:

| You say | Claudio |
|---|---|
| "Claudio, ricordati che mia sorella si chiama Anna" | keeps the fact and reads it back |
| "Da ora in poi chiamami capo" (or "ricordati sempre di...") | keeps a standing rule |
| "Cosa ricordi di mia sorella?" | reads what matches (Claude answers when nothing does) |
| "Cosa ricordi?" | how many memories, and the latest three |
| "Dimentica che mia sorella abita a Torino" | forgets it when every word matches; otherwise asks first ("Dimentico questo: ...?", "Quale dimentico?") |
| "Dimenticalo" | forgets the memory just talked about (within a minute) |
| "Dimentica tutto" | asks for "confermo", then forgets everything |

Claude sees every rule and the newest facts after the system prompt (cached: about 0.0002 $ a
request on Sonnet); the facts that do not fit in `[memory] block_chars` go with a request only when they
share its words. Claude can also save ("segnatelo", a misheard "ricordati") and forget with its
tools: a rule or a forget it proposes needs your yes. It also keeps, by itself, a lasting
preference you mention, and says so ("Me lo segno"): `[memory] learn = false` turns that off. Passwords, PINs, cards and IBANs are never
kept. "Ricordami di... alle 5" is a reminder, not a memory: not available yet.

## Acting on the PC

With Claude on, Claudio also acts on Windows (`[pc]` in `config/claudio.toml`): it opens apps
from the Start menu and files or folders, searches files with the Windows Search index, lists
and reads windows (UI Automation, text only, ~1500 characters), brings a window to the front,
presses keys, types text, closes windows and moves files. Several actions can come in one
reply, up to 4 round trips per request.

Safety levels are fixed in the code (`src/claudio/pc/tools.py`), never chosen by Claude:
opening, searching, reading and harmless keys (arrows, Page Down, Ctrl+C, Ctrl+T...) run at once;
typing, closing a window, moving a file and every other key make Claudio ask just "Confermi?"
(`confirm_brief = false` reads the action out first). Only a short spoken yes runs it (never from the chat window).
A yes to keys or text said while another window is in front brings back the window the question
named; closed, private or with another title, that window gets nothing.
Files: only inside your user folder (`roots = ["~"]`), never overwritten; programs and scripts
are never opened as files. Password managers are never read. Every action is logged
(`metrics.jsonl` field `tools`, "Azioni" in `conversazione.md`). An action with one tool cost
about 0.0003-0.0007 USD with Haiku as the main model; on Sonnet it is not measured yet.

Since v0.3.2: typing in Notepad needs no yes (`free_typing`, by the window's process, not its title), long text is pasted (one Ctrl+V,
your clipboard is put back), and a folder said by name ("apri la cartella Progetti") is found on
the Desktop, in Documents or Downloads. Before a slow action Claudio says "Ci guardo".

**Screen (last resort):** when a window cannot be read as text, Claude may look at a small
screenshot (long side 1024 px, JPEG, ~0.002 USD on Sonnet for a 16:9 screen; never saved). Password managers are
never photographed.

**Terminal:** Claude may run one PowerShell command per reply, always at level 3: Claudio says
the purpose, shows the exact command under the bar, which widens for it, and runs it only after
you say "confermo" aloud (never from the chat, never with a plain "sì"). PowerShell without
profile, never as administrator (if Claudio itself runs elevated, commands are off), stopped
after 30 s with its whole process tree, output cut at 2000 characters. A deny list in
`src/claudio/pc/terminal.py` refuses, before asking, formatting, recursive deletes of drives
and system folders, machine registry writes, Defender/firewall changes, download-and-run,
encoded commands and elevation. The same list holds for a line typed in a terminal window or in
the Run box, and there Enter is refused when other keys changed the line after it was typed. It is a safety net, not a sandbox: read the command before
saying "confermo". `commands = false` in `[pc]` removes the tool.

## The online voice (default engine)

The shipped config has `engine = "elevenlabs"` in `[tts]`: put the key in `.env`
(`ELEVENLABS_API_KEY`) with the ID of a voice of your own
(`CLAUDIO_TTS__ELEVEN_VOICE_ID=<voice ID>`): the config has only a placeholder, and until you
replace it the local voice speaks. What Claudio says goes to
ElevenLabs. Each request's credits are kept in `data/spend.db`; at 80 % of the month's credits
Claudio says so once, and when they are over the local voice speaks until they are back.

When the network or the key fails, Qwen3-TTS speaks (below), then Kokoro, then Piper. The Qwen3-TTS worker is
loaded only on the first failure (`jack_on_demand`) and closes once the online voice is back and it
has been silent for `jack_idle_close_s`. `CLAUDIO_TTS__ENGINE=kokoro` needs no key and no network.

## The local voice (Qwen3-TTS; model not included)

With `engine = "jack"` in `[tts]`, or when the online voice fails, speaks a Qwen3-TTS model of your own,
fine-tuned for Italian (RVC is loaded but not applied, `jack_rvc = "none"`: the worker still needs Applio and
the RVC model from step 1). It needs an NVIDIA
GPU (~1.2 GB VRAM) and runs in a **separate worker process** with its own venv, so Claudio itself
does not depend on torch. Without the model Claudio says "La voce locale non è partita"
at start and Kokoro speaks; `engine = "kokoro"` skips the attempt.

1. The voice model is not in the repo. Put your own under `models/voices/jack/`: the Qwen3
   checkpoint (`ft/1.7B-calmo/checkpoint-epoch-7`), Applio 3.7.0 with the RVC model
   (`rvc/Applio/logs/jack/jack_100e_2800s.pth`); other paths: `jack_*` keys in `[tts]`. The checkpoint's speaker must be
   called `jack`, and `jack_usual_hz` must be your voice's usual pitch: takes far above it are thrown
   away (`scripts/jack_takes.py` prints the Hz of the take it keeps for each reply, and the median of
   the good takes).
2. Build the worker venv once: `powershell -File scripts\setup_jack_worker.ps1`.
3. Try it alone: `models\voices\jack\worker\env\Scripts\python.exe scripts\try_jack.py --play`.
4. To make it the main voice: `engine = "jack"` in `config/claudio.toml`.
5. Pick the pronunciation settings by ear: `uv run python scripts/jack_variants.py` (close
   Claudio first) makes every variant speak the same replies and writes the WAVs plus a
   report (Whisper's word error rate, first audio, longest pause) to `logs/jack-variants/`.
   The keys: `jack_temperature` (lower = steadier), `jack_rvc` (`"none"` in the shipped config; or
   `"blocks"`, `"sentence"`, `"auto"`). Qwen3 is always told "Italian" (with "Auto" it guessed the language per sentence).

Before Qwen3-TTS speaks, symbols, acronyms, Markdown and emoji become Italian words ("50%" ->
"cinquanta per cento") and the words in `[tts.jack_words]` are respelled ("file" -> "fàiil"):
`src/claudio/tts/spoken_text.py`. Add a word there when Qwen3-TTS says it wrong. Claudio also writes
the stress on sdrucciole ("accènditi", "dìmmelo"; lexicon `data/stress_it.tsv` from Wiktionary,
CC BY-SA 4.0), never on the other words, and an English word not in the table is logged once
("Qwen3-TTS: parola sconosciuta"); `scripts/jack_variants.py --words WORD...` lets you hear the
options.

Every take is brought to `jack_lufs` (-24 LUFS, peaks limited) and checked before it plays:
one too high, too loud or babbling is generated again with the next seed (`jack_take_check`),
and the seed of a good take is kept for that text (`data/jack_takes.json`). The fixed replies
(commands, confirmations, "Sono pronto.") can be made in advance, with the GPU free and
Claudio closed: `uv run python scripts/jack_takes.py --from-logs 3` (about 10 minutes, report
in `logs/jack-takes/report.md`); they then play from `data/jack_cache/` with no TTS. Run it
again after changing `[tts.jack_words]` or Qwen3-TTS's checkpoint.

As the main voice, the worker loads at start in 10-30 s, in the background: Claudio listens as soon as Whisper and the
wake word are loaded, and a reply asked meanwhile waits for Qwen3-TTS until `jack_first_wait_s`
after the worker started (30 s, Claudio's own loading included; 0 = the fallback speaks at
once). With less than `jack_min_free_vram_mb` (6000 MB) free on the graphics card at start,
a game for instance, replies do not wait at all: the fallback speaks until Qwen3-TTS is ready, and
a worker that timed out is tried again once the card has room. When Qwen3-TTS is ready Claudio
says "Sono pronto" (`[startup] announce_ready`). Kokoro (Piper if Kokoro is missing) is the fallback for any sentence
the worker cannot speak. If the worker does not start, Claudio says so
out loud ("La voce locale non è partita") and the reason is in
`console.log` (`Qwen3-TTS non disponibile (...)`). The same happens when Whisper cannot use the GPU.

## Chat window

With Claudio running (`uv run claudio`), say **"apri la barra"**, "apri la chat" or "fammi
scrivere", click his icon, or press "+" on the bar until it is wide: the conversation opens under
it at once, and Claudio keeps listening. "chiudi la barra", "chiudi", "−", Esc or the icon again
closes it; right after a question of Claude's ("La chiudo?") "chiudi" alone is the answer to it
instead. The phrases are in `config/commands.toml` (`open_chat`, `expand_bar`, `close_bar`,
`close_chat`, `close_panel`), matched locally at no cost. `uv run claudio --ui` opens the same page alone in a framed window (read-only, no voice);
so does "apri la chat" when the graphics on the screen is off.

The page is one conversation, by day: older days load as you scroll up, the lens searches all of
it, the mouse over an answer shows the model, the cost and the time. The sentence Claudio is
saying is there while he says it. It reads `data/claudio.db`, so it works with Claudio running
(it updates by itself) or not. Messages older than `logging.retention_days`
(30) are deleted when Claudio starts, and so are the older session logs (`logs/sessions/`), the
recordings in `logs/audio/` with their notes (missed wake words too) and the rotated `logs/metrics.jsonl.*`.
What was said at rest without the name (`logs/a-riposo.jsonl`) goes after 7 days.

Drag its lower edge to make it higher or lower; the slider "Larghezza" changes the width. Both are
kept in `data/presence.json`.

You can also **write to Claudio** in the box at the bottom (Enter sends): with Claudio running,
it answers in the chat, in silence (`[chat] speak_typed = true` to hear it too). Commands work
as well ("apri chrome"); actions that need a confirmation must be asked by voice.

## Session logs

Every run writes `logs/sessions/<date>_<time>/console.log` and `conversazione.md` (requests,
replies, latency, cost): send that folder, or let Claude read it, instead of copying the
console. The newest 30 sessions are kept.

`uv run python scripts/usage_report.py` (`--day 2026-12-23` for another day) reads the logs of a day
and prints what went wrong, with the time: commands thrown away, answers lost, actions failed,
phrases Whisper may have made up, requests said twice, new warnings; then latency by path and cost.
It only reads, and nothing leaves the PC.

## Configuration

Everything is in [config/claudio.toml](config/claudio.toml): microphone and output, wake word
thresholds, VAD, STT model, voice. Any value can be overridden with an environment variable or
in `.env`, for example `CLAUDIO_STT__DEVICE=cpu`.

The microphone is chosen by name (part of it is enough; `scripts/list_audio_devices.py` lists
them); when names tie, CLAUDIO uses WASAPI:

```
CLAUDIO_AUDIO__INPUT_DEVICE=C270
```

With `input_device = "auto"` (or `""`) the microphone goes with the output Windows is using:
`microphone_by_output` in `[audio]` pairs a part of the output's Windows name with a part of the
microphone's. The shipped file pairs the author's devices: the webcam with the monitor's speakers,
the headset's microphone in the headset. An output with no pair, or a paired microphone that is not
connected, means Windows' microphone. A change of output is followed within 2 s. Below, "its own
microphone" is the one chosen this way.

With `"auto"` CLAUDIO also keeps every other microphone open, in shared mode, only to read its
level: Windows shows them as in use, and another app cannot open them in exclusive mode. Bluetooth
"Hands-Free" microphones are never held open that way (it would switch the headphones to
hands-free, mono and low quality); chosen in Windows, they work as usual.
When the microphone in use stays silent (switched off or muted) for 2 s while another one hears
someone speak, CLAUDIO moves to that one; it goes back to its own microphone once that one hears
a voice again, 0.8 s after the phrase ends (going back mid-phrase would lose it). Both wait until
CLAUDIO is idle, and until Whisper has finished checking a wake word it may have heard (a weak
one, the second chance). On an output with no pair, a microphone chosen in Windows
is always followed.
Every move of its own is said ("Passo alla webcam.", "Passo alle cuffie."), also the way back to
its own microphone when the one it moved to fails; a move made while off is only
logged. `microphone_names` in `[audio]` says how a microphone is named (part of its Windows name =
the words after "Passo"); any other is "Passo al microfono" and its name.

Known limit: CLAUDIO does not go back to its own microphone when it cannot watch it: a Bluetooth
"Hands-Free" one, one with no WASAPI entry, or one whose WASAPI stream keeps failing (CLAUDIO
then uses it through MME). It stays on the microphone it moved to until Windows changes
microphone or that one fails. A microphone plugged in after the streams opened is watched only
from the next reopen.

Without `OUTPUT_DEVICE` CLAUDIO speaks through whatever output Windows is using at that moment:
if you switch it while CLAUDIO runs (headphones, monitor, speakers), the next sentence already
plays there. A device plugged in after start-up needs a restart (CLAUDIO says so in the log).
With `CLAUDIO_AUDIO__OUTPUT_DEVICE=...` it stays on that device instead.

CLAUDIO sets the microphone level itself: after every request in which Whisper heard words it
checks how loud the voice arrived and corrects the digital gain, aiming at peaks around
-20 dBFS. A microphone's first request sets it at once; after that it moves gradually (at most
+3 dB or -6 dB a request, a louder voice counting more than a quieter one), and -6 dB at once
if the voice clips. Each microphone really in use keeps its own value in
`data/audio_level.json` (the headset does not start at the webcam's gain), reused at the next
start; `INPUT_GAIN_DB` is only the starting point. A peak louder than the rest is bent softly
under full scale instead of clipping. Windows' own microphone level is not touched. To set it
by hand: `CLAUDIO_AUDIO__AUTO_GAIN=false` and `CLAUDIO_AUDIO__INPUT_GAIN_DB=12`. The `voce` and
`guad` columns of `benchmark_latency.py --log` show the level and gain of every request.

On Windows CLAUDIO also reads the microphone's audio effects, at start-up and whenever it opens a
different microphone, in the background (at most 5 s, never holding up the start; a failed read
is one line in the log). Every check writes the effects to the log. If one of those that stretch
the echo of its own voice (noise suppression, also the advanced one, echo cancellation, automatic
gain control, beamforming) is on, CLAUDIO also says so aloud, after "Sono pronto." and never while
off, once per microphone and set of effects ("Attenzione: Windows ha acceso la soppressione del rumore sul
microfono ... Spegnila in Ottimizzazione audio."); then only the log. What it said is remembered
in `data/microphone_effects.json`: once the effects are off, Windows turning them back on is said
again. An effect Windows does not let anyone switch off on its own (the C270 webcam's noise
suppression) goes away with "Ottimizzazione audio: No" in the microphone's Windows settings
(Settings, System, Sound): seen on the headset. With `[echo] cancel` on, the C270 opens in RAW
mode instead and its effects do not reach CLAUDIO (20/12, in silence: -41 dBFS in RAW, nearly
all of it the converter's DC offset, which AEC3 removes, against -97 with the effects), though
the check above still reads them in Windows' settings.

Echo cancellation (`[echo]`): with `cancel = true` CLAUDIO takes out of the microphone what the
PC plays, with WebRTC's AEC3 (through `livekit`). The reference is the loopback of the output
CLAUDIO speaks on, followed when Windows changes it, kept in RAM only (2 s). The cleaned audio
reaches everything after it: the wake word, the speech detector, the barge-in and Whisper.
Microphones whose name contains an entry of `raw_microphones` (the C270) open in RAW mode; on
outputs whose name contains an entry of `no_echo_outputs` (the headset, which no microphone hears)
AEC3 gets a silent reference, because without an echo to remove it cuts the voice instead;
`reference_delay_ms` tells AEC3 how far the reference runs ahead of the microphone. Without the
loopback AEC3 still runs, on a silent reference; on an AEC3 error the microphone goes through as
it is, and the log says so.
The log has the canceller's CPU time every 10 minutes (about 0.3 ms every 80 ms).
`uv run claudio --nastro` also records, for that start only and one hour at most, a two-channel
WAV (the microphone before the cancellation, and the reference) under `samples/nastro/`, out
of Git; CLAUDIO says so aloud, and the start at login never records. `uv run python
tools/echo_lab/tape_score.py samples/nastro/<folder> --lista <list.tsv>` scores such a tape
with and without cancellation.

Spending: `[cost]` sets the daily budget (`daily_budget`,
in dollars: 2.58 in the shipped config, 1.0 if the line is missing). Every Claude call is written to `data/spend.db` (SQLite) with
its model, input and output tokens, cache writes and reads (`cache_creation_input_tokens`,
`cache_read_input_tokens`) and TTL, and its cost from [config/pricing.toml](config/pricing.toml),
where the prices and cache multipliers live (never in the code). At 80 % CLAUDIO says so once a
day; at 100 % it stops calling Claude until the next day, while local commands keep working.

If the GPU cannot be used, CLAUDIO switches to Whisper `small` on the CPU by itself and logs it.

Language: Whisper always transcribes in Italian: there is no language detection and no second
transcription in another language. Its prompt, the sentences it reads as the words said just
before, is `[stt] initial_prompt`; while a question waits for a yes or a no, `answer_prompt`.

The voice is online (see "The online voice"), then Qwen3-TTS; the last fallback is Nicola (Kokoro, male), and Paola (Piper)
when Kokoro does not load. `CLAUDIO_TTS__ENGINE=kokoro` or `piper` makes one of them the main
voice (`CLAUDIO_TTS__VOICE=it_IT-riccardo-x_low` for Riccardo with Piper, male and the fastest).
`CLAUDIO_TTS__LENGTH_SCALE` sets the speed of
Kokoro and Piper (lower = faster; 0.77 = +30%, the shipped value; Qwen3-TTS's is `jack_speed`).

## Start at login

CLAUDIO can start by itself when you log in to Windows (Task Scheduler, your user only,
no admin rights, no console window: `pythonw.exe`, logs in `logs/`). Only `install`
registers it; the other lines check or undo it. Run them from the project folder (`install` and
`uninstall` are safe to run twice):

```powershell
uv run python -m claudio.autostart install --dry-run   # show only
uv run python -m claudio.autostart install
uv run python -m claudio.autostart status
uv run python -m claudio.autostart uninstall
```

It starts at once and at normal priority (Task Scheduler's own default is 7, background work):
64-67 s from the login to "Sono pronto" instead of 88-123 (measured on thirteen logins, 22/12/2026).
Most of it is still the loading, about 50 s at the first start after the PC is switched on against
3-8 later. Windows Defender looks at each of some 5,400 files the first time it is opened, 3.6 ms
each. So Claude's library, 3,650 of them, is imported from one archive, `data/bundle`: CLAUDIO makes
it by himself in 3 s once he is ready, and again when the library changes. At the login that part
now loads in 9 s instead of 48, but the whole start is not shorter: everything loads at the same
time, and Whisper takes 38-48 s. He waits for the disk: his model, 3,250 MB, is read at 130 MB per
second (measured on 23/12/2026), against 4.4 s in all once the file is in memory. What holds the
reading back is not known yet. What is not there yet is waited for while the rest loads: the audio
output (about 20 s at most), the network (10), the microphone (for ever). If you installed the task
before v0.5.0, run `install` again.

The icon on the desktop and in the Start menu is another command, with the same four forms:

```powershell
uv run python -m claudio.shortcuts install
```

It starts CLAUDIO as the task does. Clicked while he is running, it turns him on again if he was
off and opens the conversation, or brings it back in front of the window that covers it; clicked
again it closes it. The tray icon opens and closes it too; there, turning him on is in the menu. For the taskbar: right click on "Claudio" in the Start menu, "Pin
to taskbar" (Windows does not let a program do it unseen).

The task runs `python -m claudio.supervisor`, which starts CLAUDIO and starts it again after a
crash: 5 s, 30 s and 60 s later, then it gives up if CLAUDIO crashed 4 times in 10 minutes (the
reason is in `logs/claudio.log.jsonl`, the supervisor's own lines in
`logs/supervisor.log.jsonl`). "Chiuditi", the tray menu and a configuration error end it too.
Task Scheduler's own "restart on failure" is not enough: it only retries a program that cannot
start, never one that ends with an error (tried on the PC, 30/10/2026).

Only one CLAUDIO runs at a time (a named Windows mutex): a second `uv run claudio`, typed while
the one started at login is running, writes "CLAUDIO è già acceso" in the log and closes with
exit code 183 before loading anything, so two of them never share the microphone.

## System tray

While CLAUDIO runs, its icon sits next to the clock (`[startup] tray`, on by default; it needs
`pystray`, installed by `uv sync`). The color is the state: blue while the models load, green
when on, gray when off ("spegniti"), and it follows the voice commands too.
A left click opens the conversation; the right-click menu turns CLAUDIO off or on,
opens the chat and closes CLAUDIO. Without `pystray` CLAUDIO runs as before, with a warning in
the log.

## On the screen

A brain behind the desktop icons and a thin bar at the top show what CLAUDIO is doing
(`[presence]`; `enabled = false` turns both off): it starts, listens, thinks, speaks (each word
moves its own place on the brain), and it is grey while CLAUDIO is off.

- The bar comes when he hears his name; when he is done it stays small, dark and still. Clicks go
  through it, except on its two small keys, "−" and "+": at rest "+" opens the normal bar, with the
  last sentence said, for a minute, then the conversation; "−" goes back, down to no bar at all.
  At rest they only give a look: a bar made small by voice is small again when he hears his name.
  By voice: "barra" (also "mostra la barra"), "togli la barra",
  "rimpicciolisci la barra", "ingrandisci la barra"; also from the tray menu ("Barra"), where it
  can be called back when hidden.
- What you say is there as soon as it is understood, before the answer; a thin line under the bar
  runs out with the time he still listens without his name.
- While he speaks the word being heard is lit and the next three come up fainter, in the bar and in
  the conversation. ElevenLabs says when each word is spoken; with the other voices, and with the
  fixed replies kept on the disk, the times are guessed on the length of the audio.
- The widest size ("apri la barra") holds the conversation (see "Chat window"), with seven colours,
  two brains and the width (25-55% of the screen) to choose from; the choice is kept in
  `data/presence.json`. It never takes the keyboard until you click in it. It is a window like the
  others: the one clicked last is over it, and it comes back in front when it is clicked, asked for,
  or CLAUDIO hears his name. While it is covered the usual bar is over that window, small at rest and
  normal while he works, so his state and the time left are always in sight; the conversation too,
  while a command in it waits for "confermo". It closes by itself after a minute without clicks, keys or requests
  (`panel_idle_s`), never while CLAUDIO speaks or waits for a yes. With it open "chiuditi" closes it
  and leaves CLAUDIO on. A command that waits for "confermo" ("Claudio, confermo" after a
  silence) is shown there in amber, from its beginning, only for as long as it would run that very
  command; if it does not all fit, it says so, and one with characters that cannot be seen is
  refused. "Chiudi" is then a no, and sends both away. It is one more process, kept ready and
  hidden while CLAUDIO is on: 140 MB of RAM (324 MB of committed memory), measured on 24/12.
- In front of a game or a video in full screen the bar is not there; "barra" calls it back over
  that window only. A command waiting for "confermo" does not run there until "barra" has shown it.
- The bar and the conversation step out of the pictures of the screen Claude looks at; one that
  does not in 0.3 s is painted black in the picture. The brain stays in them, and Claude knows it is CLAUDIO.
- It is a process of its own (`python -m claudio.presence`), below normal priority: if it falls
  CLAUDIO goes on listening and starts it again, at most three times in ten minutes. It draws 30
  pictures a second (`fps_rest`, `fps_active`); with the desktop covered no brain, and the resting
  bar four times a second. On an OLED screen the brain never stays still: even off, it moves slowly.
- Windows 11 24H2 or later for the brain (it uses the layers of its desktop) and a graphics card
  with OpenGL; without them only the bar shows.

## Startup time

Whisper, the wake word, the voice and Claude load at the same time (`[startup] parallel`;
`false` = one after the other, if a model misbehaves when loaded so). `console.log` shows what
each one took and when everything, Qwen3-TTS included, was ready:

```
Avvio: whisper 3.1 s, wake word 0.4 s, voce 1.2 s, claude 0.6 s (in parallelo: sì)
Modelli caricati in 3.4 s. Di' "Hey Claudio" per iniziare (Ctrl+C per uscire).
Worker Qwen3-TTS pronto in 14.2 s (VRAM GPU 1200 MB)
Avvio completo in 15.0 s
```

## Latency

Every request ends up in `logs/metrics.jsonl` with:

- **M1** = end of speech → first sound of the reply (target ≤ 1 s);
- **M2** = wake word → first sound.

Every line also has `gpu_free_mb` and `gpu_busy_pct`, read in the background at most every 5 s
(None on the first line, or with no NVIDIA card).

To tune listening, every line also has `input_dbfs` (average microphone level after the beep)
and `vad_max` (how sure Silero was of hearing a voice, 0-1). `logs/audio/` keeps the last 8000
WAVs (`[logging] keep_audio`, about 890 MB) of what CLAUDIO heard (1.5 s before the wake word, then
everything else), named by outcome (`ok`, `timeout`, `empty`, `error`, `interrupted` and others), and
up to 4000 more in `logs/audio/rejected/` (`keep_rejected`, about 310 MB). Beside each request's WAV
there is a small note (`.json`) with the prompt given to Whisper and the input gain;
that prompt lists the names of your folders, programs and open windows. A phrase heard in the
conversation window or in the answer to "Confermi?" also gets `<name>.deaf.wav`: what the window did
not listen to before it (the beep and the reply's tail, up to about 1 s), with its length as `deaf_ms`
in the note. These do not count in `keep_audio`: at most 30.8 KB each (12 frames of 80 ms), up to
about 246 MB more beside 8000 requests. They stay on the PC and are
never committed; `[logging] save_audio = false` turns them off.
Turned off and on again from the tray while a window listens, CLAUDIO drops what the window heard
while off (its deaf start, a phrase begun then): only the rest of the voice, heard on, becomes a
phrase, and the window keeps its deadline. "Accenditi" said aloud is kept as before.
Known limit: a phrase heard whole while off and turned on from the tray during the fraction of a
second Whisper takes on it is answered and saved as if heard on.

Attempts where the wake word did not fire are logged too (here, not in `conversazione.md`), as `near_miss` with the highest score
reached: `benchmark_latency.py --log` lists them, to see how far to lower the threshold.

A near miss also gets a second chance (`wakeword.second_chance`): Whisper listens to the last
2.5 s, about 130 ms on the GPU with turbo (more with large-v3) and only at those moments, and if
it hears the name CLAUDIO wakes anyway, and the row says what it heard (`second_chance`). If it
does not, the log and the row keep the model, its score and the reason (`rejected`), never the
words: those of a missed wake are only in `logs/a-riposo.jsonl`, for 7 days. Its audio (2.5 s) stays
in `logs/audio/rejected/` as long as the other logs. A phrase that opened the listening and was
dropped afterwards (a false wake) keeps its words in the general logs.

```powershell
uv run python scripts/benchmark_latency.py --log                      # live
uv run python scripts/record_samples.py commands --repeat 2           # record the commands
uv run python scripts/benchmark_latency.py --wav-dir samples/commands  # turbo vs small vs base
uv run python scripts/benchmark_tts.py                                 # Kokoro and Piper voices
uv run python scripts/benchmark_latency.py --replay                    # replay the saved requests
```

`--replay` runs the WAVs in `logs/audio/` through the same live pipeline (without running any
action) and shows, for each one, the text then, the text now and the command recognised, then
Whisper's median time. `--lead-in 0.4` (seconds) or `--lead-in none` changes how much of the
audio said before the beep reaches Whisper (by default all of it, wake word included); with
`--beam 1` Whisper tries one hypothesis instead of 5, and `--model large-v3-turbo` uses the
faster model CLAUDIO had until 29/10 (`download_models.py --whisper large-v3-turbo` if missing).

`compare_stt.py` compares speech-to-text engines on the same saved requests and counts how many
each one turns into a known command, with its median and p90 time:

```powershell
uv run python scripts/compare_stt.py                                   # turbo vs closed list
uv run python scripts/compare_stt.py --engines turbo large-v3 lista parakeet --details
```

`nomi` is turbo with the names on your PC first in its prompt, as `[stt] vocabulary` does live
(the most recent folders of Desktop and Documents, two levels deep, and the shortcuts of the
Desktop and the Start menu: "Cartelle: Tesi, PSS. Programmi: Rocket League."), so short names
are written right; `--engines frase nomi --details` shows what the names change. Your own words
go in `[stt] vocabulary_words`.

`lista` is the closed list CLAUDIO uses live (`stt.closed_list`): when no command understands
the best transcription, Whisper proposes 5 and the first known command wins. `parakeet` needs
`uv pip install onnx-asr` (NVIDIA Parakeet TDT 0.6B v3, downloaded on first use). The last line
says how many requests the wake word verifier (`wakeword.verify`) would drop: a wake is kept
only when Whisper heard the name at the start or the request is a local command, so "Hey, ciao,
come stai?" ends in silence and, from v0.2.0, never costs a Claude call.

When Whisper is unsure of a request that goes to Claude (a segment's `avg_logprob` below
`stt.unsure_logprob`, -0.2), Claude is told so in the request's tag, with up to
`stt.alternatives` (2) other transcriptions from Whisper's n-best: `[it | unsure: "Apri la
cartella Tesi."] Apri la cartella desi.` The system prompt asks Claude to work out what was
most likely said. The n-best of the closed list is reused; otherwise one more Whisper pass
(~0.2 s) runs, only on these requests. `alternatives = 0` keeps only the note.

To measure how well CLAUDIO understands *you*, record a test set once and score it:
`stt_testset.py` shows the 40 sentences of `scripts/stt_frasi_it.txt` (what you really say to
Claudio) one at a time and records each from every microphone at once, without gain, into
`data/stt_testset/`; `stt_bench.py` then gives, for every microphone, the word error rate (WER),
the commands understood and the time per sentence of what CLAUDIO does today (`live`: its gain,
its prompt, Silero's cut) and of its variants (`grezzo` no gain, `frasi`/`vuoto` other prompts,
`beam1`, `large`/`turbo` other models, `novad`, `parakeet`); with `--details` every wrong
sentence, and for an empty one why (Silero heard no voice, Whisper took it for silence or a
known hallucination). Close CLAUDIO first.

```powershell
uv run python scripts/stt_testset.py          # Enter, read the sentence, Enter (r = again, q = stop)
uv run python scripts/stt_testset.py --controlla    # recordings mute or cut at the end
uv run python scripts/stt_testset.py --rifai 10 25  # record those sentences again
uv run python scripts/stt_bench.py --details
uv run python scripts/stt_bench.py --variants live live+beam1 parakeet
uv run python scripts/stt_bench.py --set data/stt_testset_2   # another set
```

## Development

```powershell
uv run pytest                 # fast tests (no microphone or models)
uv run pytest -m slow -s      # tests on the real models (after download_models.py)
uv run ruff check . ; uv run ruff format . ; uv run mypy src
```

CI (GitHub Actions, Windows) runs lint, types, the fast tests and a full round trip Kokoro and
Piper → Silero → Whisper `small` (the CPU fallback) → router on the real models.

Layout: `src/claudio/` (audio, wakeword, stt, tts, router, `app.py` with the state machine),
`config/`, `scripts/`, `tests/`. Models in `models/` and logs in `logs/`, both outside Git.
