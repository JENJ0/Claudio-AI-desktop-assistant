# Changelog

## [0.5.1] - 2026-12-25 - what the deny list did not see, the check before a push

### Fixed: the check of the private words before a push
- It now looks at everything the push sends (every new commit, message, author, tag, file and
  file name, and the names of the branches and tags pushed) instead of the files on disk.
- It blocks the push when the file of the words is missing, or a content cannot be read as UTF-8
  text (UTF-16, another code page, compressed data).
- What is already sent is asked to the remote itself, not to the local refs.
- One file, in the main folder, serves every working folder.

### Security: what the deny list did not see
- A delete alias (`rm`, `del`...) counts wherever PowerShell starts a command: `exit rm -r C:\`,
  `throw`, `foreach ($x in ...)`, after a closing brace, a block comment or a dot. A test asks
  PowerShell's own parser which places those are.
- A recursive delete of the current folder is blocked in the shapes in use: `gci -r | ri -r`, also
  with `-ErrorAction SilentlyContinue`, `-Exclude` and a plain name, or `2>$null`, and between
  brackets, `$pwd`, `Get-Location`, `%cd%`, `C:\.\*`, and paths that go back up with `..`.
- In a terminal or in the Run box, no Enter after a key that may write on an empty line (a paste,
  Tab, End, the shell's search), nor, in the same request, after a recalled command that was
  changed. An arrow alone still recalls the command of before, with "confermo". A command written
  half in one request and half in the next is read whole; the refusal says how to go on, and that
  an Enter runs a first half that is still on the line.
- `.msu`, `.diagcab`, `.psc1`, `.wsb`, `.theme`, `.themepack`, `.deskthemepack`, `.website`,
  `.library-ms` and `.searchConnector-ms` files are never opened as documents.
- Known limits: a new name given to a delete command (`sal x rm; x -r C:\`), a listing kept in a
  variable (`$f = gci; $f | ri -r`) and an `-Exclude` with a space in the name or a list
  (`@('a','b')`) are not seen. They still want "confermo". A line changed with keys in one request and run in the next is
  read as it was written.

### Fixed: the window an action is about
- "Hai detto: chiudi la finestra?" and a yes close only the window that was in front at the
  question. With another one in front nothing is closed, and CLAUDIO says so.
- "Chiudo ... Confermi?" names the program also when the title has a long dash or a bar (Firefox):
  the title of the page is no longer read out.
- After "apri X", a text with no window goes to the window brought in front later, the one the
  question names. It was refused after the yes.
- A move to another drive is refused before the question. It failed after the yes, with the wrong
  reason.
- A minimised Chrome window is not read again at every screenshot to know if it is incognito.

## [0.5.0] - 2026-12-24 - echo of the PC's audio, CLAUDIO on the screen

### Known limits
- A spoken yes at level 2 (typing, closing a window, moving a file) is not reliable enough yet: on
  the 145 recordings of the safety test, 11 of the 93 answers that are not a yes run the action
  (the target is 1 at most), and 26 of the 38 yeses in Italian are understood. The same as before
  this version; the work to remove it is open. Level 3 always wants "confermo".
- Turned back on from off by voice, up to about 2.5 s said before the name go into the audio file
  of the request, which stays on the PC. To be fixed after v0.5.0.

### Security: a network path is refused before Windows looks for it
- `open_path` and `move_file` refuse a network path before anything asks the disk, also written in
  quotes or behind a variable, and before the question: only asking whether `\\server\x` exists
  could already reach that server. A `~name` whose folder is not found is refused
  too: it was an error.
- `.pyz`, `.pyzw`, `.pyc`, `.pyo`, `.sh`, `.chm`, `.jnlp` and `.xll` files count as programs: never
  opened as files.

### Security: the deny list holds for a command written in a terminal
- A line typed in a terminal or in the Run box goes through the same deny list as `run_command`,
  also when it is written in pieces: refused before the question, never run after "confermo". When
  other keys change the line (Esc, Backspace, Tab, arrows), its Enter is refused. A text with a
  tab is refused in a terminal, as one with a new line. In a
  folder and in the Start menu, where one writes file names too, nothing changes.

### Fixed: "non aprire Download" opened it
- A phrase with a "non" that is not the command's own ("non ho capito", "non parlare") goes to
  Claude instead of the closest local command. Whisper's other guesses and its second opinion no
  longer lose that "non"; a guess that does is asked about first.

### Changed: the name alone brings the conversation in front
- While the session is open, "Claudio." with nothing after it does what the name with a request
  does: a conversation left behind another window comes in front, without taking the keyboard. A
  closed one stays closed.

### Fixed: the words of a missed wake stay out of the general logs
- When the wake word's check does not find the name, the logs and `metrics.jsonl` (30 days) keep the
  model, its score and the reason, no longer the words: those are only in `logs/a-riposo.jsonl`,
  for 7 days. The rows written before the update go within the 30 days.
- `scripts/usage_report.py` counts the missed wakes by reason and model, but for those of
  a `confirm = true` model ("claudio"), which leave only their audio.

### Changed: everyone puts their own ElevenLabs voice
- The config has a placeholder for the voice: put your voice's ID in `.env`, in
  `CLAUDIO_TTS__ELEVEN_VOICE_ID`, before updating. Until then the local voice speaks.

### Changed: a neutral character by default
- `config/CLAUDIO.md`, copied at the first start, is a friendly and direct assistant: write your own
  character in `data/CLAUDIO.md`. Whoever already has that file keeps theirs, untouched.

### Changed: Claude writes, the code speaks
- The chat shows numbers, times, symbols and code names as one writes them (75.767, 14:35, 50%,
  `Program.cs`, C#); only the voice gets them in words (`tts/written.py`). The word lit in the bar
  stays the one being said, however many words it takes.
- "testo.Split" is no longer said in two sentences, and "C#" keeps its sign.
- `scripts/listen_written.py`: six sentences to hear on the online voice.

### Changed: one question to write and send
- Asked to write and send (or to run a line in a terminal), Claude puts the text and Enter in one
  reply, so CLAUDIO asks once: 10 requests of 10 with the real model, 2 of 10 before. With a contact
  to find, its search too: the message goes to the first result. Levels and "confermo" do not change.
- After a search 0.8 s pass before each key, up to the message, for the program to follow; "basta"
  in that time stops what is left.

### Fixed: the empty picture of a program just opened
- A picture of one colour, up to 15 s after CLAUDIO opened something, is taken again for 2 s at most.

### Changed: the user has no name in the code
- A memory's source is `user` or `claude`. An older `data/memory.db` is converted when it is first
  opened; an earlier version can still read it, but can no longer save what is said by voice: keep
  a copy to go back.
- In `conversazione.md` the user's lines start with `**Utente:**`.

### Added: the name anywhere in a phrase
- At rest every phrase said near the microphone goes through Whisper, and the exact word "claudio"
  anywhere in it makes it a request: "che ore sono, Claudio?", "domani piove. Claudio, alza il
  volume". The wake word models hear the name only at the start; there they still beep at once.
- Whisper looks for the name with its prompt without the sentences that say it: on 38 minutes of
  recordings 20 names of 20 and none invented (3 an hour with the whole prompt), 190 ms a phrase.
  A request for Claude is then transcribed again with the usual prompt.
- The text of the phrases without the name goes to `logs/a-riposo.jsonl` alone, for 7 days; their
  audio nowhere. Nothing while off, nor when Whisper runs on the processor
  (`[wakeword] name_anywhere`, `[logging] rest_days`).

### Changed: off is light
- 30 s after "spegniti" Whisper leaves the graphics card (4,110 MB down to 206). The wake word
  brings him back from the disk: 2.5-2.9 s from the call to "on", 10 times of 10; what is said from 2.5 s before the call until he is
  back (8 s at most, in memory) is heard whole, so "Claudio, accenditi" in one breath works.
  "Accendi" in the tray calls him at once. A false call sends him away again after 30 s.
- While off every wake model must score `[wakeword] off_threshold` (0.6), in place of
  `off_threshold_boost`; a weaker score no longer reaches Whisper.
- Back on the processor, because the card is taken, CLAUDIO says so once he is on, and Whisper's
  second opinion stays out until the card is back.
- Off, the audio of a phrase with the name but no "accenditi" is kept among the rejected ones
  (`off_name`), its words nowhere.

### Fixed: after an evening of use (23/12)
- After the name said alone, the request may pause for 800 ms from its first words, not 400:
  "Dimmi in breve" was answered over the rest of the request.
- A phrase cut at the longest one always waits for its rest, though Whisper has put a full stop.
  Not while an action waits for its yes, nor while off.
- Once a silence has followed "Confermi?", without the name only a phrase that begins with a "no"
  ("eh, no" too), a short "ok, annulla", a stop or another request cancels the action: "È vero o
  no?", said by others, did. A phrase with a "no" inside it is ignored while the action waits.
- An action not done is always "Non lo faccio.", refused or not understood.
- The conversation no longer comes in front when the listening goes on after a reply or a phrase
  that was not for CLAUDIO.

### Fixed: a long request is no longer cut

- A request may last 30 s, not 15: eight of the 34 long ones of 23/12 were cut in the middle, and the
  rest was thrown away. A phrase cut there and left halfway now really waits 2 s for its rest.
- Whisper may write more words for a longer request: with room for 80 tokens, those said after the
  first 15 s or so were lost without a trace. On the GPU 29.5 s take 205 ms, 15 s 159.

### Added: "Claudio, segna errore"
- The last phrase heard, its recording included, is copied into `samples/errori/`, where nothing
  deletes it. A phrase said at rest without the name after it is copied too: its audio was only in
  memory, and reaches the disk for this alone. Only the router knows the command.

### Changed: one question per action
- "Ho detto X" is read as X. Within 60 s of a question about X it is its yes, also when the "sì" was
  lost: on 22/12 "Ho detto chiuditi" went to Claude, who asked again. Never after a "no", another
  request or "basta", nor at level 3; after a silence only with the name.
- Over Claude's own question it runs the very calls it was about, with no new call to him. With that
  question lost, Claude answers X again and what he types needs no other yes: not in a terminal, nor
  after he read a window, the screen or a file. "Ho detto scrivi a Marta" is no yes to a "scrivi a
  Marco": the words must be the same.
- Writing and sending are one question: "Scrivo "ciao" in WhatsApp, poi do l'invio. Confermi?". It
  reads the whole text, up to 300 characters; a longer one is written first and its sending asked on
  its own. Nothing is sent when the writing failed, or when a whole read of the window
  does not find the text (12 characters or more). "Ho detto X" is no yes to it: X may say nothing of
  the sending. In a terminal every command still takes its own "confermo", and a line written there,
  in a folder or in Start is read out whole; over 300 characters it is refused.
- A text with a new line is only pasted: where the paste fails nothing is typed, as key by key it
  would be an Enter. Into a terminal it never goes: there it runs, and commands are level 3.
- A yes given before Claude writes is for one window: the one the question named, else the first he
  writes in. It ends as soon as text from outside comes in, an opened program included, and does not
  count if the conversation already held some.
- Keys that can send, asked on their own after a writing: Alt with a letter and Space too. A text with
  a tab is only pasted, like one with a new line.
- "Ho detto X" begun over "Hai detto: X?" is asked again: it may be the question's own echo.
- In a terminal the keys that run a line (Enter with any other key, Ctrl+M, Ctrl+J and a paste) are
  level 3 too: they want "confermo". A terminal inside another program, as in VS Code, is not seen.

### Fixed: what the hand test of 22/12 showed
- An answer begun as soon as the question ends is heard. The user's own voice over the question was
  measured as its echo, and the answers he gave at once were thrown away as heard in part (five in a
  row, 21:53). What the cancellation leaves after a reply is now known per pair of microphone and
  output (`[echo] tail_level_by_pair`, -36 dBFS for the webcam with the monitor); in the headset, where
  nothing comes back, any voice at the microphone counts. A phrase begun while the question still
  played must beat its echo as before, at most -27. A "no" too quiet to be kept still counts as voice
  lost: the question is asked again.
- After "Confermi?" and a silence, the same command said again without the name ("ho detto ..." too) is
  asked about again, on the window in front at that moment. It was ignored without a word.
- A plain "sì" where "confermo" is needed is told so ("Serve la parola confermo, per procedere.")
  instead of hearing the same question and then "Non ho capito".
- "Premi invio" and other short requests for the PC need no name in the session.
- "Claudio, quanto fa 17x23?" is no longer noise: after the name, a phrase Whisper is sure somebody
  said goes to Claude, who is told of the doubt.
- A sentence of Whisper's own prompt written on 13 s of a video is dropped, as on near silence.
- "Va bene, grazie" closes the session, as "ok, grazie" does; at a "Confermi?" it is no yes any more.
- A web address with characters that cannot be seen is refused, as a command with them is.

### Fixed: what the short retry of 23/12 showed
- 11.5 s of a video were written as "Ehi Claudio, che cosa stai facendo?", and he answered. A phrase
  of five words or more that Whisper doubts, on more than 700 ms of voice a word, is noise: 2 phrases
  of 647 measured, both invented. A slow phrase that Whisper is sure of is still a request.
- A yes to keys or text while another window is in front brings back the very window the question
  named, then presses: before, nothing was pressed and the question came again. Closed, private or
  with another title, that window gets nothing and stays where it is. Asked a second time, the
  question is about the same window, no more about the one he is looking at, and the harmless keys
  before the agreed ones go there too.
- When an action fails and Claude ends the reply without a word, CLAUDIO says that something did not
  work.
- With an action waiting for the name, noise is no request: a "barra" out of a video showed the
  command, and "confermo" needed no name after it.
- A name Whisper made up no longer stands for the one a waiting action needs: the next "sì" of the
  same video ran it. A phrase with digits, or one where Whisper is sure of a voice, is measured too.
  Nor does a name said far from the microphone.
- "Chiudo la finestra X. Confermi?" closes X, also when another window is in front at the yes; asked
  again it says the title of now, and two windows with one name are both named and both closed.
  With no name it is the one in front at the question, and only as the first thing of the reply.
  A title that is no longer there closes nothing: before, the window most like it (VS Code). It is
  refused before the question, and so is a name no window has.
- "Chiudo chrome.py. Confermi?": the question of a close or of a text always says the window the
  code chose, by the first part of its title, in place of Claude's own words. That window comes in
  front first; after a no, or 60 s with no answer, the one of before is back, unless the user went to
  another or, at the 60 s, is using this one. A request written in the chat moves no window.
  "Chiudi la finestra" said meanwhile is about the one in front, which then stays there.
  With Claudio's chat in front it closes the chat, as "chiudi la chat" does, with no question. The
  chat is no window for Claude: nothing is typed in it, and it is never closed by name.
- Keys are asked about by what they do: "Do l'invio in WhatsApp. Confermi?", "Seleziono del testo e
  lo cancello in Tesi", no longer "Premo enter in ...". Only a shortcut with no sentence of its own
  is said by name. A change of tab before the Enter is in the question too: "Cambio scheda in
  YouTube e do l'invio lì", and so is, in a terminal, a folder or the Start menu, an arrow or an Esc
  before any key, also with another call in between: in a terminal it runs the command of before
  again. Everywhere else an arrow is said before something is deleted or cut. An Enter in a terminal
  is always "eseguo quello che è scritto sulla riga". The window he heard last in the same request is not said again: "Scrivo "ciao" in
  WhatsApp", then "Salvo". The keys that need no yes and ran in a reply before are in the question too, where they
  decide what runs. An Enter or a Space in Explorer, Run or the Start menu runs what is written
  there, like a terminal: it wants "confermo" now, and the question says so. An
  Enter or a paste after a change of window in the same reply is refused, unless a window is named
  in between: it could be a terminal. A
  move that cannot be done is refused before the question. A file moved: "Sposto fattura.pdf in
  Documenti".
- "Chiudi..." is understood more often: two of the sentences Whisper gets as an example now say it
  (written wrong 18 times out of 136, before 64). While a question waits for a yes or a no they are
  the ones of before (`[stt] answer_prompt`).
- What Claudio closes or writes into is the window that has the name, in whole words: "X" is not
  every ".exe", "Chrome" is Chrome and not a site of it in front. Writing into a title that is no
  longer there went to the window most like it, after a yes already given with no question at all.
- "Ho detto X" written in the chat is no yes to a question asked aloud, like a written "sì"; said
  aloud it is no yes to a request that was only written.
- Of two actions of the same kind in one reply, the one that failed is said though the other worked.
- In the headset an answer begun over the question is heard after a louder voice of the user's too.
- The result of a terminal command reaches Claude without PowerShell's progress bar: 640 characters
  of XML, of the 2,000 he gets, in every command that loads a module.

### Added: a report of a day of use
- `scripts/usage_report.py` reads the logs of a day and prints what went wrong, with the time, and
  latency and cost. It writes nothing and sends nothing.

### Added: silence for what is not for CLAUDIO
- A phrase of the session without the name, or one at rest with the name in it, goes to Claude with
  a note in its tag: said clearly to somebody else, Claude answers `[silenzio]` and CLAUDIO makes no
  sound, runs no tool and does not extend the session; in doubt it answers. No note after the name
  alone, for an answer to CLAUDIO's question or while an action waits.
- The system prompt keeps its bytes, so the cache is still read. A silenced phrase stays out of
  Claude's history and of the chat; its cost is counted (`silent` in `logs/metrics.jsonl`).
- From the first phrase met with silence, and until the session ends, only the name or a local command
  is heard (22/12: 25 phrases of a video went to Claude, who answered 10, and each answer opened the
  session again). The name, or a message written in the conversation, puts things back; the bar says
  "Di' «Claudio»" meanwhile. An action that waits for its yes is not cancelled by a video any more.
- What is said while Claude decides is listened to after a silence, from its first word.
- A phrase dropped as no request (the TV in a session) stays out of the chat's archive too, and the
  words said at rest leave after their 7 days also with CLAUDIO never restarted.

### Changed: a listening session of 60 seconds
- After a reply CLAUDIO listens without the wake word for 60 s (it was 6); each request, and
  the name alone, starts the time again (`[conversation] window_s`, now up to 300).
- No beep after a reply any more: the bar says that CLAUDIO listens, about 0.1 s sooner than with
  the beep. "Confermi?" keeps its beep, and so does the name said alone.
- A phrase said while the end of a reply is still in the room is heard whole, from its first word,
  when it is 10 dB over that reply's echo ("Claudio, stop" of 22/12 was lost there). On the two tapes
  of 21/12: something kept in 16 tails of 91, each with a phrase of his in the log right after.
- On trial: a short phrase like the reply just said is no longer dropped as CLAUDIO's own voice where
  his echo does not come back: the headset, and the webcam with the monitor while the echo is
  cancelled ("chiudi la barra" after "Ecco la barra.", 22/12). Each one is counted (`like_reply` in
  `logs/metrics.jsonl`); with speakers never measured it is dropped as before.
- "La barra" is no longer "barra": the verb is lost, and it was "chiudi la barra" both times (22/12).
  Whisper's second opinion hears it again. A stop, "spegniti" and "accenditi" are not touched.
- 256 ms of voice over a reply are enough for Whisper to hear it (300 before): a lone "stop" often
  lasted less. What is shorter leaves a line in the log: its length and level.
- On the webcam with the monitor any voice over a reply lowers its volume, not only a loud one: while
  the echo is cancelled the reply's echo is expected at -30 dBFS (`[echo] echo_level_by_pair`), else
  at -24 as before. On the tape of 21/12, 29 voices of his 30 instead of 10.
- "Grazie" over a reply stops it, like "basta"; "ok, grazie" stops it and closes the session. Only as
  a whole phrase louder than the echo, and never while an action waits for its yes: Whisper makes up
  "Grazie." on noise.
- A phrase that is not a request (the TV, noise, an empty transcription) no longer ends it: no
  beep, no new deadline, and what was said while Whisper judged it is still heard.
- After "Confermi?" the session goes on too. Noise cancels the action, with the beep; after
  silence the action waits up to 60 s from the question, and only a phrase with the name
  ("Claudio, confermo") runs it. The name alone gives the usual short time for the answer.
  The wide bar says so under the exact command, which stays in sight meanwhile.
- "Ok, grazie", "abbiamo finito", "ho finito" and "fermati" close the session, also said over a
  reply; "basta", "stop", "zitto" and the other stop words close it only when CLAUDIO is silent,
  over a reply they just stop it and the session starts again.
- The bar shows the time left as a line that runs out while CLAUDIO listens, and turns amber while
  he waits for a yes.
- What the user says is in the bar and in the conversation at once, not when the answer is over. Called
  by name with the session open, the conversation comes back in front of the other windows.
- A session nobody is speaking in holds nothing up: typed messages and announcements go at once
  (it then goes on to the same end), the microphone can change, and "Esci" or off from the tray
  close it.

### Changed: the assistant split by state
- `app.py` (2,977 lines) keeps `Assistant` in 392; its states live in `src/claudio/assistant/`
  (waking, listening, the session, barging in, speaking, records), with no change in behaviour:
  every moved method kept its text, and every name still imports from `claudio.app`.

### Changed: a quicker start, and an icon
- The task at login has no delay any more and runs at normal priority: 64-67 s from the login to
  "Sono pronto" instead of 88-123. Loading is still slow at the first start after the PC is
  switched on, about 50 s against 3-8. Windows Defender looks at each file the first time it is
  opened: Claude's library, 3,650 files of 5,400, is now imported from one archive that CLAUDIO makes
  by himself (`data/bundle`), 9 s instead of 48, and scikit-learn is no longer loaded. The whole
  start is not shorter yet: Whisper, loaded at the same time, takes 38-48 s, because he waits for
  the disk (3,250 MB read at 130 MB per second; 4.4 s in all with the file in memory). What holds
  the reading back is not known yet. **Run `python -m claudio.autostart install` again.** The
  audio output and the network are waited for, if they are late, while the models load.
- `python -m claudio.shortcuts install` puts CLAUDIO on the desktop and in the Start menu. Clicked
  while he is running, the icon turns him on if he was off and opens the conversation; clicked
  again it closes it. The tray icon opens and closes it too.

### Changed: Sonnet 5.6 is the main model
- `claude-sonnet-5-6` takes the place of `claude-sonnet-5-5`, at the same prices, still with
  adaptive thinking at low effort. The 5.5 prices stay for what was already spent.
- Sonnet 5.6 cannot stop thinking and answers 400 to every off switch: `[claude] thinking_off`
  (it was `between_tools_models`) names the switch of each model that has one. Any other model gets
  none, and the room for its thinking in the reply cap even with `thinking = false`.

### Added: the wide bar, with the conversation under it
- "Apri la barra", "espandi", "ingrandisci la barra", "apri la chat", "+" or the tray menu widen the
  bar to 38% of the screen (25-55% with a slider, `[presence] wide`) and open the conversation under it, in place of the old chat window: one conversation by
  day, search, the sentence being said, a box to write in. `claudio --ui` shows the same page.
- A command that waits for "confermo" widens the bar by itself, never over a game, and shows its
  exact text before the question is said, only for as long as "confermo" would run that very
  command; after the answer the bar goes back as it was, unless somebody is using it. "Confermo"
  runs it only once the page has said that it is written and, after that, the panel has been seen in
  its place, with the screen on and no other window over it. One always on top hides it only if
  nothing of the panel is left in sight.
- The conversation is kept ready and hidden while CLAUDIO is on (140 MB of RAM, 324 MB of committed
  memory, measured on 24/12), and is there as soon as the
  bar is wide. CLAUDIO's messages have an outline of their own.
- At rest the bar does not go away: it is small, dark and still, and its keys can be clicked. "+"
  goes one step at a time: the normal bar, a minute, with the last sentence said, then the
  conversation. It is only a look: when he hears his name the bar is the one chosen by voice, from
  the menu or in `claudio.toml`. Never over a game, nor while off.
- The brain keeps 30 pictures a second at rest too (`[presence] fps_rest`, it was 15: it looked
  jerky). The sound that ends the listening is the quiet brother of the one that opens it.
- "Chiudi la barra" closes the conversation, and the bar is small again; both are matched locally.
- What CLAUDIO is doing is always in sight: when another window covers the conversation, the usual
  bar is over it, small at rest and normal while he listens, thinks or speaks. "+" there brings the
  conversation back.
- After a silence, when "confermo" alone is no longer enough, the bar says what is: "Di' «Claudio,
  confermo»", in amber, with the time left, or "Di' «Claudio, apri la chat»" for a command not read yet. It
  goes when it is too late.
- Bar and conversation have one name, "la chat" ("il comando è nella chat", "Apro la chat."). By voice
  "chat" and "barra" are the same: "togli", "rimetti", "espandi", "ingrandisci", "rimpicciolisci la
  chat". A command not read yet is asked for with "apri la chat".
- The wide bar is a window like the others: the one clicked last is over it, and when that one is
  closed or minimized the bar has its turn again. It comes back in front when it is clicked, asked
  for, or CLAUDIO is called, and stays over all of them while a command in it waits for "confermo".
  It has no button of its own on the taskbar.
- The conversation is made higher or lower by dragging its lower edge (25-88% of the screen's
  height, `[presence] high`).
- While he speaks the word being heard is lit, in the bar and in the conversation, and the next
  three come up fainter. The online voice says when each word is spoken (same request, same price:
  126 ms to the first audio against 127, 10 calls); if it stops doing so, or another voice speaks,
  the times are guessed on the length of the audio.
- It never takes the keyboard by itself, closes after a minute without touches or requests
  (`[presence] panel_idle_s`), and leaves the pictures of the screen Claude looks at. A window of
  CLAUDIO's still in sight when the picture is taken is painted black in it.
- "Chiudi" closes it, and "spegniti" too; "chiuditi" closes it first and CLAUDIO the second time.
  With nothing open "chiudi" now asks "Cosa devo chiudere?" locally instead of going to Claude.
  With the exact command in sight it is a no: nothing runs and the bar goes back as it was. Over any
  other "Confermi?", or within 45 s of another question of Claude's, "chiudi" is still the answer
  to it, and "chiudi..." left halfway waits for the rest.
- The exact command has a place of its own over the box, always from its beginning, whatever the size
  of the window; when it does not all fit, it says so. A command with characters that cannot be seen,
  or with empty lines in a row, is refused: it would not look like what it does. For an address the
  page says that "sì" is enough.
- "Confermo" does not run a command that has never been in sight, as over a game in full screen, where
  the bar is not there, or with the conversation left under other windows: "barra" shows it over that window without cancelling it, also a second time,
  and leaves a full minute to read it.
- "Chiuditi" says so when the conversation it closes was behind a window.
- A file dropped on the conversation does not take its place, and a page that falls comes back by
  itself.
- Seven colours, a second brain, of hexagons (`[presence] shape`), the width and the height, chosen in it and
  kept in `data/presence.json`. The line under the bar is brighter, amber while he asks.
- `data/claudio.db` says whether a request was spoken or written (`messages.source`).

### Added: brain and bar on the screen
- A brain behind the desktop icons and a bar at the top follow CLAUDIO's states and the words he
  says (`[presence]`), in a process of their own that never holds the voice: messages wait in a
  queue, and if the graphics falls it starts again as it was, at most three times in ten minutes.
- By voice, "barra", "togli la barra", "rimpicciolisci la barra" and "ingrandisci la barra"
  (exact phrases, no confirmation); the tray menu has them too.
- No bar over a game or a video in full screen until "barra" asks for it, nothing drawn when
  nothing of the desktop is in sight, no bar in the pictures of the screen Claude looks at.
- It is drawn without ever swapping the window's buffers: doing it opened NVIDIA's game overlay
  over the desktop.
- A new sound when CLAUDIO hears his name, as long as the old beep and never louder.

### Added: echo cancellation
- CLAUDIO takes out of the microphone what the PC plays: WebRTC's AEC3 (`livekit` 1.4.0) on
  the loopback of the output it speaks on, before the gain, so the wake word, the speech
  detector, the barge-in and Whisper all hear the cleaned audio. On the 20/12 sitting it took the
  phrases from the PC from 22 to 0 and the word errors over Claudio's voice (live cut) from 197%
  to 38%. It costs about 0.3 ms every 80 ms.
- The C270 webcam opens in RAW mode, without Windows' audio effects (`[echo] raw_microphones`):
  the effects are not linear, and with them AEC3 helped much less (over Claudio's voice, 74% of
  the words wrong with the effects against 48% in RAW, exact cut, 20/12).
- In the headset AEC3 rests (`[echo] no_echo_outputs`): there is no echo there, and it cut the
  voice while the PC played (120 phrases, 19.4% of the words wrong without it, 27.6% over a video,
  38.6% over a reply at full volume; 20.2% with a silent reference, 21/12).
- The reference stays in RAM only (2 s). Without it, or on an AEC3 error, the microphone goes
  through as it is, with one line in the log: CLAUDIO never goes deaf. A long silence on the
  loopback never lands in RAM.
- A "sì" or a "no" said right after the question is kept on the webcam with the monitor too, as in
  the headset, while the echo is being cancelled (`[echo] measured_pairs`): on 21/12 four answers
  begun in the first half second were lost, and two repeated yeses were asked again.
- Words Whisper invents on a very short noise are dropped (`[stt] max_words_per_s`): five words
  or more said faster than 10 a second. "Ehi Claudio, che ore sono?" came out of 0.1-0.4 s of
  noise; the fastest of 109 real recordings that long was 8.7 words a second.
- That yes or no is kept on the webcam only if one and the same cancellation has run since the
  question began to sound: an AEC3 begun later lets the echo pass until it adapts.
- The microphone goes with the output (`[audio] microphone_by_output`): the webcam with the
  speakers, the headset's in the headset. Before, it was always Windows' one: the headset on but
  away heard the voice at -53 dBFS, the webcam at -23 (21/12). `claudio --check` reports it.
- A clear "no" after "Confermi?" refuses at once, also when voice was lost before it: it was asked
  again (21/12). A "sì" there is still asked again.
- "chiuditi" said over a long reply closes after "A presto.": the reply went on with "Dicevo: ..."
  first (21/12).
- `claudio --nastro` records, for that start only and one hour at most, the microphone before
  the cancellation and the reference under `samples/nastro/`, for the final echo test; CLAUDIO
  says so aloud, and the start at login never records. `tools/echo_lab/tape_score.py` scores a
  tape with and without cancellation.
- The recording sitting can record two microphones over the same reading
  (`tools/echo_lab/sitting.py --secondo-microfono`), and reading alone no longer asks to
  close the browser: it never records the PC's audio.
- The echo measurement (`tools/echo_lab/`: the sitting, the mixtures, the four base numbers)
  chose AEC3 on the loopback; the fallback `pywebrtc-audio` and the `echo-lab` group are gone.

## [0.4.1] - 2026-11-05 - IT-2 step 0: fixes

No API call was spent on this work: every test uses a fake client.

### Fixed: a wrong yes
- A yes holds only yes words, whole yes phrases, courtesy and the name, in one place
  (`parse_answer`). "si chiama Anna" deleted a memory, "sì ma dopo" switched Claudio off at "Hai
  detto: spegniti?", "ok ci penso" pressed Alt+F4. The word caps are gone. "sì, chiudila" no longer
  confirms: the action is dropped and the phrase must be said again.
- Level 3 too: "ti confermo che ci vediamo domani" wiped all memories after "dimentica tutto".
- A refusal counts before the name is stripped ("no Claudio, va bene"), a question is not a yes
  ("Sì?"), and a refusal never runs what it refuses ("non spegnerti adesso" switched Claudio off).
- "sì, chiudi la finestra" at "Hai detto: chiudi la finestra?" answers it: nothing happened before.
- A named answer to "Quale dimentico?" holds only the memory's words: "dimmi se abita a Torino"
  and "che moto ha Luca" deleted what they asked about.
- Switched off from the tray with "Confermi?" waiting, a "sì" ran the action. The question is now
  dropped. A story cut by "spegniti" no longer goes on with "Dicevo: ..." while off.
- `free_typing` goes by the window's process: a Chrome tab titled "notepad online" typed without
  asking.

### Fixed: it stays alive
- A metrics write that fails (the file held by another program, a row JSON cannot encode) or a
  conversation row that cannot be rendered no longer leave Claudio stuck.
- A failing closed list or retry keeps the first transcription, instead of losing the request.
- A failing re-scan of the microphone no longer ends the capture; `_initialize` runs even when
  `_terminate` fails. After about 30 failed `_initialize` in a row the error leaves `frames()`, so
  the supervisor starts a clean process.

### Fixed: Claude
- A connection lost, an API or decoding error during a reply says the error once and keeps the
  turn and the notes of the tools that ran. So does a request refused after a tool round.
- A cut reply keeps the note of the actions that ran, which decides the level of a later
  `remember`.
- "basta" drops the Sonnet offer: a later "sì" no longer starts Sonnet.
- A note written by the model (`[Claudio ran: web_search ok]`, even split across chunks) reaches
  neither the voice nor the history: those notes come only from the code.
- Repeating the waiting system command counts as a yes ("Claudio, spegni" at "Confermi?"), never at
  level 3.

### Added
- "non parlare" ("don't talk") stops Claudio, and so does a stop at the end of a phrase that names
  it ("No, Claudio, non parlare. Claudio, stop."), with no API call.
- Every row of `metrics.jsonl` has `gpu_free_mb` and `gpu_busy_pct`, read in the background at most
  every 5 s and never on the reply path.

### Changed
- While off, nothing said around Claudio stays on disk, except the turn-on: no text in the rows,
  logs or chat, no `*_off.wav`. The turn-on's WAV leaves out the seconds before its wake word.
- A row takes the route, tools and cost only of its own request: false wakes copied the previous
  one.
- `near_miss` rows stay in `metrics.jsonl` and leave `conversazione.md`.
- `daily_budget` is 0.335 USD, 0.30 EUR at the ECB rate of 2026-11-03.
- `httpx2` is a direct dependency, pinned: `make_client` already imported it, and its errors reach
  `_stream` raw during a reply.

### Refactor and tests
- The 16 functions over C901 12 are split by job, behavior unchanged. Two stay over on purpose:
  `_dispatch` (15) and `group_stream` (21).
- `tests/conftest.py` blocks `keybd_event`, the key presses of `ActionContext()`'s real defaults.
  `pywinauto`'s `send_keys` and `os.startfile` are not blocked: a probe uses `Recorder().ctx()`.

## [Unreleased] - IT-1

Iteration 1: seven threads merged locally on the `it-1` branch (31/10): memory, misheard
commands, listening, the local voice, its pronunciation, latency, always on.

### Long-term memory (Phase 4, IT-1 handoff 6.4)

The user's choices (30/10): A1 hybrid prompt, B1 Claude learns by itself, C1 rules in the
database, D1 conversation summaries later.

#### Added
- `src/claudio/memory/`: facts and standing rules in the user's own words in `data/memory.db`
  (SQLite, never in Git), a local search by stem and by whole word (no new dependency), and
  the phrases "ricordati che...", "da ora in poi..." / "ricordati sempre di...",
  "dimentica...", "dimenticalo", "dimentica l'ultimo ricordo", "cosa ricordi di..."
  understood before any command, for free (also offline or with the budget spent).
- Forgetting never guesses: "dimentica X" forgets at once only a whole-word match said with the
  wake word, else "Dimentico questo: ...?" or "Quale dimentico?"; only a real answer counts
  (yes/no, "la seconda", "tutti e due", words of one; never a request or the question's echo).
- Heard without the name (the conversation window, words over a reply) a rule or a forget is
  asked about first: the TV never sets a standing rule.
- Commands `memory_list` ("cosa ricordi?") and `memory_wipe` ("dimentica tutto", level 3).
- Claude sees every rule and the newest facts as a second cached system block (rebuilt only
  when a memory changes, one snapshot per request); facts beyond `[memory] block_chars` go
  with a request that shares their words, as `[memory, data: ...]`, once per conversation.
  After a forget the conversation with Claude starts over.
- Claude's tools `remember` and `forget` with the PC tools: a fact is level 1, level 2 once the
  conversation read a window, the screen, files or a command; a rule level 2; forget level 2
  (3 for more than three, one per reply); what needs a yes is read out whole.
  `[memory] learn = true` (the default): Claude also keeps lasting preferences unasked.
- Secrets refused: passwords, PINs, codes, combinations, wifi and private keys, credentials,
  IDs, cards, IBANs, recovery phrases; ordinary facts about cards and code are kept.
- A locked database answers "Non riesco a usare la memoria..." within ~0.5 s; a deleted one
  starts empty; forgotten text is zeroed in the file.
- `[memory]` in `config/claudio.toml`.

Two multi-agent reviews (4 + 3 reviewers, adversarial verification): 23 + 14 problems, all
fixed with a regression test each. Live runs (Haiku 5.5, 10-11 requests each): memory phrases
answered locally in 0-13 ms; first Claude call ~6600 tokens written to the cache (0.00085 $),
then ~6600 read and ~100 written (0.0001 $); after a forget ~6300 read and ~290 written;
first word 0.6-1.1 s (1.5 s with `remember`); about 0.0013-0.0014 $ a run.

### Misheard short commands, no stale "Dicevo:" (IT-1 handoff 2.1, 5.4)

#### Added
- Whisper's second opinion (`stt/recovery.py`, `[recovery]`): a phrase of up to 6 words no
  command understands, about to go to Claude or to be dropped, is heard again with the commands
  as Whisper's prompt; the command proposed is judged on the sound alone (forced
  log-probability without prompt, end of text included) against the first hearing. Clearly
  likelier: done; about as likely: "Hai detto: ...?" answered locally; otherwise as before, then
  Haiku's guess. Never on Claudio's echo, a far voice, a yes/no, the answer to Claude's question,
  nor while paused, off or on the CPU fallback model. On the user's 240 recordings: 3 commands
  recovered ("Scaniti." -> spegniti, "Chi lascia atto?" -> chiudi la chat), 0 wrong, 0 false;
  +190 ms only on short phrases not understood. `Assistant._recover_command()` takes any other
  phrase (the one said over the reply).
- `scripts/stt_bench.py`: variant `recupero` (closed list and second opinion, as live) and a
  `falsi` column. Commands right on the two sets: 40/48 live, 43/48 with `recupero`, 0 false.

#### Changed
- The user's decisions (IT-1): a "basta" guessed between 50 and 80 % stops at once instead of
  asking (not right after a question of Claude's: there it is asked); pausing, "spegniti" and
  "chiuditi" are always asked, by Haiku's guess and by the second opinion alike.
- A reply cut by a new request is resumed ("Dicevo: ...") only when it is at least
  `[conversation] resume_min_chars` (200) long, does not end asking something and did not answer
  a request Whisper was unsure of: of the 14 resumes in the logs, the 9 wrong ones (questions,
  short answers, banter) all stop.

### Listening (IT-1 handoff 1.1-1.4, 2.2-2.4)

#### Fixed
- The wake word no longer fires by itself ~0.5 s after every beep: openWakeWord 0.6.0's
  `reset()` fills the model's window with 4 s of random-noise features, so the detector now
  feeds it silence after the reset, not before (100 quiet stretches after a reset: false
  wakes 19 -> 0).
- "Claudio" said alone: the second chance transcribes with the shipped `[stt.prompts]`
  sentences (never the PC's folder names) and only once Silero heard a voice
  (`[wakeword] min_voice_ms = 96`): the name heard 12 times out of 12 when there was a voice
  (7 without the prompt), no false name in 92 windows without one. Never a wake on silence;
  `[wakeword] unclear_min = 1.0` (off).
- Name and request in one breath: the phrase starts from the lead-in even when it had
  already ended, and closes 0.9 s after the last word (30/10 14:06:40 "Claudio, spegniti."
  was lost in a timeout; replayed, it turns CLAUDIO off). A command the second chance heard
  whole is the request when the lead-in lost it.
- Off, "accenditi" works the first time: every detection and near miss goes through the
  second chance, which wakes only on the name or "accenditi" (with a light tick, 40 % of the
  beeps); the router then understands "accenditi" only, so the language retry and the closed
  list look for it too ("Grazie a te." -> "Dai, accenditi.").
- Said over the reply: the barge-in slices count the voice only (250 ms before it instead of
  800), each slice is checked for "basta" only, and the whole phrase is judged when it ends,
  with the prompt (18 real phrases: 13 right and whole against 6). A phrase still going on
  when the reply ends goes on as the request.
- The conversation window keeps the start of a phrase begun while it was deaf (the beep, the
  end of the reply), never in the answer to "Confermi?" (`deaf_speech_ms`, `deaf_joined_ms`
  in metrics).

#### Changed
- `[conversation] barge_in_min_dbfs` is compared with the level before the microphone's
  gain: -42 (the old -30 at +12 dB; AutoGain moved between 4.8 and 12.5 dB in 8 minutes).
  The echo level learnt over a reply is before the gain too.

#### Added
- What CLAUDIO heard and left alone is kept in `logs/audio/rejected/` (`no_voice`,
  `no_name`, `barge_ignored` in the name; `[logging] keep_rejected = 200`, purged after
  `retention_days`): the negatives to retrain "claudio" on.
- The wake word thresholds in use while off are logged when they change.

Review (3 reviewers + a verifier): 15 findings, 14 confirmed, all fixed with a test.

### The local voice (IT-1 handoff 3.1-3.7)

#### Added
- Level guard (`tts/loudness.py`, ITU BS.1770 loudness, numpy and scipy only): every take at
  `[tts] jack_lufs` (-24 LUFS) measured on the last 2 s of voice, gain -15..+6 dB with ramps,
  a look-ahead limiter at -1 dBFS instead of clipping. The 44 takes of 30/10: spread
  4.1 -> 0.9 dB, biggest jump 15.7 -> 2.6 dB, clipped samples 204 -> 0.
- Every take is checked before it plays (`TakeJudge`, `jack_take_check`): too high (median
  more than 5 semitones over `jack_usual_hz`, or any 1.5 s more than 9), too loud
  (raw take more than 6 dB over the target, or clipped) or babbling (under 12 or over 24
  characters a second) is generated again with the next seed (`jack_take_retries` = 2). The
  opening piece is judged on its first chunk (`jack_first_retries` = 1): +30 ms when good,
  +0.5-0.8 s when generated again (the user's choice, 30/10).
- Seeds per text (`tts/takes.py`, `data/jack_takes.json`): a text said well once starts from
  the same seed again, a bad seed is never tried first again; the key includes the voice
  profile (checkpoint, sampling, speed, `jack_lufs`, `TAKES_VERSION`).
- `scripts/jack_takes.py`: the fixed replies (commands.toml replies and confirmations,
  "Sono pronto.", with `--from-logs N` the replies said N times) made in advance, 8 seeds
  each judged by register, level, pace and Whisper's WER; the best one plays from
  `data/jack_cache/` with no TTS, also while the worker loads.

#### Changed
- `jack_group_chars` 220 -> 170 (A/B, 31/10): 220 made pieces of 13-13.5 s, too
  long to keep one tone.
- Pitch by FFT YIN over all frames (the same values, 11 times faster), voicing threshold 0.3,
  "f0 n/d" under 20 voiced frames; the log has LUFS, peak and the take's raw level.
- Ducking fades the reply sample by sample (80 ms for a full step) instead of jumping, and is
  logged ("Abbasso la risposta...", "Risposta di nuovo a volume pieno").

#### Fixed
- A reply cut at `max_tokens` no longer ends with a piece of a word ("Attra", 30/10): the
  brain marks the cut (`CUT_SHORT`), the voice drops the unfinished sentence and says "Mi
  fermo qui: se vuoi, continuo."; "ripeti" and "Dicevo: ..." drop it too. The system prompt
  keeps a long reply under about 150 words.

### The local voice's pronunciation (IT-1 handoff 4.1-4.2)

#### Added
- The stress on sdrucciole is written for Qwen3-TTS (accènditi, riaccèndermi, dìmmelo) from a lexicon built
  once from Wiktionary (data/stress_it.tsv, CC BY-SA 4.0); regular words stay as written.
  "Per riaccendermi di' Claudio, accenditi.": "accenditi" heard right 1/3 -> 3/3.
- English words outside [tts.jack_words] are logged once as candidates, with a proposal from
  Wiktionary's Italian IPA (data/respell_en.tsv, never applied).
- scripts/build_lexicon_it.py, scripts/stress_ab.py, jack_variants.py --words WORD...

#### Changed
- `[tts.jack_words]`: on, off, offline, link, app, chat, software, weekend, meeting, team,
  backup, server, update, cloud (31/10, all 14 proposals).
- At the end of a sentence a respelling of the table ending in a vowel and d, t, p, k, b or g
  doubles that consonant ("Apro clòdd.", "Apri la ciàtt."): alone it became "clado" 2 times
  out of 5.

### Latency (IT-1 handoff 5.1-5.3)

#### Changed
- With PC tools the first words no longer wait for every call: the brain ends Claude's
  sentence before running the tools, and Qwen3-TTS's first piece leaves once Claude's text has
  stopped for `[tts] jack_group_pause_ms` (200 ms) instead of waiting for 40 characters
  (with the sentence the splitter was still holding). The text after the tools is grouped
  again. Replay of 30/10 14:07 (three calls): "TTS prima frase" 1972-2026 ms -> 293-311 ms.
- "basta" while Claude runs a tool stops the reply at once: the speaker no longer waits for
  the next piece, and a piece cut before it played is not counted as played.
- `claudio_command` has a `last` flag: when Claude marks the command as the whole request,
  Claudio says the command's own reply (the router's, in the request's language) and Claude
  is not called again just to say "Fatto" (0.6-1 s and one call less). Unmarked, or after
  other tools, or with a Sonnet request in the same reply, Claude goes on as before. Real
  Haiku, 30/10: a lone garbled "quanto ho speso" -> `last=true`, 1 call; "quanto ho speso
  e che giorno è domani" -> `last=false`, 2 calls, both answered.
- Replies wait for Qwen3-TTS's loading worker until one deadline from its start
  (`jack_first_wait_s`), not `jack_first_wait_s` again for every piece, and a reply begun
  in the fallback voice ends in it.

#### Added
- Per-call Claude timing: first token, first word, end (`claude_calls` in metrics, the
  usage log line, "TTFT" in conversazione.md), and the warm-up's round trip as the network
  share (`api_rtt_ms`, flagged when it opened a new connection), only on the request it was
  made for. Measured 30/10: first token 470-610 ms warm (~1030 ms on a cache write),
  network ~220 ms.
- `[tts] jack_min_free_vram_mb` (6000): at start, with less free graphics memory (a game),
  replies do not wait for Qwen3-TTS (the fallback voice speaks until it is ready), the console
  says why, and the spoken notice mentions the full card if Qwen3-TTS does not start. A worker
  that timed out on a full card is tried again once the card has room. Read with
  `nvidia-smi` (`src/claudio/gpu.py`, first card only), no new dependency.

### Always on (IT-1 handoff 6.1-6.3, 6.6, 6.7)

#### Added
- One CLAUDIO at a time: a named Windows mutex (`single_instance.py`, `Local\CLAUDIO-voice-assistant`).
  A second `claudio` logs "CLAUDIO è già acceso" and exits with code 3 before loading anything or
  opening a session folder. Windows frees the name even after a crash.
- `python -m claudio.supervisor`: starts CLAUDIO and starts it again after a crash (5 s, 30 s,
  60 s; it gives up after 4 crashes in 10 minutes). Exit codes 0 (closed on purpose), 2
  (configuration error) and 3 (already running) end it. Its log: `logs/supervisor.log.jsonl`.
- System tray icon (`tray.py`, `pystray==0.19.5`, `[startup] tray = true`): blue while loading,
  green on, amber paused, gray off, also after a voice command. Left click opens the chat; the
  menu turns CLAUDIO off/on, pauses it, opens the chat, closes it. Without pystray: a warning.
- `claudio --check` checks that the Whisper model CLAUDIO will load is downloaded and complete
  (`model.bin`, `config.json`, `tokenizer.json`, vocabulary) without going online: large-v3
  with a GPU, the fallback (small) without one or with `device = "cpu"`; the other one only
  gets a warning.
- `SystemControl.subscribe()`: listeners told of every pause/off/on/close change.

#### Changed
- The task at login runs `pythonw.exe -m claudio.supervisor` instead of `-m claudio`.

#### Fixed
- Restart after a crash: Task Scheduler's RestartOnFailure never fires when the program exits
  with an error (a probe task exiting with 1, 3 restarts a minute apart, was not run again in
  3 minutes on the PC, 30/10). The `.venv` works from Task Scheduler, outside the Claude app.
- `requirements.txt` was missing pillow, pywin32, pywinauto and six: regenerated with the
  command in its header.
- From the review of the branch (3 reviewers, 11 findings, 8 distinct, all fixed):
  - an unexpected error is now logged with its traceback in `logs/claudio.log.jsonl` (exit
    code 1): under pythonw there is no console and the reason of a crash was lost;
  - "chiuditi" and the tray menu close CLAUDIO even when the microphone sends nothing
    (unplugged): the run is cancelled 1 s after CLAUDIO is idle (`close_when_idle`);
  - a CLAUDIO started as administrator makes the second copy exit with 3 (its mutex gives
    ERROR_ACCESS_DENIED), not crash with 1 and be restarted;
  - the supervisor waits in 0.5 s slices, so Ctrl+C works on Windows, and a Ctrl+C always
    stops it (even when CLAUDIO ends with STATUS_CONTROL_C_EXIT or during the restart wait);
  - `--check`: `device = "cuda"` without a GPU is an ERR (Whisper would not start); a broken
    faster_whisper no longer cuts the report short;
  - the tray logs when its thread does not stop; the tests check the thread really ended.

### The IT-1 merge

#### Fixed
- Whisper's second opinion skips a memory request ("dimenticalo", "cosa ricordi di Anna?"):
  it only knows the commands, and the memory phrases are the router's.
- While off a memory request is not understood either: only "accenditi" counts.
- Qwen3-TTS's grouped pieces drop the fragment of a reply cut at `max_tokens` too (`group_stream`
  reads Claude's chunks itself since the latency work); a worker that timed out on a full
  graphics card is a `WorkerTimeout`, so Qwen3-TTS starts again once the card has room.
- The ducking log also gives the voice's level before the gain, the one
  `barge_in_min_dbfs` is compared with.
- From the user's live test of the merge (31/10, two wakes with nobody talking, both
  "hey_claudio" on the headset's gate at -87 dBFS):
  - a clear detection needs a voice too (`[wakeword] min_voice_ms`, Silero, ~6 ms), as a weak
    one already did: the 0.64 in the first second after "Pronto" and the 0.77 after the tray's
    Pausa/Accendi had 0 and 32 ms of voice before them. On the 21 wakes still in the logs
    every real one had at least 224 ms, 6 of the 7 that heard nothing after them 0-32 ms.
    Rejected once per burst, saved as `no_voice`;
  - a new wake word detector is flushed with silence like after a reset (openWakeWord starts
    from the same random-noise features as its `reset()`). Probably not the cause of the first
    wake: on 2.5 s of the gate's audio the real models stayed under 0.05 in 50 starts either
    way.

## [0.4.0] - 2026-10-30 - IT-0: reliability

Iteration 0: five threads merged locally on the `it-0` branch (30/10).

### Off by voice, start at login

#### Added
- "Claudio, spegniti" turns CLAUDIO off: no beeps, no replies, no Claude, no second-chance or
  retry Whisper passes. Only the wake word listens, every threshold raised by
  `[wakeword] off_threshold_boost` (0.1), and the one phrase after a clear wake is matched
  against "accenditi" alone. "Claudio, accenditi" turns it back on (and also ends a pause).
- Sound matching ignores spaces Whisper puts inside a word ("spegni ti", "accendi ti").
- Start at login: `scripts/install_autostart.ps1` and `python -m claudio.autostart`
  (Task Scheduler task "Claudio", current user, 30 s delay, `pythonw.exe`, restart on crash).
  Prepared only: nothing is registered until the user runs it.

#### Changed
- "spegniti" no longer closes the program: "chiuditi" does (also "ora chiuditi", "puoi
  chiuderti", "esci dal programma"; English "turn yourself off" is now off, "shut down" and
  "quit" close).
- No console log handler when there is no console (pythonw): the log file only.

### The microphone level stops garbling requests

#### Changed
- `[stt] model` default `large-v3` instead of `large-v3-turbo` (29/10): on the 40 test
  sentences, with the fixes below, 16.0% of the words wrong instead of 28.7% with the headset
  and 35.6% instead of 59.6% with the webcam (commands right 9/12 instead of 8/12 and 10/12
  instead of 6/12), for about 195 ms per sentence instead of 100 on the RTX 5070 Ti and about
  1.5 GB more video memory. The wake word's second chance and confirmation use it too, so they
  are a little slower. `download_models.py` fetches it (about 3 GB); `model = "large-v3-turbo"`
  brings the faster one back.

#### Fixed
- The automatic microphone level learns only from requests in which Whisper heard words: an
  empty phrase at -50 dBFS (a breath, a bump) raised the gain and the next request saturated
  (26/10 19:50).
- Each microphone really in use keeps its own gain, keyed by its own name under every host API
  (the capture tells AutoGain which one it opened): moving from the webcam to the headset no
  longer starts the headset at the webcam's +24 dB. The old single value starts a microphone
  never heard before, then it is measured afresh.
- The level no longer pumps: a microphone's first request sets the gain at once (3 dB under
  the target), later ones move the expected voice level smoothly (a louder phrase weighs 0.6,
  a quieter one 0.25) and nothing changes within 3 dB of -20 dBFS. On 28/10 16:41 phrases at
  -25..-38 dBFS took the gain from +15 to +29 dB in two minutes and "apri la chat" clipped into
  "qui la chat".
- Boosted audio is soft-limited above -3 dBFS (tanh knee) instead of hard-clipped, so a phrase
  louder than the others is compressed, not torn into harmonics Whisper cannot read.
- Whisper's prompt no longer ends in "Basta, grazie." (and "Stop, thanks."): on unclear audio
  Whisper repeats the end of its prompt, and on the test set "Basta, grazie." came out for 7
  different requests (it is a command: it would stop Claudio). A transcription equal to a piece
  of the prompt (6+ words, or its last 2+) is now done again without the prompt: Whisper then
  writes what was really there, so a real "poi alza il volume" is no longer dropped as an echo,
  and a repeated one is never run. The commands stay at the end of the prompt: moved first, they
  left 3-7 points more of the words wrong on every microphone and take of the test set (30/10).
- The invented endings are dropped also when repeated or after a thanks ("Grazie a tutti. Grazie
  a tutti.", "Grazie. Grazie a tutti.", "Bye bye, bye bye."), what Whisper wrote for a third of
  the webcam's requests. "Grazie, grazie." alone stays: it is the user's. "... per aver guardato il
  video" is dropped only as a whole piece, so dictating it still works.
- A microphone's first request that saturates lowers its gain (at least 6 dB) instead of
  raising it: measured through the limiter, the voice read too low.
- The level learns from a request only on the microphone that heard it: if Windows switches the
  input device during a request, the phrase is not credited to the new one.
- Folder names written for programs ("claudio-it0-fluidita": joined, with letters and digits in
  one piece) stay out of Whisper's prompt: it wrote one for "Claudio, chiuditi".
- A request Whisper drops as silence is logged with its scores, like the other filters.

#### Added
- `scripts/stt_testset.py` records `scripts/stt_frasi_it.txt` (40 sentences from the user's real
  requests) from every microphone at once; `scripts/stt_bench.py` scores them (WER, commands,
  ms per sentence, Silero's early cuts) for CLAUDIO's live settings and their variants, and with
  `--details` says why a sentence came out empty. The recorder keeps 0.3 s after the Enter that
  stops (cutting 0.25 s off the end had left the voice running to the last frame in 23 of the
  80 first recordings), flags a recording mute or cut at once, and `--controlla` / `--rifai`
  find and redo them. The bench skips what CLAUDIO would not transcribe either (no voice for
  Silero, under -60 dBFS), averages the time only over transcribed sentences, says which
  Whisper model and device it loaded and takes another set with `--set`.

### CLAUDIO never hears itself

#### Fixed
- One gate for every sound of CLAUDIO's own (`audio/own_sound.py`): while a reply, a beep or
  "Sono pronto" plays, and until the speakers have played it out plus `echo_tail_ms`, the wake
  word does not listen and the windows that open after CLAUDIO spoke are deaf. Before, only some
  sounds were covered: the low beep after a phrase dropped in the conversation window, the
  pause/"basta"/error beeps, "Sono pronto" and typed replies read aloud reached the wake word
  in full (the 28/10 self-wakes after the low beep).
- The answer to "Confermi?" / "Per procedere dì: confermo." no longer hears the question's own
  end: in a test with its echo, the level 3 action ran on CLAUDIO's own "confermo", and a level
  2 one was cancelled by its own "Confermi?".
- The second chance and the audio before a wake word never hold CLAUDIO's own sound: a reply
  saying the name could wake it through Whisper.
- The player measures how long its sound is still coming out (`queued_s`: what is queued plus
  the device latency, logged at start-up as "Uscita audio: ... (latenza N ms)"), so HDMI and
  Bluetooth speakers get a longer deafness than headphones.
- The user's own phrases in the conversation window are no longer taken for CLAUDIO's echo once
  the room is quiet: the letter-by-letter echo check now applies only to a short phrase
  heard at once (`listened_ms` <= 300 and at most 1 s of voice, `voice_ms`; both new in
  metrics.jsonl). On 28/10 "apri la chat" after "Chiudo la chat." was dropped (said 1.1 s
  into the window), on 29/10 "non si dice sono sempre ragione..." (3 s of voice, started over
  the end of the reply). "Ehi, basta." (0.4 s, at once) is still checked: probably the echo
  of "...abbastanza".
- `echo_tail_ms` applies also with `barge_in = false`.

### Claude guesses misheard commands

#### Added
- A phrase about to be dropped (false wake, not addressed to Claudio in the conversation
  window, noise Whisper was unsure of) that comes close to a command, by letters or by sound,
  goes to Haiku with Whisper's other hearings, how it was heard (wake word and score, loudness,
  confidence, the reply before) and the closest commands (`CommandMatcher.nearest`, exact-only
  commands included). Haiku answers in JSON (structured output, effort low, no thinking) which
  command the user most likely asked and how likely: from `[guess] act_at` (0.8) it runs, from
  `ask_at` (0.5) Claudio asks "Hai detto: ...?" first, below it is dropped as before. Pausing
  and switching off are always asked; a far voice, the echo of Claudio's own voice and silence
  are never guessed. Real drops from the user's logs: "Spenditi." (off, 88), "Audio Bust."
  ("Claudio basta", 67), "Apremi qualcosa." (71). About 0.00013 USD and 1-1.5 s (measured on the PC, 29/10), only for those
  phrases; counted in the spending ledger; `guess*` columns in metrics.jsonl.
- The answer to "Hai detto: ...?": "sì" runs it (a level 2 command without a second
  "Confermi?"), "no" drops it, "no, alza il volume" is a new request; the question's own echo
  is not an answer.
- `claudio_command`, a tool for Claude: the volume, media keys, chat window, spending, pause
  and switching off, for requests that reach Claude garbled ("Claudio, ok, la chata", 26/10).
  Pausing and switching off ask "Confermi?".
- `scripts/replay_guess.py`: the dropped phrases of `logs/metrics.jsonl` through the same steps
  (`--dry`: closeness only, free).

### Smoother replies, one local voice

#### Changed
- Qwen3-TTS's first piece starts as soon as Claude has written `[tts] jack_group_first_chars` (40)
  characters, or the reply is over; the rest of the reply, written while Qwen3-TTS speaks, follows
  in one piece. Before, Qwen3-TTS waited for 220 characters: "TTS prima frase" took 0.8-1.65 s on
  long replies (29/10 log), now about 0.25-0.45 s.
- `[tts] jack_seed` (7) is set before every piece and `jack_top_p` (0.9) cuts Qwen3's rarest
  codes: the voice keeps one timbre between replies. A/B on 6 replies (`scripts/jack_variants.py
  --only R K`, 29/10): Whisper's WER 0.021 instead of 0.087, no octave jumps instead of 4,
  timbre spread 0.030 instead of 0.052. `jack_seed = -1` brings back a new draw each time.

#### Added
- `[logging] save_voice`: every piece Qwen3-TTS says is kept in `logs/sessions/<run>/jack/NNN.wav`
  (last 200) and its pitch is logged ("Voce Qwen3-TTS NNN.wav: f0 ..."); a take too high, with
  octave jumps or a flat melody is a WARNING naming the file (`tts/voice_check.py`).
- `scripts/jack_variants.py`: variants `R` (before) and `K` (seed + top_p), `--seeds` to pick
  the seed by ear.

## [0.4.0] - The local voice stays the same in a reply

### Changed
- `[tts] jack_checkpoint` default `voices/jack/ft/1.7B-calmo/checkpoint-epoch-7`: a new
  1.7B model. With the one before, a long generation could drift away from the voice and stay
  there; whole paragraphs now keep it. The user's pick by ear, 29/10.
- Qwen3-TTS says a reply's sentences together (`[tts] jack_group_chars` 220, about 11 s: a much
  longer piece loses the tone. 0 = one by one): each
  sentence generated on its own drew a slightly different voice, so the tone changed between
  sentences (28/10). Measured on 3 long paragraphs x 2 seeds (`jack_tone.py`): same-voice
  score 0.69 whole vs 0.63 sentence by sentence, pitch spread 3.2 vs 5.5 semitones; talker
  temperature, a fixed seed, the code predictor's temperature and the streaming chunk
  boundaries made no steady difference. Long replies start a little later.
- `jack_speed` back to 1.0 (28/10: no slowing).
- The Qwen3-TTS sentence timeout counts from the last audio received. The worker gives each piece
  frames in proportion to its text (24 + 1.5 per character, at most 2000): a live check caught
  "Chrome è aperto. Prego." babbling on for 6.7 s, which the old fixed 300 frames allowed.

## [0.4.0] - The local voice on Qwen3-TTS 1.7B

### Changed
- `[tts] jack_checkpoint` default `voices/jack/ft/1.7B/checkpoint-epoch-7`: a fine-tuned
  Qwen3-TTS 1.7B instead of 0.6B. The user's pick by ear, 28/10. First audio ~225 ms as with 0.6B; the worker loads
  slower and uses more VRAM.

## [0.4.0] - The local voice at its pace without RVC

### Added
- `jack_speed` works with `jack_rvc = "none"` too: a streaming WSOLA time stretch in the
  worker (`TimeStretch`) slows Qwen3's audio (0.9 = 10% slower) and keeps its pitch, chunk by
  chunk, with no extra wait for the first audio.

## [0.4.0] - The local voice with Qwen3 alone

### Changed
- `[tts] jack_rvc` default `"none"` (new value): Qwen3 alone, no RVC. The user's A/B (28/10,
  `jack_variants.py` C/F/T/Q): only Q had the right stress and melody on every sentence; RVC
  (even with `jack_pitch_fix`) brought the robotic tone and the wrong stresses. For now
  `jack_speed` does not apply (RVC did the slowing).
## [0.4.0] - own voice through the speakers

### Fixed
- With speakers, the reply's echo became new requests to Haiku (the user's log 26/10 19:41:
  "Sono le 19 e 42" -> "Se non le diciamo"). New `claudio/echo.py`: a phrase heard while
  speaking is compared letter by letter (rapidfuzz partial ratio, numbers as spoken) with the
  last two sentences played; `[conversation] echo_similarity` 70.
- The same check on the conversation window after the reply (`intake = echo`), which also
  starts deaf for `echo_tail_ms` 300.
- The echo no longer lowers (duck) or stops (stop mode) the reply over and over: Claudio
  remembers how loud its own echo came back and only a voice 3 dB louder acts before Whisper
  has listened.
- 28/10 02:40: Claudio woke by itself three times in a row. The low beep that closes a
  conversation, from the speakers, fired the "claudio" model (0.6-0.8, Whisper heard nothing).
  The wake word is now never fed CLAUDIO's own sounds: deaf while a beep plays and for
  `echo_tail_ms` (now 400) after it or after a reply, then reset.
- Some "stop" over the reply were lost: a phrase heard while Whisper was still busy (with the
  echo) was dropped; now it waits its turn. A stop word that the reply does not say counts
  even when Whisper writes it together with the echo ("Sono le 14 stop e 5").

### Changed
- `[conversation] barge_in_needs_name = true`: over the reply, a new request needs the name
  ("Claudio, ...") or a local command; "basta" always works. `false` = the old behaviour.

## [0.4.0] - no needless confirmations

### Added
- `web_search(query, browser?)` (level 1): opens the browser on the search results page
  (`[pc] web_search_url`, Google by default, https only). The query only goes into the URL,
  encoded; `browser` (Chrome, Edge, Firefox, Brave, Opera) is found in the Windows "App Paths",
  otherwise the default browser opens. "Apri Chrome e cerca X" no longer types the search
  (`type_text`, level 2, "Confermi?") and no longer loses the first word while Chrome starts.
- `open_website(url, browser?)` (level 1, https only; "youtube.com" and http:// become
  https://, `file:`/`ms-settings:` and words are refused). The prompt now prefers a tool that
  does the whole job to driving a window with typing and keys.

### Fixed (the general cause, not only Chrome)
- Typing right after an app was started went to whatever window was in front, before the new
  window existed (only "Moto" was typed): `type_text` now waits up to 3 s for the window of an
  app started in the last 6 s (or for the window it names), focuses it and lets it settle.

### Fixed (the user's log, 26/10 00:25)
- Haiku asked "Confermi?" in words without calling the tool: the prompt now says to call the
  tool in the same reply and never ask for a yes itself.
- "Confermo." said after the conversation window closed woke the detector and was dropped as a
  false wake: a phrase of at most 4 words within 45 s of a reply that asked something is its
  answer (`responder.answer_expected`).
- An empty phrase in the conversation window (noise Whisper drops, like "Grazie a tutti")
  closed it while a question waited: the window now stays open once more.

## [0.4.0] - Whisper hears names and whole phrases

### Added
- `[stt] vocabulary`: the names on the PC go first in Whisper's prompt (`stt/vocabulary.py`):
  the 25 most recent folders of Desktop and Documents (two levels, no generic or long names,
  "TESI" written "Tesi") and 12 shortcuts of the Desktop and Start menu, read in a thread every
  10 minutes, plus `vocabulary_words`. Never in the wake word's quick look.
  `compare_stt.py --engines nomi` measures it on the saved requests.
- A phrase left halfway (Whisper's "...", or a last word such as "e", "la", "cerca": "Apri
  Chrome e cerca..." on 26/10) waits up to `[vad] continue_s` (2 s) for the rest; both parts are
  transcribed together. Nothing more said: the first text is answered, without a second pass.
  `continued_from` in `metrics.jsonl`.
- The open windows' names go in Whisper's prompt too ("Finestre aperte: Blocco note."), read
  every 3 s (`[stt] vocabulary_windows`, 8): Store apps such as Blocco note have no shortcut and
  came out as "brocconote", "bacanoate" (26/10).
- Local commands also match by sound (`router/phonetic.py`): Whisper's capital letters are read
  as Italian letter names ("Claudio QDT" = cu-di-ti = "chiuditi", "QD" = "chiudi") and spellings
  that sound alike meet ("kiudi", "chiudi"). On the user's 294 saved requests it changes only the
  two "QDT"s.

### Fixed (logs of 26/10 evening)
- CLAUDIO's own voice coming back into the microphone stopped the reply when Whisper misheard
  it ("dell'università e lì" for "dell'universo è in
  linea", "Ah, che grande vista" for "Ah, il grande mistero"). The echo check now compares the
  sounds of the words (`intake.echo_of`), not only identical words; a phrase with the name is
  never echo unless the reply says the name.
- A short phrase with the name in the conversation window ("Claudio QDT.") was dropped as the
  TV: the name makes it a request.
- Haiku's system prompt: capital letters are spelled words, nonsense words are names of open
  windows, programs or folders that sound alike.
- Prompt caching: an explicit marker on the system prompt besides automatic caching. With 6
  turns of history, every request from the 7th dropped the oldest turn, changed the prefix and
  wrote ~5,000 tokens again (0.0007 $ instead of ~0.0002 $ with Haiku).

## [0.4.0] - file and folder search

### Fixed (the user's logs, 25-26/10)
- "Università" did not match the folder `UNIVERSITA'` (accent, apostrophe): the walk ran its
  3 s to the end. Names and searches are now compared folded (no case, accents, apostrophes,
  `_ - .` separators) and without spaces ("BB Port Windows", "BBPortWindows" -> `bbport-windows`).
- Names Whisper spells the English way are matched by sound ("Projecti" -> `PROGETTI`,
  "roket" -> `Rocket League`); a name holding some of the words is offered as similar
  ("Project Work" -> `PROGETTO IUM`).
- Filler words left in a search ("cartella progetti") are dropped.

### Added
- `[pc] folders_refresh_s` (900): every folder name under the roots is listed in the background
  at start and again every 15 minutes. A folder is found in milliseconds wherever it is, and a
  misheard name is compared with all of them. The Windows index and the walk still run when
  the list has nothing (a folder made after the last read, files). `open_path` with a wrong
  folder name uses the same list.

## [0.4.0] - Sonnet only when needed, "Claudio" wake word, local voice less robotic

### Changed
- `ask_sonnet` tool text: Sonnet is a rare exception (hard maths or logic, code, long
  analysis or plans); Haiku answers stories, jokes, chat and explanations itself.
- New `[claude] no_offer_phrases` (storia, barzelletta, poesia, raccontami...): if Haiku still
  asks for Sonnet on such a request, or a detail phrase matches, Claudio does not ask "Lo uso?"
  and Haiku answers (log "Sonnet chiesto per una storia", metric `escalated = skipped`).

### Added
- `[tts] jack_pitch_fix` (off until the user's A/B): RVC pitch cleanup against Qwen3-TTS's
  occasional robotic tone. Streamed first sentence: Applio 3.7.0's realtime pipeline bucketed
  the pitch with Hz limits on mel values (~6 buckets, ~2 semitones above training), now the
  training scale. Whole sentences: octave errors folded back, 1-2 frame unvoiced holes in a
  vowel filled, median-of-3 jitter filter (`smooth_f0` in `tts/jack_worker.py`).
- Worker `rvc: "none"` (Qwen3 alone) for diagnosis.
- `scripts/jack_variants.py`: variants F (pitch fix), T (F + temperature 0.8), Q (no RVC);
  `--from-log` now compares C/F/T/Q; the report measures every reply's pitch (octave jumps,
  flicker, melody spread) and lists the suspicious replies to listen to first.

### Fixed (the user's test, 25/10: "Claudio" alone fires rarely)
- The "claudio" model fires late, on the word after the name when it is said in one breath:
  Whisper's check got only the last 1.5 s, the "C" was cut off and it heard "l'audio" (8 of the
  rejected checks in the logs), so the user had to repeat. The check now hears the last
  `WAKE_CHECK_S` 2.5 s; the request keeps its 1.5 s lead-in.
- After the "claudio" model, a transcript starting with a word at most 2 edits from "claudio"
  ("l'audio", "audio", "fraudio") wakes too, but the request is verified (name or command). Not after "hey claudio", not in the middle
  ("alza l'audio"), not "radio" or "studio".
- A strong "claudio" (`[wakeword] unclear_min` 0.6) that Whisper hears as nothing or "Grazie."
  (its guess on a lone word: half of the user's "Claudio" on 26/10, at 0.86-0.95) now beeps and
  listens; the request is verified (name or local command), else dropped in silence (the user
  chose this over retraining).

## [0.3.2] - screen and terminal

### Added
- `look_at_screen` (level 1, last resort): a screenshot of the active window or of the screen,
  shrunk to `[pc] screenshot_side` (1024 px) JPEG, sent to Haiku as an image in the tool result.
  Never of a password manager, never saved.
- `run_command` (level 3, always): one PowerShell command per reply (`-NoProfile
  -NonInteractive`, encoded, never elevated, `command_timeout_s` 30 with the process tree
  killed, output cut at `command_output_chars` 2000). Deny list in `pc/terminal.py`, checked
  before asking and again before running. The purpose is spoken, the exact command is shown in
  the chat window (opened if needed) and in `conversazione.md`; only a spoken "confermo" runs it.
  `[pc] commands = false` removes the tool; Claudio running as administrator switches it off.
- "Ci guardo" before a slow action (search, read, screenshot) when Haiku said nothing yet,
  "Eseguo" after "confermo"; `tool_ms` in `metrics.jsonl`.

### Fixed (the user's v0.3.1 test, 24/10)
- File search read the Windows index display path, which on an Italian Windows is
  `C:\Utenti\...`: every result looked outside the home folder and was dropped, and the folder
  walk never ran. It now reads `System.ItemUrl` and walks whenever nothing allowed is left (25/10).
- A misheard name ("desi", "attesi" for "Tesi") finds nothing exact: the walk now offers
  similar folder and file names, and Haiku opens the only one or asks which (25/10).
- Replies with tools were long: Haiku narrated each step and read paths aloud. It now stays
  silent before a tool, says a few words after it and names folders without their path (25/10).
- Games from Steam or Epic ("Apri Rocket League") open: `.lnk`/`.url` shortcuts in the Start
  menus and on the desktop count as apps. Sentences of two tool steps keep a space between them,
  so the voice pauses ("La apro. Aperta.") (25/10).
- "Apri la cartella Progetti": a name Claude puts in the wrong folder is looked for in the
  user folder, Desktop, Documents, Downloads (also under OneDrive).
- Typing in Notepad needs no yes (`[pc] free_typing`); text of 40+ characters or with new
  lines is pasted (Ctrl+V, the clipboard is put back) instead of typed key by key.
- Haiku writes at once when asked to write something (no "che tema vuoi?") and says what it is
  about to do before "Confermi?".
- Short follow-ups in the conversation window ("Allora scrivi.") are answered, and a reply with
  a question near its end ("Che tema vuoi? Dimmelo e la scrivo.") waits for the answer.
- Level 3 question shorter: "Per procedere dì: confermo."
- (2nd test, 24/10 03:09) "Hey Claudio, confermo" said after the follow-up window closed now
  answers the pending action (it stays armed for 60 s after silence); a longer new request
  instead drops the action and is answered.
- Haiku no longer "admits" that a command it ran never ran: the history keeps a short note of
  the actions that really ran ("[Claudio ran: run_command ok]").
- Any folder or file is found by name (24/10: "Tesi" in Desktop\UNIVERSITA'): when the Windows
  index finds nothing the folders are walked breadth first, Desktop/Documents/Downloads first,
  skipping big trees (miniconda3, npm-cache...); `open_path` with a wrong folder looks the
  name up the same way.

## [Unreleased] - faster startup

### Changed
- Claudio listens much sooner (the user: "ci mette troppo tempo ad avviarsi"). The Qwen3-TTS worker
  (8-30 s) starts first and loads in the background instead of blocking everything; Whisper,
  wake word, voice and Claude load at the same time (`[startup] parallel`). A reply asked
  while Qwen3-TTS is still loading waits for it up to `[tts] jack_first_wait_s` (30 s), then the
  fallback voice speaks it; "basta" stops the wait.
- Once everything is loaded Claudio says "Sono pronto" (`[startup] announce_ready`), with the
  notices of a degraded start before it, between two requests, never over one.
- `console.log`: `Avvio: whisper 3.1 s, ...` (each loader) and `Avvio completo in N s`.

## [Unreleased] - 0.3.2 (understanding and interrupting)

### Added
- Misheard requests are understood (the user: "deve capire quello che ho detto veramente anche se
  Whisper capta male"). When Whisper doubted a request for Claude (`[stt] unsure_logprob`
  -0.2: on 25/10 the misheard ones scored -0.25..-1.1, the right ones -0.01..-0.17), Haiku
  gets `unsure` and up to `[stt] alternatives` (2) other transcriptions in the request's tag
  (~10-25 tokens, ~0.000003 $). The closed list's n-best is reused; otherwise one more Whisper
  pass (~120 ms), only on these requests. `stt_unsure`, `stt_alternatives`, `alternatives_ms`
  in metrics.jsonl.
- System prompt: real examples of Whisper's mistakes ("desi"/"attesi" for "Tesi", "pure sono"
  for "che ore sono", the name mangled at the start, noise as short English); Haiku acts on the
  likely meaning and asks only when the readings lead to different actions (~200 cached tokens).
- `search_files`: when the Windows index finds nothing (on 25/10 it missed Desktop\PROGETTI
  and Desktop\UNIVERSITA'\TESI, then found them later) the folders are walked, breadth first,
  and with no match the 5 names that sound most alike are listed ("desi" -> TESI).

### Fixed
- A reply cut short ("basta", or a new request said over it) stays in the conversation with a
  `[cut off]` note: "continua la storia" and "ripeti la storia" used to get "non ho nessuna
  storia" because only finished replies were kept.

### Changed
- Talking over a reply interrupts it (the user: "mentre sta rispondendo se gli parlo mi deve
  sentire"): a loud, close voice (`barge_in_min_dbfs` -30, stricter VAD 0.6, at least 300 ms)
  lowers the reply to `duck_volume` at once; when Whisper hears words (two or more, the name or
  a command) the reply stops and the phrase, heard to its end, is the next request
  (`wake_word = "barge_in"` in metrics). "basta" still only stops. Noise restores the volume;
  words mostly from the reply itself are its echo and are ignored. `barge_in_mode` = duck |
  stop | confirm. Slices checked every 1.2 s instead of 2 s.
- Long phrases are no longer cut at a short pause: after 1.5 s of speech the phrase needs
  800 ms of silence to end (`long_end_silence_ms`, `long_after_s`); commands still end after
  400 ms. `max_utterance_s` 8 -> 15 s.

### Added
- A reply cut by a new request goes on after it is answered (25/10): "raccontami una
  storia" ... "che ore sono?" ... "Sono le 19 e 44. Dicevo: ..." from the sentence that was cut.
  The cut reply is still read to its end from Claude (at most `max_tokens`, no extra call); not
  resumed after "basta", after a closer ("ok, va bene, grazie"), after a question it was asking
  ("Lo uso?"), or after `[conversation] resume_s` (60 s; 0 = never).

### Fixed (the user's test, 25/10)
- A noise Whisper writes as an interjection ("Mm-hmm.", "Ehm, mh.") no longer stops the reply:
  interjections do not count among the two words needed to take over.
- The level of the voice heard over the reply is logged (`barge_dbfs` in metrics.jsonl, and the
  dBFS of each phrase ignored as too quiet) to tune `barge_in_min_dbfs` on real data; what is
  heard but not taken as a request is logged at INFO.
- `scripts/compare_stt.py --engines turbo frase large-v3 --details`: the `frase` engine is turbo
  with a natural-sentence prompt (`--prompt` to try another).
- Whisper's prompt is now a few natural sentences instead of a list of commands: on the user's 23
  requests it fixed "pure sono" / "Chiaro son" -> "che ore sono", "Il punto è" -> "raccontami",
  "Projecti" -> "Progetti", at the same speed (108 ms). large-v3 understood about as much at
  twice the time (232 ms): turbo stays.

## [Unreleased] - personality

### Added
- CLAUDIO.md personality (`config/CLAUDIO.md`, copied to `data/CLAUDIO.md` at first start,
  never overwritten): the assistant's character, which everyone writes for
  themselves. Read once and sent after the system prompt (frozen, cached); HTML comments are stripped, the text
  is cut at `[claude] personality_max_chars`.
- `[tts] jack_language` ("Auto" or "Italian") for Qwen3: try "Italian" if accent or pace drift.

### Changed
- Replies: one short sentence, two at most; questions to the user in a few words.
- Language: Italian unless the request is plainly English or the user asks for English; never two
  languages in one reply. `[stt] other_confidence` 0.8 -> 0.9.
- Level 2 confirmation is just "Confermi?" (`[pc] confirm_brief`); level 3 still says what runs.

## [Unreleased] - 0.3.1

### The local voice's pronunciation (after the user's test, 23/10)
- Italian only for now (24/10): `[stt] languages = ["it"]` (no language detection, no
  English replies; the English voices are commented out), and Qwen3 is always told "Italian"
  (with "Auto" it guessed the language per sentence: Spanish/English stresses).
- `[tts] jack_temperature` (Qwen3 sampling) and `jack_rvc`:
  "blocks" (as before), "sentence" (Applio's offline pipeline on the whole sentence, rmvpe:
  fewer mangled words) or "auto" (blocks for a reply's first sentence, whole for the rest).
- Text for Qwen3-TTS goes through `tts/spoken_text.py`: symbols (%, €, °, &, +), acronyms (PC, USB,
  PDF), Markdown, links and emoji become Italian words before the numbers.
- The speaker renders up to 16 pieces ahead of playback (was 2), so whole-sentence RVC is
  ready before the sentence is due.
- `scripts/jack_variants.py`: the same replies in 5 settings, with WER, first audio and pauses;
  `--words` speaks candidate spellings of hard words.
- The user's pick by ear (24/10, variant C): `jack_temperature = 0.7`, `jack_rvc = "auto"`.
- `[tts.jack_words]`: respellings for words Qwen3-TTS said wrong ("PC" heard as "pace", English
  words like "file" read in English): `PC = "pì cì"`, `file = "fàiil"`, `download = "dàunlòud"` (the user's picks by ear), `Claude = "clòd"`, `desktop = "dèsk-top"` (25/10, from the user's real replies replayed with `--from-log`), ...
- Fixed: the whole-sentence RVC warm-up on silence gave a NaN pitch and a CUDA assert at worker
  startup; the pitch is now clamped (NaN = unvoiced).

### Added
- Claude acts on the PC (`src/claudio/pc/`, `[pc]` in `config/claudio.toml`): Haiku's tools
  `open_app` (Start menu apps, classic and Store), `open_path`, `search_files` (Windows Search
  index, folder walk as fallback), `list_windows`, `read_window` (UI Automation text, cut at
  `read_chars`, marked as data), `focus_window`, `press_keys`, `type_text`, `close_window`,
  `move_file`. Several tools per reply, up to `max_rounds` (4) round trips; the last round
  answers in words only. Tool definitions are part of the cached prefix.
- Safety levels fixed in code: level 1 runs at once; level 2 (type, close, move, any key not in
  `safe_keys`) makes Claudio say exactly what will run and ask "Confermi?"; the answer goes
  through the same checks as a local command's (short yes, voice near the microphone, voice
  only). The user's choice "Equilibrata": harmless keys without asking, apps from the Start menu,
  files only inside the user folder (`roots`), never overwritten, no programs opened as files,
  password managers never read.
- Every action is logged with level, outcome and `tool_ms`; `metrics.jsonl` gets `tools`,
  `conversazione.md` an "Azioni" line.
- Dependencies (Windows only): `pywinauto`, `psutil`.

### Fixed after the user's test of v0.3.0 (23/10)
- Self-activation (a 0.34 detection right after a reply): a wake below `[wakeword]
  confirm_below` (0.45) wakes only if Whisper hears the name or a local command.
- "Spiegami in dettaglio..." was answered by Haiku: `[claude] offer_phrases` propose Sonnet
  at once ("Lo uso?"), without a Haiku call; the tool description mentions detail too.
- Qwen3-TTS is the default voice (`engine = "jack"`, `effect = "none"`), 10% slower
  (`[tts] jack_speed = 0.9`: stretched before RVC, RVC raises the pitch back).
- Microphone: `input_device = "auto"` listens to every microphone for 0.6 s and uses the one
  that hears the most (Windows' own unless another is 10 dB louder or it is silent). After
  60 s below -50 dBFS it listens to the others with the stream still open and moves only to
  a louder one, without re-scanning devices (second test: the headset sends digital silence
  between phrases, and the re-scan broke the speaker's stream, PaErrorCode -9988).
  `input_device = ""` follows Windows' default microphone while running.
- "Claudio" alone wakes again: the `claudio` model is back (`threshold = 0.25`, `confirm =
  true`): Whisper checks every detection, so its noise costs a Whisper pass, not a wake.
  One "Claudio" fires the model on many frames: while Whisper checks, the rest of the burst
  is dropped (no extra checks, near miss rows or WAVs).

## [Unreleased] - 0.3.0

### Changed
- The rules that decide whether a phrase is a request (false wake, conversation window, retry,
  closed list) moved from `app.py` to `src/claudio/intake.py` (`RequestFilter.decide()` returns
  answer, relisten or drop and why). `Assistant` is the audio state machine only.
- Phrases ending with "?" skip the closed list (~100 ms): a question is for Claude.
- A level 2 "yes" is at most 3 words ("sì, va bene"): "sì, ma poi è andato via" is the TV.
  An answer to "Confermi?" quieter than `[noise] answer_min_dbfs` is not counted.

### Added
- Noise filter (`[noise]` in `config/claudio.toml`): a phrase no command understands does not
  reach Claude when it is short and Whisper was unsure of all of it, or when its speech is
  quieter than `min_speech_dbfs`. Drops are logged as `outcome = "noise"`, `drop_reason =
  "noise"`; every request now logs `stt_no_speech` and `stt_logprob` to tune the thresholds.
- `logging.retention_days` also deletes old `logs/sessions/`, `logs/audio/` WAVs and rotated
  `logs/metrics.jsonl.*` at startup.

## 0.2.2

### Added
- Sonnet when a request needs reasoning: Haiku hands it over with the `ask_sonnet` tool (after a
  short "Ci penso un attimo."), or the user asks directly ("pensaci bene", "think hard").
  `[claude] smart_model`, `smart_effort`, `smart_max_tokens`, `escalate`, `smart_phrases`; both
  calls are counted by the spending counter. Sonnet without prices in `pricing.toml` stays off.
- Prompt caching (automatic `cache_control`): from the second turn of a conversation the history
  is read from the cache. `[claude] cache`.
- Claude knows the local date and time (in the user message, after the cached prefix).
- Writing to Claudio from the chat window: a text box under the chat. The window puts the message
  in the `inbox` table of `data/claudio.db`, the assistant answers it between spoken requests
  (written reply only, `[chat] speak_typed`). `POST /api/send` needs JSON, no foreign Origin and
  the random token of the page. Level 2-3 actions written there need a spoken confirmation.

### Fixed (the user's test, 23/10)
- After Haiku's "Ci penso un attimo." the voice waited for Sonnet (no space between the two
  replies kept the first sentence open).
- Sonnet never runs without a yes (23/10): Haiku proposes it with `ask_sonnet`, Claudio
  asks "Lo uso?"; "sì" -> Sonnet answers the original question, "no" -> Haiku does. "pensaci
  bene" still asks Sonnet directly (that is the request). Haiku keeps short or unclear requests.
- In the conversation window every phrase of 3+ words is answered until "basta" or silence
  (`[conversation] only_addressed = false`; true brings back the TV filter).
- The chat window says why a message could not be sent; the server logs refused messages.

### Changed (latency)
- The HTTPS connection to the API opens at the wake word (free models lookup) and stays open 60 s
  (`[claude] keepalive_s`; httpx closed it after 5 s): no TCP/TLS handshake on the request.
- The first piece of a reply may end at a comma once it is 25 characters long
  (`[tts] first_clause_chars`), and the prompt asks for a short first sentence: the voice starts
  before the whole first sentence has arrived.

## 0.2.1

### Added (chat window)
- `claudio --ui` opens the chat in its own window (pywebview/WebView2 over a local FastAPI
  server on 127.0.0.1, read-only, Host header checked): every conversation, search across all of
  them, Claudio's answers with route/model/cost/latency, today's spending. Updates live while
  Claudio runs. The window and the assistant are separate processes sharing `data/claudio.db`.
- `src/claudio/chat/`: `ChatStore` (SQLite, WAL) fed by `MetricsWriter`; also the base for the
  Phase 4 memory.
- `logging.retention_days` (30): the chat database forgets older messages at startup (privacy).
- The running assistant opens the chat window by voice: "apri la chat", "chat", "fammi
  scrivere" (and "chiudi la chat"), local commands at no cost (`action = "chat"`,
  `src/claudio/chat/launcher.py`). The window is `claudio --ui` in a child process and closes
  with Claudio; `--ui` alone still works, read-only. It logs to `logs/chat-window.log.jsonl`.
- Spoken notice at startup when Claudio runs degraded: the Qwen3-TTS worker did not start, or Whisper
  fell back to the CPU.

### Fixed
- The Qwen3-TTS worker died at startup (`ImportError: cannot import name 'Number' from 'numbers'`):
  `tts/numbers.py` shadowed the standard library for the worker script, so Claudio spoke with
  Kokoro. Renamed to `tts/number_words.py`; a test keeps stdlib names out of `tts/`.
- The CUDA libraries are a default dependency group (`gpu`): a plain `uv sync` removed the old
  `--extra gpu` and Whisper ran on the CPU (STT 1.5-2.9 s instead of 0.1-0.3 s). CI skips them.
- Qwen3-TTS read some numbers in Spanish ("22", "51" with language Auto): digits are now spelled out
  in Italian before the worker (`tts/number_words.py`).

## 0.2.0

### Fixed (code review)
- `Assistant.history` keeps the last 200 interactions only (was unbounded).
- `console.log` (5 MB x 3 copies) and `logs/metrics.jsonl` (5 MB, 3 copies) rotate.
- CI: `permissions: contents: read`; actions pinned to a commit SHA.
- `Responder` and `Speaker` protocols declare everything `Assistant` uses: no more `getattr`.
- "go" alone no longer counts as a yes.

### Added
- The local voice (`engine = "jack"` in `[tts]`): Qwen3-TTS 0.6B fine-tuned for
  Italian + RVC, in a separate worker process (`src/claudio/tts/jack_worker.py`, own venv
  built by `scripts/setup_jack_worker.ps1`: torch stays out of Claudio's venv). The audio is
  played as it is generated (first chunk ~0.3 s). If the worker cannot start, dies or does not
  answer in time, Kokoro/Piper speaks and the worker restarts in the background. "basta" stops
  the generation too. English replies keep Kokoro/Piper. `scripts/try_jack.py` is the manual test.
- Claude answers what no local command understands (`src/claudio/brain/`): Haiku 5.5 by
  default, streamed sentence by sentence to the voice, in the language of the request (or
  Italian when that language has no voice). Short spoken style, no Markdown. `[claude]` in
  `config/claudio.toml` (model, `max_tokens` 300, effort low, thinking off, timeout 10 s,
  history of 6 turns reset after 5 min of silence); `enabled = false` keeps CLAUDIO local-only.
- The API key comes only from `.env` (`ANTHROPIC_API_KEY`, see `.env.example`), never logged.
- Every call goes through the spending counter: blocked at 100 % of the daily budget (a spoken
  sentence, no request sent), the 80 % warning said before the reply once a day, tokens
  (cache read/write included), model and TTL logged and stored in `data/spend.db`.
- "basta" while Claude speaks closes the API stream; the tokens already generated are still
  counted (output estimated from the text). "ripeti" repeats Claude's reply too.
- Missing or invalid key, network errors, API errors and refusals become one short spoken
  sentence: Claudio keeps working. A model missing from `pricing.toml` switches Claude off.

### Changed
- Conversation window: a phrase that no command understands goes to Claude only when it sounds
  addressed to it (a question, a request verb such as "dimmi" / "spiegami", or the name) and has
  at least `[claude] conversation_min_words` words; anything else still ends the window in
  silence, so the TV costs nothing.
- Closed list only for requests of at most `[stt] closed_list_max_words` (5) words: longer ones
  go straight to Claude, ~150 ms sooner and without being turned into a similar command.
- The wake word verifier still runs before Claude: a false wake never reaches the API.

- Every run gets a folder `logs/sessions/<date>_<time>/` (e.g. `2026-10-20_16-32`) with
  `console.log` (the console, line by line) and `conversazione.md` (each request: time, wake
  word, what was heard, Claudio's reply, latency, Claude's tokens and cost). The newest 30 are
  kept (`[logging] keep_sessions`). The reply text is also in `metrics.jsonl` (`reply`).
- After a Claude reply that ends with a question ("Da dove parti?"), the answer in the
  conversation window goes to Claude even when it is one word ("Milano.").

### Fixed
- A question said after a pause ("Hey Claudio" ... beep ... "come ti chiami?") was dropped as
  a false wake: its transcript has no name. Now, when the request is not a command, a quick
  Whisper pass on the wake word audio (~100 ms) keeps the wake if the name is there
  (`wake_check`, `wake_check_ms` in `metrics.jsonl`). "Hey, ciao, come stai?" is still dropped.

## 0.1.2

### Added
- Spending counter, ready for Phase 2: prices and cache multipliers in `config/pricing.toml`
  (Haiku 5.5, Sonnet 5.5, Opus 5.5; cache writes 1.25x at 5 min and 2x at 1 h, reads 0.1x or the
  model's own price), a SQLite ledger in `data/spend.db` with one row per call (model, TTL,
  input/output tokens, `cache_creation_input_tokens`, `cache_read_input_tokens` and their 5 min /
  1 h split, cost), a daily budget (`[cost] daily_budget`, 1 USD) announced once a day at 80 %
  and blocking Claude at 100 %. Local commands never count and keep working. Voice command
  "quanto ho speso oggi" / "how much did I spend today". Tested with fake `usage` objects only.
- Safety levels with spoken confirmation: `level = 2` in `commands.toml` asks the command's
  `confirm` question and listens for the answer without the wake word; only a clear yes runs
  the action, while a no, silence or anything unclear cancels it. `level = 3` accepts only an
  explicit "confermo" / "I confirm". Every question and answer is logged. "chiudi la finestra"
  (Alt+F4 on the window in front) is the level-2 test command.
- Conversation window: after a reply CLAUDIO listens for 6 s more without the wake word
  (`[conversation] window_s`, 0 = off). It closes on silence, on "basta", or on anything no
  command understands (no "Questo non lo so fare" for the TV).
- Barge-in: while speaking, a second Silero VAD and a quick Whisper pass listen for "basta" /
  "stop" / "zitto" and cut the reply short (the audio is queued in 0.1 s slices). An
  interrupted confirmation question cancels its action. `[conversation] barge_in`.
- "ripeti" / "non ho capito" says the last reply again, in its language and voice.
- Media keys: play/pause, next and previous track ("metti in pausa la musica", "canzone
  successiva", "salta 3 canzoni", "canzone precedente").
- Wake word verifier (`wakeword.verify`, on): a wake is kept only when Whisper heard the name
  among the first words or the request is a local command; otherwise it ends in silence
  (`outcome = false_wake`). Fixes "Hey, ciao, come stai?" (0.98) answering "non ho capito".
- Closed list (`stt.closed_list`, on): a request no command understands gets one more Whisper
  pass with 5 hypotheses, and the first that is a known command wins (`closed_list_from`,
  `closed_list_ms` in `metrics.jsonl`).
- `scripts/compare_stt.py`: the saved requests through Whisper turbo, large-v3, the closed list
  and Parakeet TDT 0.6B v3 (onnx-asr, optional), with commands understood, median and p90 time,
  and how many the wake verifier would drop.

### Fixed (robustness)
- An unplugged microphone logged a warning every second: now one warning, one every ~30 s while
  it stays missing, and a line when audio flows again.

### Fixed
- A reply stopped before its end (an error in the audio output) could hang the speaker forever
  while the next sentences were queued.

### Changed
- Fast Italian heard as English (live test of 19/10: "cue the calculator", "come with me"):
  English must now be 80 % sure (`stt.other_confidence`), and a request heard as English that no
  command understands is transcribed again in Italian (`stt.retry_in_first_language`, only then,
  about 120 ms). The `metrics.jsonl` row keeps the first text (`retried_from`, `retry_ms`).
- Version 0.1.2 (`claudio --check` printed 0.1.0 during v0.1.1).

## [Unreleased] - 0.1.1

### Added
- Wake word training kit in `scripts/wakeword/` for "Hey Claudio" and "Claudio": synthetic
  voices (Piper Italian voices, 904 English speakers reading Italian, Kokoro voices blended in
  pairs) from slow to very fast speech and with light mispronunciations, similar words as
  negatives ("audio", "chiudi", "hey Claude"), augmentation with numpy and scipy only,
  openWakeWord's network trained in two rounds in three variants, and a per-threshold report on
  the user's held-out takes through the real streaming detector. A Colab notebook
  (`train_claudio.ipynb`, CPU runtime) runs it all, stops at the first failed step, and after a disconnect resumes where it stopped; new or redone
  takes are picked up without starting again from scratch.
- `record_samples.py` guides the recordings: a different way of speaking every five takes
  (fast, quiet, from 2 m, "Ehi", a missing letter, followed by a command), ordinary sentences
  without the wake word, room noise with and without the TV, and `pack` for the Colab zip. New
  takes never overwrite old ones; `r` redoes the previous take, the last one included.
- Second chance for the wake word: when the model's score peaks between `near_miss_floor`
  (0.15) and the threshold, Whisper listens to the last 1.5 s (no prompt, greedy, a few tokens;
  nothing kept for the language fallback) and, if it hears the name, CLAUDIO wakes as if the
  model had fired. At most one check runs at a time, never over a request already under way, and
  Whisper is used by one thing at a time. `wakeword.second_chance = false` turns it off. The
  `metrics.jsonl` row keeps what Whisper heard (`second_chance`, `second_chance_ms`).
- System voice commands, local and free: "vai in pausa" or "vai a dormire" (CLAUDIO then
  answers only "svegliati" and "spegniti", and every other request gets a low beep), "svegliati",
  and "spegniti", which closes CLAUDIO cleanly after saying "A presto.". Shutting down needs one
  of its exact phrases (`exact = true` in `commands.toml`), so "spegni" or "spegni la luce" never
  close it.

- English next to Italian. Whisper picks the language of every request among
  `stt.languages` (`["it", "en"]`), reusing the encoder pass of the transcription, so it costs
  almost nothing; below `stt.language_confidence` (0.6) the previous request's language stays.
  Every command has English phrases and replies (`phrases_en`, `reply_en` in `commands.toml`),
  time and date are said in English too, and the reply follows the language of the phrase
  recognised ("open chrome" is answered in English even if Whisper guessed Italian). English
  replies have their own voice with the same effect: Kokoro `am_michael` (one model in memory for
  both languages) or Piper `en_US-ryan-low`, downloaded by `download_models.py`. Whisper's known
  English hallucinations ("Thanks for watching!") are dropped like the Italian ones.
- CLAUDIO's own messages (console, log files, `--check`, errors) in Italian or English with the
  `language` setting; a test checks that every message has its English version.

### Changed
- The wake word is now our own "Hey Claudio" (`hey_claudio`, threshold 0.30), trained on the user's
  voice: on his 50 takes it hears 44 (the first training heard 31), 13 of 14 that it never
  learned from, and wakes 0 times in the room noise; the weakest ways of speaking (fast,
  distracted, "Ehi", a missing letter, quiet) are heard 4 times in 5. "Claudio" alone is trained
  too but hears 9 takes in 50 and wakes 60 times an hour in the noise, so it is left out of the
  config. Known: "Hey, ciao, come stai?" wakes it (0.98), it starts like the wake word. The
  training ran without AudioSet's sounds (its download fails) and with ESC-50 and the user's noise.
  Whisper's prompt spells "Hey Claudio" again.
- The message for a missing wake word model now says to copy a model you trained into
  `models/wakeword/` (it used to point only at `download_models.py`, which cannot fetch it).
- Wake word training, second round, after the first models heard the user's own voice badly
  ("Hey Claudio" 31 takes in 50, "Claudio" alone none): two fifths of every batch of positives
  now come from his takes (each repeated 60 times with different noise) instead of being lost
  among thousands of synthetic windows; each checkpoint is judged at its best threshold within
  the false wake limit, on his held-out takes as well as the synthetic ones (before, at a fixed
  0.5, where a model that was quiet and deaf could win); each model tries three settings and
  keeps the best; "Claudia" is no longer a negative (it differs from "Claudio" by one vowel and
  refusing it taught the single-word model to refuse the real word); the false wake limit is
  one per validation hour instead of one every two. The report also says how many of the takes
  it learned from it hears, which ordinary sentences wake it (with the sentence said), whether
  the model works at all (`healthy`, `problems`) and which variant and settings won.
- The training keeps what it made and says what it was made from: every variant trained is
  saved as soon as it ends (a disconnect costs only the one in progress, and a variant that
  fails does not stop the others), and clips, features and models are made again by themselves
  when the recordings, the noise recordings, the options (`--steps`, `--real-copies`,
  `--target-fph`...) or the scripts change, not only when someone remembers to bump a number.
  Options that cannot work are refused before the hours of synthesis. The notebook checks the
  zip before touching the session, prints the version of the scripts, and has a `force` box.
- The ordinary sentences to record are 38: the two with "Claudia" are out. A take of a sentence
  with "Claudia" is left out of the zip and of the benchmark, however it was recorded: the
  script now writes what each take says (`prompts.json`; the first version's takes are
  recognised by their number). `record_samples.py wakeword --styles veloce,distratto` records
  only some ways of speaking.
- "Claudia" is no longer refused by the router: after a wake it is dropped like any other
  spelling of the name ("Claudia, apri Chrome" opens Chrome).
- The tests ignore the `.env` of the PC they run on.
- README in English, with the Italian version in `README.it.md`; CHANGELOG in English.
- `stt.language` is now `stt.languages` (`language` still fixes a single one), and Whisper's
  prompt is per language in `[stt.prompts]`. `router.unknown_reply` and the new
  `router.error_reply` take one text per language (a plain string still sets the Italian one).
- A command said before the name is understood: "Svegliati, Claudio", "Apri Chrome, Claudio",
  "Wake up, Claudio" (before, the name was taken as the start of the request and the command
  was lost).
- `keywords_xx` in `commands.toml`: words a fuzzy match must contain, so "What's the weather
  today?" is no longer answered with the date.

### Fixed
- An unsure language detection falls back to the language of the last real request, never to
  that of the start-up warm-up, a lone wake word or a dropped hallucination.
- "Shut down the..." (a pause mid-sentence) and "shut down by ten" no longer close CLAUDIO:
  a command with `exact = true` must be all that was said.
- "Turn the volume on" turned the volume down; it now turns it up.
- A reply without its English text, or a language without its own voice, is said in Italian
  with the Italian voice instead of mixing them. `--text` starts from the first of
  `stt.languages`, like the live assistant.
- Settings in `.env` from v0.1.0 keep working: a plain-text `CLAUDIO_ROUTER__UNKNOWN_REPLY` no
  longer stops CLAUDIO from starting, and `CLAUDIO_STT__INITIAL_PROMPT` again replaces the
  first language's prompt. `CLAUDIO_STT__LANGUAGES` takes `it,en` as well as JSON, and a value
  that cannot be read gives a configuration error instead of a traceback.
- Configuration errors are in English too with `language = "en"`, and `--check` no longer warns
  about a missing Piper English voice when Kokoro speaks English.

## [0.1.0] - 2026-10-19

First iteration of Phase 1: a working skeleton, all local, no API calls, tuned with live tests
on the user's PC.

### Added
- Full pipeline: microphone (sounddevice, 16 kHz, 80 ms blocks) → openWakeWord (ONNX) → beep →
  Silero VAD v6 through onnxruntime (no PyTorch) with 800 ms of pre-roll → faster-whisper →
  local router → Piper, streamed sentence by sentence.
- State machine `IDLE → LISTENING → TRANSCRIBING → RESPONDING → SPEAKING`, 4 s timeout without
  speech and 8 s maximum per request; the wake word is ignored while CLAUDIO works or speaks.
- Several wake words at once, each with its own threshold (ready for "Hey Claudio" + "Claudio");
  `hey_jarvis` as a placeholder until the custom models are trained.
- STT: `large-v3-turbo` float16 on CUDA, automatic fallback to `small` int8 on the CPU; filter for
  Whisper's known hallucinations ("Sottotitoli creati dalla comunità Amara.org", prompt echo).
- Router with 10 commands in `config/commands.toml` (time and date separate), text normalisation
  and exact + fuzzy matching (rapidfuzz); numbers for the volume ("alza il volume di 10").
- Level 1 actions: Chrome, Downloads, Documents (the real folders, even when moved to OneDrive),
  File Explorer, Notepad, Calculator, volume/mute keys through the Windows API, time and date
  aloud.
- Audio devices by name: when names tie WASAPI wins (lower latency, with Windows' sample rate
  conversion); the name is resolved again every time the microphone is reopened.
- Near-silent audio never reaches Whisper (avoids "Buon appetito!" and the like on silence).
- TOML configuration + environment variables with clear error messages (pydantic-settings).
- Console logs and rotating JSON files; M1/M2 metrics for every request in `logs/metrics.jsonl`.
- Listening diagnostics: for every request the microphone level (`input_dbfs`), the VAD's highest
  confidence (`vad_max`) and a WAV of what CLAUDIO heard in `logs/audio/` (last 50).
- More tolerant listening after the beep (from the first live test): VAD threshold 0.4, 64 ms of
  speech to start, 800 ms of audio kept before the start, 4 s to begin speaking.
- Whisper starts without contacting huggingface.co when the model is already downloaded.
- Missed wake words (a peak above 0.15 that did not reach the threshold) are logged in
  `metrics.jsonl` as `near_miss`, with audio.
- Digital microphone gain (`audio.input_gain_db`) and a log warning when the voice arrives too
  quiet; every request also logs the voice's peak (`speech_dbfs`).
- Commands said in one breath ("hey jarvis che ore sono"): if the wake word fires late, the words
  said just before it are added to the request and the wake word is removed from the
  transcript. If the request holds only the wake word, CLAUDIO listens again without losing what
  was said in the meantime.
- Scripts: `download_models.py`, `check_gpu.py`, `list_audio_devices.py`, `record_samples.py`,
  `benchmark_latency.py`, `benchmark_tts.py`; instructions to train the wake words.
- `uv` with `uv.lock` (resolved for Windows) and a `requirements.txt` export.
- 252 fast tests + 15 on the real models; CI on `windows-latest`.
- Male voice Nicola (Kokoro-82M, ONNX, local) as the default voice; Piper stays as the automatic
  fallback if Kokoro does not start. The phonemes come from the espeak-ng already bundled with
  Piper, so nothing else to install. `tts.length_scale` sets the speed of both voices (default
  0.77, i.e. +30%).
- Robotic tone (`tts.effect`): `ultron_estremo` by default (a lower copy, distortion, ring
  modulation and metallic echo), plus `estremo`, `ultron`, `jarvis` and `none`; about 5 ms per
  sentence.
- Automatic microphone level (`audio.auto_gain`, on): after every request CLAUDIO corrects the
  digital gain towards -20 dBFS peaks (+3 dB at a time, -6 dB when clipping), between 0 and
  +30 dB, and saves it per microphone in `data/audio_level.json`. The level measures only the
  voice, and every request also logs clipping (`clipped`) and gain (`gain_db`).
- Without `audio.output_device` CLAUDIO speaks through Windows' default output of the moment
  (read with Core Audio for every sentence): switching it while CLAUDIO runs no longer needs a
  restart.
- `benchmark_latency.py --replay` runs the requests saved in `logs/audio` through the real
  pipeline (without running actions), to compare on one's own voice how much audio before the
  wake word to give Whisper (`--lead-in`) and the beam (`--beam`). On the user's first 22
  recordings, cutting the wake word out of the audio made things worse (10 commands understood
  instead of 13), because the command is glued to it: so everything stays, and Whisper's prompt
  spells "Hey Jarvis".

### Changed
- The default microphone and output move from MME to WASAPI, which has less latency.
- Whisper with beam 5: on the user's 33 recordings it understands 25 commands instead of 19, with
  only 2 ms more on the GPU (about 106 ms).
- A more sensitive wake word: `hey_jarvis` threshold at 0.22. In the user's last test the missed
  attempts reached 0.23-0.31 and had to be repeated.
- Whisper's prompt no longer contains "Claudio" while the wake word is "hey jarvis": Whisper
  copied it into the text ("E il Jarvis, Claudio, sono").

### Fixed
- The wake word said fast and mangled by Whisper at the start of the request ("E il jarviso che
  ore sono", "Ejci Arvis, …") is now removed before looking for the command.
- Whisper could loop ("Ciao, ciao, ciao…" for 100 words) on confusing audio: it now stops at 80
  tokens and such repetitive text is discarded.
- Kokoro and Piper in the same process (tests, `benchmark_tts.py`, the Piper fallback)
  initialised espeak-ng twice: on Windows the second time corrupted its phoneme tables, and both
  voices spoke nonsense (or the program closed). Kokoro now uses Piper's espeak-ng.
- Nicola dragged the syllables with soft "c" and "g" ("calcolatrice", "dieci"): the affricates
  now reach Kokoro as one sound, as in its training.

### Notes
- Checked on the user's PC: CTranslate2 4.8.3 runs on the RTX 5070 Ti; median M1 564 ms (p90
  764 ms) over 44 requests, with Whisper at about 128 ms.
- Still to try: 30 minutes of TV or music to count false wakes at the 0.22 threshold, and
  unplugging and replugging the microphone while CLAUDIO runs.
