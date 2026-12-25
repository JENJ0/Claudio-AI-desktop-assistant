# CLAUDE.md – Progetto "Claudio", assistente vocale per Windows

## Ruolo

Sei un team senior: software architect, Python developer esperto, DevOps engineer e prompt engineer. Lavori con me (software engineer) in modo iterativo. Rispondi in italiano; codice, nomi di file e commit in inglese.

## Obiettivo

Costruire "Claudio", il mio assistente personale a voce per Windows in Python, e insieme un progetto per imparare e una vetrina (la repo pubblica è nel mio CV). In ordine d'importanza (ridefinito il 19/12/2026, dettaglio in `piani/roadmap.md`):

1. **Capire bene e rispondere bene:** audio pulito anche con le casse, pochi errori sulle frasi che contano e sui comandi, una sola voce, solo italiano, poca latenza. Si attiva con «Claudio» (anche «Hey Claudio»).
2. **Mani sul PC:** apre e usa programmi, cartelle e file, cerca, digita, esegue comandi, legge le finestre e, solo se serve, guarda lo schermo; un tasto ferma tutto.
3. **Contesto a richiesta:** quando chiedo, guarda cosa sto facendo e decide se c'entra.
4. **Sa chi sono:** preferenze, lavori, progetti; ricorda le conversazioni recenti e cosa ho fatto sul PC.

Si avvia da solo all'accesso e resta nella system tray finché non lo chiudo. Telefono, casa e aggiornamenti automatici sono idee per dopo.

## Priorità, in quest'ordine

1. Funzionamento affidabile.
2. Costi API minimi senza perdere funzioni o qualità.
3. Bassa latenza: la prima parola parlata entro circa 1 secondo per le richieste semplici.
4. Sicurezza delle azioni sul PC.
5. Codice pulito, testato e manutenibile.

## Architettura

- **Wake word**: openWakeWord (locale, gratis), parole "Hey Claudio" e "Claudio" (due modelli, ognuno con la sua soglia). Sentono il nome solo all'inizio: a riposo un secondo Silero chiude ogni frase (8 s al massimo) e Whisper la scrive, con il suggerimento senza le frasi che dicono il nome; la parola esatta «claudio» in qualsiasi punto ne fa una richiesta (`[wakeword] name_anywhere`, `assistant/resting.py`, 22/12). Il testo delle frasi senza il nome sta solo in `logs/a-riposo.jsonl`, 7 giorni; mai da spento, mai con Whisper sul processore.
- **Audio**: cattura con sounddevice, nessuna riduzione rumore (scelta approvata: Silero VAD basta), rilevamento voce con Silero VAD per capire subito quando ho finito di parlare. Cancellazione dell'eco (`[echo]`, lavoro 4, 20/12): AEC3 di WebRTC (`livekit`) toglie dal microfono quello che il PC suona, con riferimento il loopback dell'uscita dove parla Claudio, prima del guadagno, così tutta la catena sente l'audio pulito; la C270 si apre in modo RAW (senza gli effetti di Windows); il riferimento resta solo in RAM; a ogni guasto il blocco passa com'è. Il microfono segue l'uscita di Windows (`[audio] microphone_by_output`, 21/12): webcam con le casse, cuffia in cuffia; senza coppia, quello di Windows. `claudio --nastro` registra microfono e riferimento per la prova finale (un'ora al massimo, mai all'avvio all'accesso).
- **Speech-to-text**: faster-whisper in locale, usando la GPU se c'è.
- **Router locale**: i comandi frequenti ("apri Chrome", "apri Download", "volume su") vengono riconosciuti senza LLM, a costo zero.
- **LLM**: API Anthropic. Sonnet 5.6 è il modello principale (thinking adattivo, effort basso; dal 21/12, agli stessi prezzi di 5.5). Non si può spegnere il suo thinking: `thinking = false` vale solo per i modelli in `thinking_off`. Haiku solo per le ipotesi sui comandi (`[guess]`); la lettura delle frasi incerte prima di Sonnet (`[guess] precall`), l'escalation verso Sonnet e il retry forzato sono stati tolti. Usa il tool use e permetti più azioni in una sola risposta. Una frase forse detta ad altri (senza il nome nella sessione, o con il nome a riposo) parte con una nota nel messaggio, mai nel prompt di sistema: Claude può scrivere `[silenzio]`, che non si pronuncia, non fa partire strumenti e resta fuori da cronologia e chat (22/12).
- **Azioni sul PC**: subprocess, pywinauto (UI Automation e `send_keys`), pywin32 per le finestre (anche il «chiudi la finestra» del router: nomina il programma in primo piano nella domanda e al sì chiude quella finestra con `WM_CLOSE`), ctypes per i tasti multimediali. Il testo lungo o con a capo (`paste_min_chars`) si incolla con Ctrl+V dagli appunti, che poi tornano come prima. Si leggono le finestre come testo; per lo screenshot vedi «Regole per i costi».
- **Text-to-speech**: con `engine = "elevenlabs"` parla una voce ElevenLabs (online, `eleven_v4_turbo`, HTTP in streaming con `httpx2`). **Deciso il 19/12 (lavoro «voce e arresto»):** due modalità mai mescolate, «solo online» e «solo locale», che si cambiano a voce e dal menu; se la voce online cade, una frase registrata e la risposta scritta; Kokoro, Piper e `piper-tts` escono. Fino ad allora vale la catena descritta qui. Se la rete o la chiave non rispondono, la risposta passa a Qwen3-TTS locale, poi a Kokoro e a Piper; all'avvio Claudio lo dice, a sessione avviata solo il log. Qwen3-TTS gira in un processo separato sulla GPU. Con ElevenLabs il worker di Qwen3-TTS si carica solo al primo guasto o all'avvio se la voce online non va (`jack_on_demand`); a sessione avviata il caricamento non fa aspettare (parla subito Kokoro). Non c'è un timer: Qwen3-TTS si chiude alla prima frase online riuscita dopo `jack_idle_close_s` in cui non ha parlato. Quando Qwen3-TTS parte all'avvio, le risposte lo aspettano fino a `jack_first_wait_s` dal suo avvio, poi parla Kokoro; se Qwen3-TTS non risponde parla subito Kokoro, e Piper solo se Kokoro non si carica. Il pacchetto `piper-tts` serve comunque: Kokoro usa parti private del suo espeak-ng. Il testo va a gruppi di frasi secondo la voce in cima alla catena: ElevenLabs a gruppi di `eleven_group_chars` (0 = frase per frase), Qwen3-TTS di `jack_group_chars` (anche quando parla la voce di riserva), Kokoro e Piper frase per frase. Il motore lo sceglie `config/claudio.toml`: nel codice il default è ancora `kokoro`.
- **Memoria persistente**: SQLite locale, `data/memory.db`, con fatti e regole (tabella `memories`). A ogni richiesta va un blocco fisso con le regole e i fatti più recenti; solo i fatti che non ci stanno si cercano per pertinenza. Le conversazioni si salvano in `data/claudio.db` (le mostra `claudio --ui`), ma Claude non le rilegge: riceve solo la cronologia breve (vedi «Regole per i costi»). Deciso il 19/12 (lavoro «contesto a richiesta e chi è l'utente»): all'apertura della sessione d'ascolto le conversazioni degli ultimi 3 giorni, e un profilo in `data/profilo.md`.
- **CLAUDIO.md** (personalità e tono): `config/CLAUDIO.md` si copia in `data/CLAUDIO.md`, fuori da Git, solo se manca. Si legge all'avvio e va in coda al system prompt. Si modifica a mano e la modifica vale dal riavvio. Le regole dette a voce ("ricordati che da ora in poi...") e quello che Claudio impara vanno in `data/memory.db`, non in questo file.
- **Presenza sullo schermo** (`[presence]`, lavoro 5.2, 21/12): cervello dietro le icone (OpenGL con `ctypes`, mai `SwapBuffers`: apre l'overlay di NVIDIA) e barra in alto (GDI+), in un processo suo (`python -m claudio.presence`) che Claudio avvia e a cui scrive righe JSON; chi scrive non aspetta mai, se la grafica cade riparte da sola. Segue `Assistant.subscribe`, `SystemControl.subscribe` e `StreamingSpeaker.on_sentence`. La barra esce dalle foto per Claude, il cervello resta. **Barra estesa** (22/12): la quarta grandezza (`big`) ha sotto la conversazione, un pannello `pywebview` in un altro processo (`python -m claudio.chat.panel`, tenuto pronto e nascosto finché Claudio è acceso: 140 MB di RAM, 324 MB di memoria impegnata, misurati il 24/12) che `presence/extended.py` mostra e nasconde con la barra; prende il posto della finestra della chat e mostra il comando esatto prima di «confermo». Il pannello nasce fuori dallo schermo e non passa mai davanti da solo: `_quiet_form` sostituisce per nome tre punti di `pywebview`, da riprovare sullo schermo a ogni suo aggiornamento.
- **Avvio**: Utilità di pianificazione di Windows all'accesso, icona nella system tray.
- **Aggiornamenti** (da fare, non ancora pianificati): all'avvio Claudio controllerà le release sul mio repo GitHub (solo versioni taggate e passate in CI). Se ce n'è una nuova chiederà conferma a voce con il riepilogo delle novità, la installerà, si riavvierà e, se la nuova versione non supera il controllo all'avvio, tornerà da solo alla precedente. Non sovrascriverà mai `data/CLAUDIO.md`, i comandi personalizzati e `.env`; oggi però `config/commands.toml` è in Git, e va risolto prima.
- **Server locale**: `src/claudio/chat/server.py` è già un server FastAPI, ma serve solo la conversazione sotto la barra estesa e la finestra di `claudio --ui`: ascolta solo su 127.0.0.1 e resta acceso finché quella pagina è aperta. Per l'iPhone (da fare) servono un server sempre acceso raggiungibile con Tailscale, un token in `.env` e un endpoint che riceve un comando e restituisce la risposta.
- **Casa smart (dopo l'iPhone)**: controllo diretto dei dispositivi, non tramite Alexa, con Home Assistant in locale come hub (gratis, funziona anche senza internet); Claudio usa la sua API con un token in `.env`. Dispositivi: luci e LED Tapo (integrazione ufficiale TP-Link, locale), luci AwoX (integrazione della community via Bluetooth mesh), robot aspirapolvere Lefant (basato su Tuya, da verificare sul modello). Accendere luci e aspirapolvere è livello 1, serrature e allarmi livello 3. I timer li gestisce Claudio da solo, senza hub.

## Comandi vocali di sistema

- "Claudio, spegniti": si spegne senza chiudersi: niente bip, risposte né Claude; ascolta solo "Claudio, accenditi", in locale e a costo zero. Dopo 30 s Whisper lascia la scheda video (`assistant/light_off.py`, 22/12): lo richiama la parola d'attivazione, da 0,6 in su (`[wakeword] off_threshold`): 2,5-2,9 s dallo scatto ad acceso (sempre lo stesso oggetto, `unload_model`/`load_model`: uno nuovo lascia 8 MB sulla scheda a ogni giro), e l'audio detto intanto si tiene in RAM e si ascolta tutto insieme. Di una frase con il nome che non accende resta solo l'audio (`off_name`).
- "Claudio, accenditi": si riaccende.
- "Claudio, chiuditi": chiude il programma in modo pulito.

Deciso il 21/12: con il lavoro «sessione d'ascolto» la finestra di 6 s diventa una sessione di 60 s che riparte con le frasi per Claudio o con il suo nome. La chiudono «ok, grazie», «abbiamo finito», «fermati», «spegniti» o il silenzio; «stop» e «basta» interrompono la risposta e, detti quando è zitto, chiudono. Lo spento è leggero: Whisper esce dalla GPU e torna dal disco in 2,15 s (accettati il 22/12, sopra i 2 s fissati prima).

## Regole per i costi

- Prima il router locale (gratis), poi Sonnet; Haiku solo per le letture brevi a basso costo.
- Prompt caching su definizioni dei tool, system prompt (con CLAUDIO.md) e blocco della memoria.
- Cronologia breve e senza riassunti: le ultime domande e risposte (`history_turns`), azzerata dopo un silenzio (`history_reset_s`) e al riavvio; `max_tokens` sempre limitato.
- Screenshot solo se leggere la finestra non basta o se chiedo qualcosa di visivo, a bassa risoluzione. La regola sta solo nel prompt (prompt di sistema e descrizione di `look_at_screen`): il codice non la impone.
- Contatore di spesa per ogni richiesta, salvato su SQLite, con budget giornaliero configurabile, avviso vocale all'80% e blocco al 100%.
- Voce online (ElevenLabs): il costo di ogni richiesta (intestazione `character-cost`) va su SQLite (tabella `voice` di `data/spend.db`); uso e limite del mese si leggono dall'API all'avvio. Avviso vocale una volta al mese all'80%; al 100%, o quando l'API risponde 402 (crediti finiti), parla Qwen3-TTS in locale fino al reset e lo dice (dal lavoro «voce e arresto», con «solo online»: frase registrata e risposta scritta). Il tetto proprio della chiave non si legge dall'API.
- Modelli in `config/claudio.toml`, prezzi in `config/pricing.toml`, mai scritti nel codice. I default di `ClaudeSettings` in `config.py` sono quelli del toml (Sonnet 5.6, thinking adattivo, effort basso), e un test li tiene uguali.

## Sicurezza

- Livello 1, senza conferma: aprire app, cartelle e file, cercare, leggere.
- Livello 2, conferma vocale: digitare testo, chiudere app, spostare file.
- Livello 3, conferma esplicita più riepilogo: cancellare, comandi da terminale, installazioni, azioni di rete.
- Chiavi API (Anthropic, ElevenLabs) solo in `.env`, mai nel codice né su Git.
- Log di tutte le azioni eseguite.

## Lavori

Ordine e perimetro: `piani/roadmap.md`, «Lavori, in ordine»; dove un piano dice un ordine diverso, vale la roadmap. Il piano del lavoro aperto sta in `piani/lavoro/<nome>.md`. **Niente sigle** (19/12/2026): lavori, decisioni e prove si chiamano con nomi che dicono cosa sono, in chat, nei piani, nel codice e nei test; le sigle vecchie restano solo nella storia dei piani.

## Metodo di lavoro

- Al massimo due lavori insieme, uno per binario (ascolto e PC, vedi la roadmap), ognuno nella sua cartella con `git worktree`; uno solo dei due tocca `app.py` (21/12/2026). Eccezione, solo il 23 e il 24/12/2026: un organizzatore e quattro thread, con le regole di `piani/lavoro/organizzazione-23-24-dicembre.md`. Prima di scrivere codice proponi un piano breve, con tutte le scelte che spettano a me in una tornata sola, e aspetta la mia approvazione.
- Ogni lavoro si chiude con test automatici (pytest), una revisione indipendente dell'intero lavoro (più la verifica di sicurezza se tocca azioni, conferme, ascolto o privacy) e, solo se serve subito, una mia prova a mano di 10 frasi al massimo. A fine sessione di lavoro una prova unica, lunga il necessario. Nessuna frase ripetuta: quello che si può si prova sulle registrazioni delle ultime sessioni (21/12/2026). Un diff che realizza una scelta già presa (un piano approvato, una scelta fatta su card) si committa in locale senza chiedere, dopo test e revisione, e si mostra dopo. Le card servono solo per le scelte che contano e spettano all'utente: comportamento di Claudio, sicurezza, costi, alternative valide, azioni distruttive o irreversibili (20/11/2026). Il push sul ramo si chiede sempre. Al rilascio: controlli di rilascio, PR verso `main` con CI verde, poi il tag di versione (il prossimo è v0.5.0, dopo la sessione d'ascolto).
- **L'uso reale è la prova** (23/12/2026): i comportamenti semplici, veloci e comuni si provano usando Claudio, non con prove guidate. Quello che va storto si legge dai log (`scripts/usage_report.py` lo elenca per giorno), si mostra all'utente e si corregge subito, con un test che lo riproduce. Una prova guidata resta solo per quello che nell'uso non capita da solo o che, sbagliato, fa danni: conferme e azioni, privacy, microfono e audio.
- Dopo ogni lavoro fermati: riassumi cosa è stato fatto, i costi stimati, la latenza misurata e i rischi, poi aspetta la mia revisione.
- Mantieni aggiornati README.md e CHANGELOG.md.
- Un agente in esecuzione da oltre 30 minuti va controllato a 30 minuti e poi ogni 10: processi attivi (anche shell, non solo Python), file cambiati, report. Un messaggio che dice «sta aspettando» non è una prova.
- Le prove a mano dell'utente ancora aperte stanno tutte in `piani/prove-a-mano.md`, passo passo con comandi ed esito atteso. A prova fatta l'esito va in poche righe in «Esiti delle prove» di `piani/roadmap.md` e la guida esce da `prove-a-mano.md`.
- Se una scelta tecnica ha alternative valide, presentale con pro, contro e costi prima di decidere.
- I piani (`piani/`) non stanno in questo repository: hanno un repository Git loro, privato, dentro `piani/` (scelta dell'utente, 19/11/2026). Le modifiche ai piani si committano lì (`git -C piani ...`), con la stessa regola del codice: senza card se riportano o realizzano scelte già prese, e il diff si mostra dopo. Il file `.ignore` li tiene visibili alla ricerca. Sono la roadmap, le prove a mano e la pagina «Claudio spiegato», più `piani/lavoro/`, che tiene solo il piano del lavoro aperto e si svuota alla sua chiusura. I piani fino al 19/12/2026 stanno nel tag `prima-del-revamp`.
- Misura sempre la latenza (fine del parlato → primo campione udibile, per percorso: locale, conferma, Claude; `m1_ms` e `m2_ms` restano per continuità) e il costo per richiesta.

## Ambiente

- Windows, Python da 3.11 a 3.13 (`requires-python`), ambiente virtuale gestito con uv, VS Code con Claude Code.
- Dipendenze in `pyproject.toml`, versioni fissate in `uv.lock`; `requirements.txt` si genera con `uv export`.
- Codice con type hints, ruff per lo stile, struttura modulare in `src/claudio/`.
- Hook `pre-push`: `git config core.hooksPath .githooks` lo attiva; prima cerca le parole private (`data/private_words.txt` della cartella principale) in tutto ciò che il push manda, e blocca anche se il file manca o un contenuto non si legge come testo UTF-8; poi lancia ruff, mypy e banco di prova (bloccanti) e le vulnerabilità (solo avviso); la suite intera gira solo in CI.

## Uso dei token

- Non leggere file grossi (`models/`, `uv.lock`, log interi): usa `grep`/`tail` o le righe precise.
- Un thread per lavoro di `piani/roadmap.md`; il contesto passa tramite i piani e la memoria.
- Non proporre un thread nuovo prima di 500k token di contesto: si continua nello stesso.
  Avvisa l'utente a 500k e di nuovo a 700k. Il conteggio si misura dal file della sessione
  (`usage` dell'ultima risposta: input + cache letta + cache scritta), non si stima.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- When graphify-out/graph.json exists, run `graphify query "<question>"` before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. Read raw files only for lines the graph or an earlier read already located. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.
