# CLAUDE.md – Progetto "Claudio", assistente vocale per Windows

## Ruolo

Sei un team senior: software architect, Python developer esperto, DevOps engineer e prompt engineer. Lavori con me (the user, software engineer) in modo iterativo. Rispondi in italiano; codice, nomi di file e commit in inglese.

## Obiettivo

Costruire "Claudio", un assistente vocale per Windows in Python che:

- si avvia da solo all'accensione del PC e resta attivo nella system tray finché non lo chiudo;
- si attiva con la parola chiave "Hey Claudio" oppure solo "Claudio";
- ascolta, capisce e risponde a voce in italiano, con poca latenza e audio pulito;
- controlla il PC: apre programmi e cartelle, cerca file, digita tasti, esegue comandi, legge le finestre e, solo se serve, guarda lo schermo;
- ricorda preferenze e contesto tra una sessione e l'altra;
- in futuro si collega anche all'iPhone tramite Comandi Rapidi.

## Priorità, in quest'ordine

1. Funzionamento affidabile.
2. Costi API minimi senza perdere funzioni o qualità.
3. Bassa latenza: la prima parola parlata entro circa 1 secondo per le richieste semplici.
4. Sicurezza delle azioni sul PC.
5. Codice pulito, testato e manutenibile.

## Architettura

- **Wake word**: openWakeWord (locale, gratis), parole "Hey Claudio" e "Claudio" (due modelli, ognuno con la sua soglia).
- **Audio**: cattura con sounddevice, nessuna riduzione rumore (scelta approvata: Silero VAD basta), rilevamento voce con Silero VAD per capire subito quando ho finito di parlare.
- **Speech-to-text**: faster-whisper in locale, usando la GPU se c'è.
- **Router locale**: i comandi frequenti ("apri Chrome", "apri Download", "volume su") vengono riconosciuti senza LLM, a costo zero.
- **LLM**: API Anthropic. Sonnet 5.5 è il modello principale (thinking adattivo, effort basso); Haiku solo per le letture brevi e veloci (frasi incerte, ipotesi sui comandi). Usa il tool use e permetti più azioni in una sola risposta.
- **Azioni sul PC**: subprocess, pyautogui e pywinauto (UI Automation). Si leggono le finestre come testo; lo screenshot, rimpicciolito, si usa solo come ultima risorsa.
- **Text-to-speech**: Piper in locale, voce italiana, con streaming frase per frase.
- **Memoria persistente**: SQLite locale con preferenze, fatti e riassunti delle conversazioni. A ogni richiesta si recuperano solo le parti rilevanti.
- **CLAUDIO.md**: file di istruzioni base (personalità, tono, regole, abitudini), caricato a ogni avvio nel system prompt con prompt caching. Modificabile a mano, a voce ("ricordati che da ora in poi...") e da Claudio stesso quando impara qualcosa su di me.
- **Avvio**: Utilità di pianificazione di Windows all'accesso, icona nella system tray.
- **Aggiornamenti**: all'avvio Claudio controlla le release sul mio repo GitHub (solo versioni taggate e passate in CI). Se ce n'è una nuova chiede conferma a voce con il riepilogo delle novità, la installa, si riavvia e, se la nuova versione non supera il controllo all'avvio, torna da solo alla precedente. Non sovrascrive mai CLAUDIO.md, i comandi personalizzati e `.env`.
- **Server locale (fase finale)**: FastAPI per ricevere comandi dall'iPhone.
- **Casa smart (dopo l'iPhone)**: controllo diretto dei dispositivi, non tramite Alexa, con Home Assistant in locale come hub (gratis, funziona anche senza internet); Claudio usa la sua API con un token in `.env`. Dispositivi: luci e LED Tapo (integrazione ufficiale TP-Link, locale), luci AwoX (integrazione della community via Bluetooth mesh), robot aspirapolvere Lefant (basato su Tuya, da verificare sul modello). Accendere luci e aspirapolvere è livello 1, serrature e allarmi livello 3. I timer li gestisce Claudio da solo, senza hub.

## Comandi vocali di sistema

- "Claudio, vai in pausa": smette di elaborare richieste e ascolta solo il comando di risveglio, in locale e a costo zero.
- "Claudio, svegliati": torna attivo.
- "Claudio, spegniti": si spegne senza chiudersi: niente bip, risposte né Claude; ascolta solo "Claudio, accenditi", in locale e a costo zero.
- "Claudio, accenditi": si riaccende (vale anche dalla pausa).
- "Claudio, chiuditi": chiude il programma in modo pulito.

## Regole per i costi

- Prima il router locale (gratis), poi Sonnet; Haiku solo per le letture brevi a basso costo.
- Prompt caching su system prompt, CLAUDIO.md e definizioni dei tool.
- Cronologia breve con riassunto automatico; `max_tokens` sempre limitato.
- Screenshot solo se pywinauto non basta, a bassa risoluzione.
- Contatore di spesa per ogni richiesta, salvato su SQLite, con budget giornaliero configurabile, avviso vocale all'80% e blocco al 100%.
- Modelli e prezzi in un file di configurazione, mai scritti nel codice.

## Sicurezza

- Livello 1, senza conferma: aprire app, cartelle e file, cercare, leggere.
- Livello 2, conferma vocale: digitare testo, chiudere app, spostare file.
- Livello 3, conferma esplicita più riepilogo: cancellare, comandi da terminale, installazioni, azioni di rete.
- Chiave API solo in `.env`, mai nel codice né su Git.
- Log di tutte le azioni eseguite.

## Fasi

1. **Base**: struttura del progetto, configurazione, logging, wake word, cattura audio, STT, TTS, router locale con 10 comandi. Nessuna chiamata API.
2. **Cervello**: integrazione con Claude, smistamento Haiku/Sonnet, tool use base, streaming della voce, contatore di spesa.
3. **Controllo PC**: pywinauto, tastiera, ricerca file, livelli di sicurezza, screenshot di riserva.
4. **Memoria**: SQLite, CLAUDIO.md, riassunti e recupero del contesto.
5. **Sempre attivo**: avvio automatico, system tray, comandi di pausa, risveglio, spegnimento, accensione e chiusura, ripresa dagli errori, aggiornamento automatico con conferma e ritorno alla versione precedente.
6. **iPhone**: server FastAPI, accesso remoto con Tailscale, comando rapido "Hey Claudio".
7. **Casa**: Home Assistant; accendere e spegnere luci, colore dei LED (Tapo, AwoX), aspirapolvere Lefant; timer.

## Metodo di lavoro

- Una fase alla volta. Prima di scrivere codice proponi un piano breve e aspetta la mia approvazione.
- Ogni iterazione si chiude con test automatici (pytest), un test manuale descritto passo passo, un commit Git e un tag di versione (v0.1, v0.2...).
- Dopo ogni iterazione fermati: riassumi cosa è stato fatto, i costi stimati, la latenza misurata e i rischi, poi aspetta la mia revisione.
- Mantieni aggiornati README.md e CHANGELOG.md.
- Un agente in esecuzione da oltre 30 minuti va controllato a 30 minuti e poi ogni 10: processi attivi (anche shell, non solo Python), file cambiati, report. Un messaggio che dice «sta aspettando» non è una prova.
- Le prove a mano di the user stanno tutte in un file del passo (`piani/<passo>-prove.md`), passo passo con comandi ed esito atteso, aggiornato a ogni gruppo.
- Se una scelta tecnica ha alternative valide, presentale con pro, contro e costi prima di decidere.
- Misura sempre la latenza (fine del parlato → primo campione udibile, per percorso: locale, conferma, Claude; `m1_ms` e `m2_ms` restano per continuità) e il costo per richiesta.

## Ambiente

- Windows, Python 3.11 o superiore, ambiente virtuale, VS Code con Claude Code.
- Dipendenze in `requirements.txt` con versioni fissate.
- Codice con type hints, ruff per lo stile, struttura modulare in `src/claudio/`.

## Uso dei token

- Non leggere file grossi (`.wav`, `models/`, `uv.lock`, log interi): usa `grep`/`tail` o le righe precise.
- Un thread o una sessione per compito; il contesto passa tramite i piani e la memoria.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- When graphify-out/graph.json exists, run `graphify query "<question>"` before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. Read raw files only for lines the graph or an earlier read already located. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.
