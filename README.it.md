# CLAUDIO

[English](README.md) | **Italiano**

Assistente vocale per Windows: wake word, trascrizione e comandi girano **sul PC**, gratis; la voce
è online (ElevenLabs), con quelle locali di riserva.
A quello che nessun comando locale capisce risponde Claude (API Anthropic: Sonnet 5.6 come modello
principale; Haiku 5.5 per indovinare i comandi capiti male), con un budget giornaliero.
Capisce e parla italiano.

```
Microfono ─► openWakeWord ("Hey Claudio", "Claudio") ─► bip
         └─► Silero VAD (fine frase) ─► faster-whisper (GPU) ─► router locale o Claude ─► voce (ElevenLabs; se non va, sul PC Qwen3-TTS e poi Kokoro)
```

Stato: **v0.5.0** (24/12/2026). Di nuovo rispetto alla v0.4.1 (vedi il
[changelog](CHANGELOG.md), in inglese): il suono del PC tolto dal microfono, una sessione d'ascolto di 60 secondi,
il nome capito in qualsiasi punto della frase, cervello e barra sullo schermo. Mancano ancora il
ricordo delle conversazioni recenti e gli aggiornamenti automatici. Le wake word sono le
nostre, addestrate sulla voce del proprietario (vedi
[scripts/wakeword/README.md](scripts/wakeword/README.md), in inglese; i file dei modelli non sono su
Git): "Hey Claudio" e "Claudio" da solo, più debole, quindi Whisper conferma ogni sua rilevazione.
Specifica completa: [CLAUDE.md](CLAUDE.md).

## Requisiti

- Windows 10/11, Python 3.12 (3.11-3.13 vanno bene), [uv](https://docs.astral.sh/uv/)
- Per la GPU (consigliata): driver NVIDIA recente (serie 570 o successiva per la RTX 50xx).
  Le librerie CUDA 12.8+ e cuDNN 9 si installano con pip, non serve il CUDA Toolkit.
- ~3 GB di disco per i modelli.

## Installazione

```powershell
# una volta sola: installa uv
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

git clone https://github.com/JENJ0/Claudio-AI-desktop-assistant.git
cd Claudio-AI-desktop-assistant
uv sync                                   # senza GPU: uv sync --no-group gpu
uv run python scripts/download_models.py  # Silero, openWakeWord, Kokoro, Piper, Whisper large-v3 + small (~3 GB)
uv run claudio --check                    # tutte le righe devono essere OK (anche il modello Whisper che userà)
uv run python scripts/check_gpu.py        # verifica che Whisper giri davvero sulla RTX
```

Se PowerShell dice che `uv` non è riconosciuto, chiudi e riapri il terminale (il PATH si
aggiorna solo nelle finestre nuove). Se non basta, aggiungi la cartella di uv al PATH una volta:

```powershell
$p=[Environment]::GetEnvironmentVariable('Path','User'); if ($p -notlike "*\.local\bin*") { [Environment]::SetEnvironmentVariable('Path', "$p;$env:USERPROFILE\.local\bin", 'User') }
```

Chi preferisce pip: `python -m venv .venv`, attivalo, poi `pip install -r requirements.txt`
e `pip install -e . --no-deps`.

## Uso

```powershell
uv run claudio                         # assistente completo (Ctrl+C per uscire)
uv run claudio --text "che ore sono"   # prova router + voce senza microfono
uv run python scripts/list_audio_devices.py
```

Di' la wake word, aspetta il bip, poi il comando. Se non parli entro 4 s senti un bip basso e
Claudio torna in attesa. Puoi anche dire tutto d'un fiato ("hey claudio che ore sono"): le parole
dette prima del bip vengono recuperate. Se il modello manca di poco, Whisper ha una seconda
possibilità di sentire il nome (vedi `wakeword.second_chance`).

Il nome vale anche in mezzo o in fondo ("che ore sono, Claudio?", "domani piove. Claudio, alza il
volume"): a riposo Whisper scrive ogni frase detta vicino al microfono, solo con la scheda video, e la
parola esatta "claudio" ne fa una richiesta. In quel caso non c'è bip: arriva subito la risposta. Delle
frasi senza il nome resta solo il testo in `logs/a-riposo.jsonl` per 7 giorni (`[logging] rest_days`):
niente audio (solo "segna errore" tiene quello dell'ultima), niente a Claude; un mancato risveglio e
un falso risveglio lasciano di più (vedi più sotto, `logs/audio/rejected/`). Da spento non si sente e non
si scrive niente, tranne quello che elenca la riga "spegniti" qui sotto. `[wakeword] name_anywhere = false` lo toglie.

| Comando (esempi) | Cosa fa |
|---|---|
| "apri Chrome", "apri il browser" | avvia Chrome |
| "apri la cartella Download" | Esplora file su Download |
| "apri Documenti" | Esplora file su Documenti |
| "apri Esplora file" | Esplora file |
| "apri il Blocco note" | Blocco note |
| "apri la calcolatrice" | Calcolatrice |
| "alza il volume" / "alza il volume di 10" | volume su (5 scatti, o quelli detti) |
| "abbassa il volume" | volume giù |
| "muto", "togli l'audio" | muto / riattiva |
| "che ore sono", "che giorno è oggi" | risponde a voce |
| "spegniti" | spento: niente beep né risposte, niente Claude; ascolta solo la wake word, più severa (`[wakeword] off_threshold`), per "Claudio, accenditi"; dopo 30 s Whisper lascia la scheda video (circa 4 GB liberi). Di quello che dici da spento resta su disco solo la riaccensione e l'audio, senza le parole, di una frase con il nome che non ha acceso niente (`logs/audio/rejected/`, `off_name`); tutte e due le registrazioni possono cominciare fino a 2,5 s prima della chiamata. Limite noto: così fino a circa 2,5 s di quello che è stato detto prima del nome, da chiunque sia vicino al microfono, entrano nel file audio della riaccensione, che resta sul PC; si corregge dopo la v0.5.0 |
| "accenditi" | si riaccende; se Whisper ha lasciato la scheda servono circa 3 s dal nome, e quello che dici intanto viene sentito. «Accendi» dalla tray lo richiama subito |
| "chiuditi" | chiude CLAUDIO |
| "quanto ho speso oggi" | la spesa di oggi per Claude e la quota del budget giornaliero |
| "chiudi la finestra" | chiude la finestra in primo piano, dopo "Confermi?" e un "sì" |
| "metti in pausa la musica", "canzone successiva", "canzone precedente" | tasti media: play/pausa, successivo, precedente (Spotify, YouTube...) |
| "ripeti", "non ho capito" | ripete l'ultima risposta |
| "basta", "stop", "non parlare" | chiude la sessione d'ascolto; detto mentre Claudio parla, lo interrompe soltanto (resta in ascolto); anche in fondo a una frase con il nome ("No, Claudio, non parlare. Claudio, stop."), senza chiamare l'API |
| "segna errore" | copia l'ultima frase (audio, testo, risposta, suggerimento di Whisper) in `samples/errori/`, fuori da Git e mai cancellata, per riguardare uno sbaglio; anche quella detta dopo, a riposo e senza il nome, dalla memoria |
| "ok, grazie", "va bene, grazie", "abbiamo finito", "ho finito", "fermati" | chiude la sessione d'ascolto, anche mentre Claudio parla ("grazie" o "ok" da soli no); "grazie" da solo sopra una risposta la ferma, e Claudio resta in ascolto |

Le frasi stanno in [config/commands.toml](config/commands.toml): aggiungerne non richiede codice.
Tutte le altre richieste vanno a Claude; con `[claude] enabled = false` ricevono "Questo non lo so
ancora fare".

Ogni azione ha un livello di sicurezza (`level` in `commands.toml`). Il livello 1 parte subito.
Il livello 2 chiede "Confermi?" e Claudio ascolta subito la risposta, senza wake word: "sì",
"ok", "va bene" la eseguono, tutto il resto (un "no", il silenzio, una parola che non
capisce) la annulla. Il livello 3 legge un riepilogo di cosa succederà e solo "confermo" la
esegue. Ogni domanda e risposta finisce nel log.
Una sola domanda per azione: "ho detto X", entro 60 secondi da una domanda su X, vale come sì, anche
se il "sì" si era perso (stesso comando, numero e finestra; per una richiesta a Claude, le stesse
parole). Mai dopo un "no", un'altra richiesta o "basta", mai al livello 3, e dopo un silenzio solo con
il nome. Se Claude deve rifare X, quel sì copre quello che scrive, non una finestra chiusa, un file
spostato o un tasto premuto; e non in un terminale, né dopo che ha letto una finestra, lo schermo o
un file. Scrivere e inviare hanno una domanda sola, che legge tutto il testo: "Scrivo "ciao" in
WhatsApp, poi do l'invio. Confermi?". Oltre i 300 caratteri l'invio si chiede a parte, quando il testo è
sullo schermo; se la lettura della finestra mostra che il testo (da 12 caratteri in su) non c'è, non
parte niente. Un testo
con un a capo si incolla soltanto, non diventa mai un Invio e non va mai in un terminale, dove
partirebbe come comando (nemmeno uno con una tabulazione). Lì Invio, o un incolla, è di livello 3. Limite noto: un terminale dentro un
altro programma (VS Code) conta come quel programma.
Limite noto del sì a voce al livello 2 (digitare, chiudere una finestra, spostare un file): sulle
145 registrazioni della prova di sicurezza, 11 delle 93 risposte che non sono un sì eseguono lo
stesso l'azione (l'obiettivo è 1 al massimo), e dei 38 sì in italiano ne vengono capiti 26. La
v0.5.0 esce con questo limite, e il lavoro per toglierlo è aperto. Il livello 3 vuole sempre
"confermo".

Dopo una risposta Claudio resta in ascolto per 60 secondi senza wake word (lo dice la barra
sullo schermo; il bip c'è solo dopo "Confermi?", per la risposta): un altro comando non richiede
"Hey Claudio", e ognuno fa ripartire i 60 secondi, come anche il nome da solo. Quello che non è una richiesta (la TV, qualcun altro che parla, un rumore) non ha risposta né
suono, e non chiude né allunga la sessione. Una frase che sembra una richiesta ma forse è per un'altra
persona nella stanza va a Claude (il suo testo arriva all'API) con una nota: se era chiaramente per
altri Claude tace, nel dubbio risponde. Dalla prima frase per altri, e fino alla fine della sessione,
Claudio sente solo il nome o un comando che conosce: con un video acceso a Claude non arriva altro, e
la barra dice "Di' «Claudio»". La sessione si chiude con il silenzio, con "ok, grazie", "va bene,
grazie", "abbiamo finito", "ho finito", "fermati" o "spegniti", con un bip basso. Le altre parole
di arresto ("basta", "stop", "zitto", "silenzio"...) la chiudono solo se Claudio è zitto: dette
sopra una risposta la fermano e i 60 secondi ripartono, e così "grazie" da solo, se è tutta la
frase, più forte dell'eco e senza un'azione in attesa. A "Confermi?" un "ok, grazie" non è un sì:
la domanda viene ripetuta una volta. Dopo "Confermi?" anche il silenzio o un rumore danno quel bip,
ma la sessione continua. Il rumore annulla l'azione; dopo il silenzio l'azione aspetta fino a 60
secondi dalla domanda, e la esegue solo una risposta con il nome ("Claudio, confermo"): un sì senza
il nome non fa niente. Mentre parla, Claudio continua ad ascoltare. Una voce vicina al microfono
(`barge_in_min_dbfs`, misurata prima del guadagno del microfono, almeno un quarto di secondo) abbassa subito la
risposta; quando Whisper sente parole la risposta si ferma e quello che hai detto diventa la
richiesta successiva se comincia con il nome ("Claudio, che ore sono") o è un comando ("basta" /
"stop" ferma soltanto, vedi sopra; `barge_in_needs_name = false` accetta ogni frase); dopo
averle risposto riprende la risposta interrotta ("Dicevo: ...", `resume_s`) se era lunga (una
storia, `resume_min_chars`), non una domanda né la risposta a una frase capita male. Se era rumore
il volume torna normale. La sua voce che rientra dalle casse viene riconosciuta e ignorata, ma con
le cuffie va meglio. Tutto sta in `[conversation]` (`window_s = 0` spegne la finestra, `barge_in =
false` l'ascolto mentre parla, `barge_in_mode` come reagisce).

## Claude (domande)

1. Crea una chiave API su <https://console.anthropic.com> e aggiungi un po' di credito
   prepagato (l'abbonamento Claude Pro non include l'API).
2. Copia `.env.example` in `.env` nella cartella del progetto (accanto a `pyproject.toml`) e
   scrivi la chiave dopo `ANTHROPIC_API_KEY=`. `.env` è in `.gitignore`: non arriva mai su GitHub.
3. Provalo senza microfono: `uv run claudio --text "chi era Leonardo da Vinci"`.

I comandi locali vengono sempre prima e non costano nulla; Claude risponde al resto in
streaming (Qwen3-TTS lo dice a gruppi di frasi). Ogni chiamata è registrata con token (cache inclusa) e costo in `data/spend.db`;
`[cost] daily_budget` (2,58 USD) avvisa all'80 % e blocca Claude al 100 %. Nella sessione
d'ascolto (senza wake word) una frase forse detta ad altri va a Claude con una nota, fino alla prima
su cui tace (vedi "Uso"); `[conversation] only_addressed = true` gli manda solo le domande,
"dimmi...", "spiegami..." o il nome. "basta" ferma la risposta e chiude
lo stream; "ripeti" la ripete. Impostazioni: `[claude]` in `config/claudio.toml`
(`enabled = false` per solo comandi locali).

Il modello principale è **Sonnet 5.6** (thinking adattivo, effort basso): ha preso il posto di
Sonnet 5.5 il 21/12/2026, agli stessi prezzi; Haiku 5.5 indovina solo i comandi capiti male
(`[guess]`). Sonnet 5.6 ragiona sempre: `thinking = false` vale solo per i modelli in
`thinking_off`. A cache fredda una risposta di Sonnet 5.5 è costata 0,017 USD nell'unica chiamata
misurata finora, quasi tutta per scrivere in cache il prompt di circa 6.500 token (2,50 USD per
milione di token). Entro 5 minuti dalla chiamata precedente il prompt si legge invece dalla cache,
a 0,10 USD per milione (il 5 % del prezzo d'ingresso): circa 0,002 USD a risposta, da calcolo.
"pensaci bene" non richiede un secondo modello: Sonnet lo legge come parte della richiesta.

**Comandi capiti male.** Una frase breve che nessun comando capisce (fino a 6 parole, anche una
domanda: "Scaniti.", "Chi ce l'ha fatta?" detto per "chiudi la chat") riceve prima la seconda
opinione di Whisper, in locale e gratis: Whisper la riascolta con i comandi come prompt e il
comando che propone viene giudicato solo sul suono. Molto più probabile della prima lettura: lo
esegue; circa uguale: "Hai detto: ...?" (si risponde qui, niente API); altrimenti la frase va
avanti come prima (circa +0,2 s, solo su quelle frasi; `[recovery]`, ogni tentativo in
`logs/metrics.jsonl`). Poi una frase che Claudio stava per ignorare (wake word non confermata,
frase nella finestra di conversazione che non sembrava rivolta a lui, rumore) ma che somiglia a
un comando ("Spenditi.", "Audio Bust.") va a Haiku, che dice quale comando hai chiesto più
probabilmente e quanto ne è sicuro: dall'80 % Claudio lo esegue, dal 50 % chiede prima "Hai
detto: ...?" ("sì" lo esegue, "no" lascia stare, "no, alza il volume" fa quello), sotto ignora
la frase come prima. "spegniti" e "chiuditi" vengono sempre chiesti, "basta" mai (si
ferma subito). Costa una chiamata (circa 0,0001 USD) solo una frase vicina a un comando;
impostazioni in `[guess]`. Claude può anche eseguire i
comandi di Claudio (volume, tasti multimediali, chat, spesa, "spegniti") quando una
richiesta gli arriva storpiata ("Claudio, ok, la chata"). `uv run python scripts/replay_guess.py
--dry` mostra quanto erano vicine a un comando le frasi scartate in `logs/metrics.jsonl`; senza
`--dry` chiede anche a Haiku.

## Personalità (CLAUDIO.md)

Il carattere di Claudio sta in `data/CLAUDIO.md`, creato al primo avvio da `config/CLAUDIO.md`
(cordiale e diretto: scrivici sopra il tuo). Modificalo a mano e riavvia; gli
aggiornamenti non lo toccano e i `<!-- commenti -->` non vengono inviati. Viene letto una volta
e va dopo il prompt di sistema, quindi in cache: tienilo corto (`personality_max_chars = 3000`).
Claudio risponde solo in italiano.

## Memoria

Claudio ricorda quello che gli dici da una sessione all'altra, in `data/memory.db` (SQLite, sul
PC). Queste frasi le capisce in locale, gratis, anche senza internet o a budget finito:

| Dici | Claudio |
|---|---|
| "Claudio, ricordati che mia sorella si chiama Anna" | salva il fatto e te lo ripete |
| "Da ora in poi chiamami capo" (o "ricordati sempre di...") | salva una regola fissa |
| "Cosa ricordi di mia sorella?" | legge quello che corrisponde (se niente, risponde Claude) |
| "Cosa ricordi?" | quanti ricordi ha e gli ultimi tre |
| "Dimentica che mia sorella abita a Torino" | lo dimentica se tutte le parole corrispondono; altrimenti chiede ("Dimentico questo: ...?", "Quale dimentico?") |
| "Dimenticalo" | dimentica il ricordo di cui avete appena parlato (entro un minuto) |
| "Dimentica tutto" | chiede "confermo", poi dimentica tutto |

Claude vede tutte le regole e i fatti più recenti dopo il prompt di sistema (in cache: circa
0,0002 $ a richiesta su Sonnet); i fatti che non stanno in `[memory] block_chars` vanno con una richiesta
solo se ne condividono le parole. Claude può anche salvare ("segnatelo", un "ricordati" capito
male) e dimenticare con i suoi strumenti: una regola o una cancellazione proposta da lui vuole il
tuo sì. Salva anche da solo una preferenza duratura che gli dici, e lo dice ("Me lo segno"):
`[memory] learn = false` lo spegne. Password, PIN, carte e IBAN non vengono mai salvati. "Ricordami di... alle 5" è un
promemoria, non un ricordo: non c'è ancora.

## Azioni sul PC

Con Claude acceso, Claudio agisce anche su Windows (`[pc]` in `config/claudio.toml`): apre app
dal menu Start, file e cartelle, cerca file con l'indice di Windows, elenca e legge le finestre
(UI Automation, solo testo, ~1500 caratteri), porta una finestra davanti, preme tasti, digita
testo, chiude finestre e sposta file. Più azioni in una risposta, fino a 4 giri per richiesta.

Dalla v0.3.2: nel Blocco note scrive senza chiedere (`free_typing`), il testo lungo viene
incollato (Ctrl+V, gli appunti tornano come prima), una cartella detta per nome viene cercata in
Scrivania, Documenti e Download, e prima di un'azione lenta dice "Ci guardo". Se una finestra
non si legge come testo, Claude guarda uno screenshot piccolo (1024 px, ~0,002 USD su Sonnet con
uno schermo 16:9, mai salvato). Comandi PowerShell: sempre livello 3, scopo detto a voce, comando esatto sotto la barra, che si allarga da sola,
eseguito solo dopo "confermo" detto a voce; mai da amministratore, stop dopo 30 s, lista nera
in `src/claudio/pc/terminal.py` (formattare, cancellare dischi o cartelle di sistema, registro
di sistema, Defender e firewall, scaricare ed eseguire). La stessa lista vale per una riga scritta in una finestra di terminale o
in Esegui, e lì l'Invio è rifiutato se altri tasti hanno cambiato la riga dopo che è stata scritta. La lista nera è una rete di
sicurezza, non una gabbia: leggi il comando prima di dire "confermo".

I livelli di sicurezza sono fissi nel codice (`src/claudio/pc/tools.py`), mai scelti da Claude:
aprire, cercare, leggere e i tasti innocui (frecce, Pagina giù, Ctrl+C, Ctrl+T...) partono
subito; digitare, chiudere una finestra, spostare un file e ogni altro tasto fanno chiedere a
Claudio solo "Confermi?" (`confirm_brief = false` gli fa prima dire cosa farà). Solo un sì breve detto a voce lo esegue (mai dalla chat).
Un sì a tasti o testo detto con un'altra finestra davanti riporta davanti quella nominata nella
domanda; se è chiusa, privata o ha cambiato titolo non riceve niente.
File: solo dentro la tua cartella utente (`roots = ["~"]`), mai sovrascritti; programmi e
script non si aprono come file. I gestori di password non vengono mai letti. Ogni azione
finisce nei log (`tools` in `metrics.jsonl`, "Azioni" in `conversazione.md`). Un'azione con un
tool costava circa 0,0003-0,0007 USD con Haiku come modello principale; su Sonnet non è ancora
misurata.

## Finestra con la chat

Con Claudio acceso (`uv run claudio`) di' **"apri la barra"**, "apri la chat" o "fammi scrivere",
clicca la sua icona, oppure premi "+" sulla barra finché è larga: la conversazione si apre subito
lì sotto, e Claudio continua ad ascoltare. La chiudono "chiudi la barra", "chiudi", "−", Esc o un
altro clic sull'icona; subito dopo una domanda di Claude ("La chiudo?") "chiudi" da solo è invece
la risposta. Le frasi sono in `config/commands.toml` (`open_chat`, `expand_bar`, `close_bar`,
`close_chat`, `close_panel`), riconosciute in locale a costo zero.
`uv run claudio --ui` apre la stessa pagina da sola in una finestra con la cornice (solo lettura,
senza voce); lo fa anche "apri la chat" quando la grafica sullo schermo è spenta.

La pagina è una conversazione sola, divisa per giorno: i giorni vecchi si caricano scorrendo in su,
la lente cerca in tutta, il mouse su una risposta mostra modello, costo e tempo. La frase che
Claudio sta dicendo compare mentre la dice. Legge `data/claudio.db`, quindi funziona con Claudio acceso (si aggiorna da sola) o spento. I messaggi più vecchi di
`logging.retention_days` (30) vengono cancellati all'avvio di Claudio, insieme ai log delle
sessioni più vecchi (`logs/sessions/`), alle registrazioni in `logs/audio/` con le loro note (anche le wake word
mancate) e ai vecchi `logs/metrics.jsonl.*`. Le frasi dette a riposo senza il nome
(`logs/a-riposo.jsonl`) spariscono dopo 7 giorni.

## Log delle sessioni

Ogni avvio scrive `logs/sessions/<data>_<ora>/console.log` e `conversazione.md` (richieste,
risposte, latenza, costo): basta mandare quella cartella, o farla leggere a Claude, invece di
copiare la console. Restano le ultime 30 sessioni.

`uv run python scripts/usage_report.py` (`--day 2026-12-23` per un altro giorno) legge i log di un
giorno e scrive cosa è andato storto, con l'ora: comandi scartati, risposte perse, azioni non
riuscite, frasi forse inventate da Whisper, richieste ripetute, avvisi nuovi; poi latenza per
percorso e costo. Legge soltanto, e niente esce dal PC.

## Configurazione

Tutto è in [config/claudio.toml](config/claudio.toml): microfono e uscita, soglie della wake word,
VAD, modello STT, voce. Ogni valore si può sovrascrivere con una variabile d'ambiente o in `.env`,
per esempio `CLAUDIO_STT__DEVICE=cpu`.

Il microfono si sceglie per nome (basta una parte, la vedi con `scripts/list_audio_devices.py`);
a parità di nome Claudio usa WASAPI:

```
CLAUDIO_AUDIO__INPUT_DEVICE=C270
```

Senza `OUTPUT_DEVICE` Claudio parla dall'uscita che Windows sta usando in quel momento: se la cambi
mentre è acceso (cuffie, schermo, casse), la frase dopo esce già lì. Un dispositivo collegato dopo
l'avvio richiede un riavvio di Claudio (lo scrive nel log). Con `CLAUDIO_AUDIO__OUTPUT_DEVICE=...`
resta invece sempre su quello.

Il livello del microfono lo regola Claudio da solo: dopo ogni richiesta guarda quanto forte è
arrivata la voce e corregge il guadagno digitale (sale di 3 dB alla volta, scende di 6 se la voce
satura), puntando a picchi intorno a -20 dBFS. Il valore viene salvato per ogni microfono in
`data/audio_level.json` e riusato all'avvio successivo; `INPUT_GAIN_DB` è solo il punto di
partenza. Il livello del microfono in Windows non viene toccato. Per regolarlo a mano:
`CLAUDIO_AUDIO__AUTO_GAIN=false` e `CLAUDIO_AUDIO__INPUT_GAIN_DB=12`. Le colonne `voce` e `guad`
di `benchmark_latency.py --log` mostrano livello e guadagno di ogni richiesta.

Spesa: `[cost]` imposta il budget giornaliero
(`daily_budget`, in dollari: 2,58 nella configurazione fornita, 1,0 se la riga manca). Ogni chiamata a Claude viene scritta in `data/spend.db`
(SQLite) con modello, token in ingresso e in uscita, scritture e letture della cache
(`cache_creation_input_tokens`, `cache_read_input_tokens`) e TTL, e il costo calcolato da
[config/pricing.toml](config/pricing.toml), dove stanno prezzi e moltiplicatori della cache (mai
nel codice). All'80 % Claudio lo dice una volta al giorno; al 100 % smette di chiamare Claude fino
al giorno dopo, mentre i comandi locali continuano a funzionare.

Se la GPU non è utilizzabile, Claudio passa da solo a Whisper `small` su CPU e lo scrive nel log.

Lingua: Whisper trascrive sempre in italiano: non c'è riconoscimento della lingua né una seconda
trascrizione in un'altra lingua. Il suo prompt, le frasi che legge come le parole dette un attimo
prima, è `[stt] initial_prompt`; mentre una domanda aspetta un sì o un no, `answer_prompt`.

La voce è online, ElevenLabs: in `.env` vanno la chiave (`ELEVENLABS_API_KEY`) e l'ID di una voce tua
(`CLAUDIO_TTS__ELEVEN_VOICE_ID=<ID della voce>`): nella configurazione c'è solo un segnaposto, e
finché non lo sostituisci parla la voce locale.
Quello che Claudio dice va a ElevenLabs. All'80 % dei crediti del mese lo dice una volta; quando
finiscono parla la voce locale fino al rinnovo. Se la rete o la chiave non vanno parla Qwen3-TTS
(in un processo separato sulla GPU, caricato solo allora). Il suo modello addestrato non
è nel repo: se manca parla Nicola (Kokoro, maschile), o Paola (Piper) se Kokoro non si carica. Come
installarlo: README inglese, sezione "The local voice". `CLAUDIO_TTS__ENGINE=kokoro` o `piper` ne fa la voce principale
(`CLAUDIO_TTS__VOICE=it_IT-riccardo-x_low` per Riccardo con Piper, maschile e la più veloce).
La velocità di Kokoro e Piper si regola con `CLAUDIO_TTS__LENGTH_SCALE`
(più basso = più veloce, 0.77 = +30%, il valore di serie); quella di Qwen3-TTS con `jack_speed`.

## Avvio all'accesso

CLAUDIO può partire da solo all'accesso a Windows (Utilità di pianificazione, solo il
tuo utente, senza diritti di amministratore, senza finestra: `pythonw.exe`, log in `logs/`).
Solo `install` lo registra; le altre righe lo controllano o lo annullano. Eseguile dalla
cartella del progetto (`install` e `uninstall` si possono ripetere):

```powershell
uv run python -m claudio.autostart install --dry-run   # solo mostra
uv run python -m claudio.autostart install
uv run python -m claudio.autostart status
uv run python -m claudio.autostart uninstall
```

Parte subito e a priorità normale (quella predefinita dell'Utilità di pianificazione è 7, lavoro in
secondo piano): dall'accesso a "Sono pronto" 64-67 s invece di 88-123 (misurato su tredici accessi,
22/12/2026). Il grosso resta il caricamento, circa 50 s al primo avvio dopo l'accensione contro 3-8
più tardi. Windows Defender esamina ognuno di circa 5.400 file la prima volta che si apre, 3,6 ms
l'uno. Per questo la libreria di Claude, 3.650 file, si importa da un archivio solo, `data/bundle`:
CLAUDIO lo crea da sé in 3 s quando è pronto, e di nuovo quando la libreria cambia. All'accesso
quella parte ora si carica in 9 s invece di 48, ma l'avvio intero non è più corto: tutto si carica
insieme, e Whisper ci mette 38-48 s. Aspetta il disco: il suo modello, 3.250 MB, si legge a 130 MB
al secondo (misurato il 23/12/2026), contro 4,4 s in tutto quando il file è già in memoria. Che cosa
freni la lettura non si sa ancora.
Quello che ancora manca si aspetta mentre il
resto carica: l'uscita audio (circa 20 s al massimo), la rete (10), il microfono (sempre). Se hai
registrato il task prima della v0.5.0, rilancia `install`.

L'icona sul desktop e nel menu Start è un altro comando, con le stesse quattro forme:

```powershell
uv run python -m claudio.shortcuts install
```

Avvia CLAUDIO come fa il task. Cliccata mentre è acceso, lo riaccende se era spento e apre la
conversazione, o la riporta davanti alla finestra che la copre; cliccata di nuovo la chiude. La
apre e la chiude anche l'icona vicino all'orologio; lì, per riaccenderlo c'è il menu. Per la barra delle applicazioni: clic destro su "Claudio" nel menu Start, "Aggiungi
alla barra delle applicazioni" (Windows non lascia che un programma lo faccia di nascosto).

Il task esegue `python -m claudio.supervisor`, che avvia CLAUDIO e lo riavvia dopo un crash:
dopo 5 s, 30 s e 60 s, poi si arrende se CLAUDIO è caduto 4 volte in 10 minuti (il motivo è in
`logs/claudio.log.jsonl`, le righe del supervisore in `logs/supervisor.log.jsonl`). Lo fermano
anche "chiuditi", il menu della system tray e un errore di configurazione. Il "riavvia in caso di
errore" dell'Utilità di pianificazione non basta: riprova solo un programma che non parte, mai
uno che si chiude con un errore (provato sul PC il 30/10/2026).

Gira un solo CLAUDIO alla volta (un mutex di Windows con nome): un secondo `uv run claudio`,
lanciato mentre gira quello partito all'accesso, scrive "CLAUDIO è già acceso" nel log e si chiude
con codice 183 prima di caricare qualsiasi cosa, così due CLAUDIO non si contendono il microfono.

## System tray

Mentre CLAUDIO gira, la sua icona sta vicino all'orologio (`[startup] tray`, attiva di default;
serve `pystray`, installato da `uv sync`). Il colore è lo stato: blu mentre carica i modelli, verde
acceso, grigio spento ("spegniti"), e segue anche i comandi a voce. Il clic sinistro apre la
conversazione; il menu del tasto destro lo spegne o riaccende, apre la chat e chiude CLAUDIO. Senza `pystray` CLAUDIO funziona come prima, con un avviso nel log.

## Sullo schermo

Un cervello dietro le icone del desktop e una barra sottile in alto mostrano cosa sta facendo
CLAUDIO (`[presence]`; `enabled = false` li spegne tutti e due): si avvia, ascolta, pensa, parla
(ogni parola muove il suo punto del cervello), ed è grigio quando CLAUDIO è spento.

- La barra compare quando sente il suo nome; quando ha finito resta piccola, scura e ferma. I clic
  la attraversano, tranne sui due tasti piccoli, "−" e "+": a riposo "+" apre la barra normale, con
  l'ultima frase detta, per un minuto, poi la conversazione; "−" torna indietro, fino a toglierla.
  A riposo è solo uno sguardo: la barra rimpicciolita a voce è di nuovo piccola quando sente il suo
  nome.
  A voce: "barra" (o "mostra la barra"), "togli la barra", "rimpicciolisci la
  barra", "ingrandisci la barra"; anche dal menu dell'icona ("Barra"),
  da cui si richiama quando è nascosta.
- Quello che dici compare appena capito, prima della risposta; una linea sottile sotto la barra si
  accorcia con il tempo in cui ascolta ancora senza il nome.
- Mentre parla, la parola che si sente è accesa e le tre dopo sono più tenui, nella barra e nella
  conversazione. ElevenLabs dice quando pronuncia ogni parola; con le altre voci, e con le risposte
  fisse tenute su disco, gli orari si stimano sulla durata dell'audio.
- La grandezza massima ("apri la barra") contiene la conversazione (vedi "Finestra con la chat"), con
  sette colori, due cervelli, la larghezza (25-55% dello schermo) e l'altezza (si trascina il bordo sotto) da scegliere; la scelta resta in
  `data/presence.json`. Non prende mai la tastiera finché non ci clicchi. È una finestra come le
  altre: quella cliccata per ultima le sta sopra, e lei torna davanti se la clicchi, se la chiedi o
  se CLAUDIO sente il suo nome. Quando è coperta, sopra quella finestra c'è la barra solita, piccola a
  riposo e normale mentre lavora: il suo stato e il tempo che resta si vedono sempre. Resta in vista anche
  la conversazione, finché un comando aspetta "confermo". Si chiude da sola dopo un minuto senza clic, tasti o richieste
  (`panel_idle_s`), mai mentre CLAUDIO parla o aspetta un sì. Quando è aperta, "chiuditi" chiude lei e
  lascia acceso CLAUDIO. Un comando che aspetta "confermo" ("Claudio, confermo" dopo un
  silenzio) si legge lì in ambra, dall'inizio, solo finché quella parola farebbe partire proprio
  quello; se non ci sta tutto lo dice, e uno con caratteri che non si vedono viene rifiutato. "Chiudi"
  allora vale come un no, e manda via tutti e due.
  È un processo in più, tenuto pronto e nascosto finché CLAUDIO è acceso: 140 MB di RAM (324 MB di
  memoria impegnata), misurati il 24/12.
- Davanti a un gioco o a un video a schermo intero la barra non c'è; "barra" la riporta sopra
  quella finestra soltanto. Lì un comando che aspetta "confermo" non parte finché "barra" non lo ha
  mostrato.
- Barra e conversazione escono dalle foto dello schermo che guarda Claude; quella che non lo fa
  entro 0,3 s nella foto è coperta di nero. Il cervello ci resta, e Claude sa che è CLAUDIO.
- È un processo a parte (`python -m claudio.presence`), con priorità sotto il normale: se cade,
  CLAUDIO continua ad ascoltare e lo riavvia, al massimo tre volte in dieci minuti. Disegna 30
  immagini al secondo (`fps_rest`, `fps_active`); con il desktop coperto niente cervello, e la barra
  a riposo quattro volte al secondo. Su uno schermo OLED il cervello non resta mai fermo: anche da
  spento si muove piano.
- Per il cervello servono Windows 11 24H2 o successivo (usa gli strati del suo desktop) e una
  scheda video con OpenGL; senza, resta solo la barra.

## Latenza

Ogni richiesta finisce in `logs/metrics.jsonl` con:

- **M1** = fine del parlato → primo suono della risposta (obiettivo ≤ 1 s);
- **M2** = wake word → primo suono.

Per tarare l'ascolto ogni riga ha anche `input_dbfs` (volume medio del microfono dopo il bip) e
`vad_max` (quanto Silero era sicuro di sentire voce, 0-1). In `logs/audio/` restano gli ultimi
8000 WAV (`[logging] keep_audio`, circa 890 MB) di quello che Claudio ha sentito (1,5 s prima della
wake word, poi tutto il resto), con il nome dell'esito (`ok`, `timeout`, `empty`, `error`,
`interrupted` e altri), e fino a 4000 altri in `logs/audio/rejected/` (`keep_rejected`, circa 310 MB).
Accanto al WAV di ogni richiesta c'è una piccola nota (`.json`) con il prompt dato a Whisper e il
guadagno d'ingresso; quel prompt elenca i nomi delle tue cartelle, dei programmi e delle
finestre aperte. Restano sul PC e non finiscono mai su Git; si spengono con
`[logging] save_audio = false`.

Anche i tentativi in cui la wake word non è scattata finiscono nel log come `near_miss`, con il
punteggio massimo raggiunto: `benchmark_latency.py --log` li elenca per capire quanto abbassare
la soglia.

Un tentativo mancato ha anche una seconda possibilità (`wakeword.second_chance`): Whisper ascolta
gli ultimi 2,5 s, circa 130 ms sulla GPU con turbo (di più con large-v3) e solo in quei
momenti, e se sente il nome CLAUDIO si attiva lo stesso, e la riga dice cosa ha sentito
(`second_chance`). Se non lo sente, il log e la riga tengono il modello, il punteggio e il motivo
(`rejected`), mai le parole: quelle di un mancato risveglio stanno solo in `logs/a-riposo.jsonl`,
per 7 giorni. Il suo audio (2,5 s) resta in `logs/audio/rejected/` quanto gli altri log. Una frase
che ha aperto l'ascolto ed è stata scartata dopo (un falso risveglio) tiene le parole nei log
generali.

```powershell
uv run python scripts/benchmark_latency.py --log                      # dal vivo
uv run python scripts/record_samples.py commands --repeat 2           # registra i comandi
uv run python scripts/benchmark_latency.py --wav-dir samples/commands  # turbo vs small vs base
uv run python scripts/benchmark_tts.py                                 # voci Kokoro e Piper
uv run python scripts/benchmark_latency.py --replay                    # rifà le richieste salvate
```

`--replay` ripassa i WAV di `logs/audio/` nella stessa pipeline dal vivo (senza eseguire azioni)
e mostra per ognuno il testo di allora, quello di adesso e il comando riconosciuto, poi il tempo
mediano di Whisper. Con `--lead-in 0.4` (secondi) o `--lead-in none` cambia quanto audio detto
prima del bip arriva a Whisper (di base tutto, wake word compresa); con `--beam 1` Whisper prova
una sola ipotesi invece di 5, con `--model large-v3-turbo` il modello più veloce che Claudio usava
fino al 29/10 (se manca: `download_models.py --whisper large-v3-turbo`).

`compare_stt.py` confronta i motori di trascrizione sulle stesse richieste salvate e conta quante
ognuno ne trasforma in un comando conosciuto, con tempo mediano e p90:

```powershell
uv run python scripts/compare_stt.py                                   # turbo contro lista chiusa
uv run python scripts/compare_stt.py --engines turbo large-v3 lista parakeet --details
```

`lista` è la lista chiusa che CLAUDIO usa dal vivo (`stt.closed_list`): se nessun comando capisce
la trascrizione migliore, Whisper ne propone 5 e vince il primo comando conosciuto. `parakeet`
richiede `uv pip install onnx-asr` (NVIDIA Parakeet TDT 0.6B v3, scaricato al primo uso).
L'ultima riga dice quante richieste scarterebbe il verificatore della wake word
(`wakeword.verify`): l'attivazione resta solo se Whisper ha sentito il nome all'inizio o la
richiesta è un comando locale, così "Hey, ciao, come stai?" finisce nel silenzio e, da v0.2.0,
non costa mai una chiamata a Claude.

Quando Whisper è insicuro di una richiesta che va a Claude (un segmento con `avg_logprob` sotto
`stt.unsure_logprob`, -0.2), Claude lo sa dall'etichetta della richiesta, con fino a
`stt.alternatives` (2) trascrizioni alternative dall'n-best di Whisper: `[it | unsure: "Apri la
cartella Tesi."] Apri la cartella desi.` Il prompt di sistema chiede a Claude di dedurre cosa è
stato detto più probabilmente. Si riusa l'n-best della lista chiusa; altrimenti parte un'altra
passata di Whisper (~0,2 s), solo su queste richieste. `alternatives = 0` lascia solo la nota.

Per misurare quanto CLAUDIO capisce *te*, registra una volta un set di prova e dagli un voto:
`stt_testset.py` mostra una alla volta le 40 frasi di `scripts/stt_frasi_it.txt` (quello che dici
davvero a Claudio) e registra ognuna da tutti i microfoni insieme, senza guadagno, in
`data/stt_testset/`; `stt_bench.py` dà poi, per ogni microfono, la percentuale di parole sbagliate
(WER), i comandi capiti e il tempo per frase di quello che CLAUDIO fa oggi (`live`: il suo
guadagno, il suo prompt, il taglio di Silero) e delle varianti (`grezzo` senza guadagno,
`frasi`/`vuoto` altri prompt, `beam1`, `large`/`turbo` altri modelli, `novad`, `parakeet`); con
`--details` ogni frase sbagliata e, per una vuota, il perché (Silero non ha sentito voce, Whisper
l'ha presa per silenzio o per un'allucinazione nota). Chiudi prima CLAUDIO.

```powershell
uv run python scripts/stt_testset.py          # Invio, leggi la frase, Invio (r = di nuovo, q = basta)
uv run python scripts/stt_testset.py --controlla    # registrazioni mute o tagliate alla fine
uv run python scripts/stt_testset.py --rifai 10 25  # registra di nuovo quelle frasi
uv run python scripts/stt_bench.py --details
uv run python scripts/stt_bench.py --variants live live+beam1 parakeet
uv run python scripts/stt_bench.py --set data/stt_testset_2   # un altro set
```

## Sviluppo

```powershell
uv run pytest                 # test veloci (senza microfono né modelli)
uv run pytest -m slow -s      # test sui modelli reali (dopo download_models.py)
uv run ruff check . ; uv run ruff format . ; uv run mypy src
```

La CI (GitHub Actions, Windows) esegue lint, tipi, test veloci e un giro completo
Kokoro e Piper → Silero → Whisper `small` (il ripiego su CPU) → router sui modelli veri.

Struttura: `src/claudio/` (audio, wakeword, stt, tts, router, `app.py` con la macchina a stati),
`config/`, `scripts/`, `tests/`. Modelli in `models/` e log in `logs/`, entrambi fuori da Git.
