"""CLAUDIO's own messages (console, log files, --check) in Italian or English, chosen by the
`language` setting. The code writes them in Italian; EN maps each one, %-placeholders and
{names} included, to its English version. Spoken replies are not here: they follow the
language of the request (config/commands.toml)."""

from __future__ import annotations

import logging
from typing import Any

LANGUAGES = ("it", "en")
_current = "it"

EN: dict[str, str] = {
    # __main__
    "Router: %d comandi locali (%s)": "Router: %d local commands (%s)",
    "TTS: %s (%d Hz)%s%s": "TTS: %s (%d Hz)%s%s",
    ", effetto {effect}": ", effect {effect}",
    "STT: %s su %s, lingue %s": "STT: %s on %s, languages %s",
    'Modelli caricati in %.1f s. Di\' "%s" per iniziare (Ctrl+C per uscire).': (
        'Models loaded in %.1f s. Say "%s" to start (Ctrl+C to quit).'
    ),
    '" o "': '" or "',
    "Prima parola dopo %.0f ms (router + TTS)": "First word after %.0f ms (router + TTS)",
    "Errore di configurazione: {error}": "Configuration error: {error}",
    "Chiusura richiesta: arrivederci": "Shutdown requested: goodbye",
    "Kokoro non disponibile (%s): uso Piper %s": "Kokoro not available (%s): using Piper %s",
    "Voce per '%s' non disponibile (%s): uso quella principale": (
        "Voice for '%s' not available (%s): using the main one"
    ),
    "Avvio: %s (in parallelo: %s)": "Startup: %s (in parallel: %s)",
    "Sono pronto.": "I'm ready.",
    "Avvio completo in %.1f s": "Fully started in %.1f s",
    # app
    "Avviso a voce non riuscito": "Spoken notice failed",
    "Pronto: in ascolto della wake word": "Ready: listening for the wake word",
    "Wake word rilevata: %s (%.2f)": "Wake word detected: %s (%.2f)",
    "Solo la wake word: ascolto la richiesta": "Only the wake word: listening for the request",
    "Stato: %s -> %s": "State: %s -> %s",
    "Trascritto (%s): %r": "Transcribed (%s): %r",
    "Wake word non confermata da Whisper, ignoro: %r": (
        "Wake word not confirmed by Whisper, ignoring: %r"
    ),
    "Lista chiusa: %r -> %r": "Closed list: %r -> %r",
    "Whisper insicuro: %r, forse %s": "Whisper unsure: %r, maybe %s",
    "Trascrizioni alternative non riuscite": "Alternative transcriptions failed",
    "Microfono basso: la voce arriva al massimo a %.0f dBFS (meglio tra -20 e -10). Aumenta il "
    "guadagno, per esempio CLAUDIO_AUDIO__INPUT_GAIN_DB=12 in .env": (
        "Microphone too quiet: the voice peaks at %.0f dBFS (best between -20 and -10). Raise "
        "the gain, for example CLAUDIO_AUDIO__INPUT_GAIN_DB=12 in .env"
    ),
    "Nessuna richiesta dopo la wake word: torno in attesa": (
        "No request after the wake word: back to waiting"
    ),
    "Errore durante la richiesta": "Error while handling the request",
    "Seconda possibilità non riuscita": "The second chance failed",
    "Seconda possibilità: Whisper ha sentito %r (punteggio %.2f): attivo": (
        "Second chance: Whisper heard %r (score %.2f): waking up"
    ),
    "Whisper non ha capito %r (punteggio %.2f): ascolto e verifico": (
        "Whisper did not get %r (score %.2f): listening, the request will be verified"
    ),
    "Seconda possibilità: Whisper ha sentito %r: niente da fare": (
        "Second chance: Whisper heard %r: nothing to do"
    ),
    "Seconda possibilità: nessuna voce (%d ms), niente da fare": (
        "Second chance: no voice (%d ms), nothing to do"
    ),
    "Wake word su silenzio (%.2f, %d ms di voce): la ignoro": (
        "Wake word on silence (%.2f, %d ms of voice): ignored"
    ),
    "Da spento, lista chiusa: %r -> %r": "Off, closed list: %r -> %r",
    "Lista chiusa da spento non riuscita": "The closed list while off failed",
    "Lista chiusa non riuscita": "The closed list failed",
    "Ripetizione in %s non riuscita": "The retry in %s failed",
    "Spegnimento richiesto a voce: chiudo": "Shutdown asked by voice: closing",
    "Impossibile salvare l'audio della wake word mancata": (
        "Could not save the audio of the missed wake word"
    ),
    "Impossibile riprodurre il segnale di errore": "Could not play the error sound",
    "Impossibile salvare l'audio della richiesta": "Could not save the audio of the request",
    "Impossibile salvare la nota accanto al WAV %s": "Could not save the note beside the WAV %s",
    # audio
    "Stato audio in ingresso: %s": "Audio input status: %s",
    "Microfono: %s%s": "Microphone: %s%s",
    "Microfono di Windows cambiato: %s": "Windows microphone changed: %s",
    "Microfoni sentiti: %s": "Microphones heard: %s",
    "WARN voce di Voice non installata (%s): parlerà Kokoro": (
        "WARN Voice's voice is not installed (%s): Kokoro will speak"
    ),
    "Un altro microfono sente di più: passo a quello": (
        "Another microphone hears more: switching to it"
    ),
    "Microfono %d non apribile per la prova: %s": (
        "Microphone %d could not be opened for the probe: %s"
    ),
    "Microfono non disponibile (%s): riprovo tra 1 s": (
        "Microphone not available (%s): retrying in 1 s"
    ),
    "Microfono ancora non disponibile da %.0f s (%s): ricollegalo": (
        "Microphone still not available after %.0f s (%s): plug it back in"
    ),
    "Microfono di nuovo disponibile dopo %.0f s": "Microphone available again after %.0f s",
    "Nessun dispositivo di {kind} contiene '{spec}'. Elencali con: "
    "uv run python scripts/list_audio_devices.py": (
        "No {kind} device contains '{spec}'. List them with: "
        "uv run python scripts/list_audio_devices.py"
    ),
    "Uscita predefinita di Windows non leggibile: %s": "Windows default output not readable: %s",
    "Microfono: guadagno da +%.0f a +%.0f dB (%s)": "Microphone: gain from +%.0f to +%.0f dB (%s)",
    "Microfono: guadagno +%.0f dB (salvato dall'ultima volta)": (
        "Microphone: gain +%.0f dB (saved last time)"
    ),
    "Microfono basso anche con +%.0f dB (voce a %.0f dBFS): alza il livello del microfono nelle "
    "impostazioni audio di Windows o avvicinati": (
        "Microphone still too quiet with +%.0f dB (voice at %.0f dBFS): raise the microphone "
        "level in Windows sound settings or move closer"
    ),
    "File del livello microfono illeggibile: riparto da zero": (
        "Microphone level file unreadable: starting from zero"
    ),
    "Impossibile salvare il livello del microfono: %s": "Could not save the microphone level: %s",
    "Uscita audio: %s (latenza %.0f ms)": "Audio output: %s (latency %.0f ms)",
    "Durata dell'audio ancora in uscita non disponibile": (
        "Length of the audio still coming out of the speakers not available"
    ),
    "Uscita predefinita di Windows cambiata in %s, che non c'era all'avvio: riavvia CLAUDIO per "
    "usarla": (
        "Windows default output changed to %s, which was not there at start-up: restart CLAUDIO "
        "to use it"
    ),
    "Uscita predefinita di Windows cambiata: %s": "Windows default output changed: %s",
    "Uscita %s non apribile (%s): uso quella di base": (
        "Output %s cannot be opened (%s): using the default"
    ),
    "Uscita audio non disponibile (%s): riapro il dispositivo": (
        "Audio output not available (%s): reopening the device"
    ),
    "Modello Silero VAD mancante: {path}": "Silero VAD model missing: {path}",
    # checks
    "{count} comandi in {file} ({languages})": "{count} commands in {file} ({languages})",
    "comandi: {error}": "commands: {error}",
    "modello {path}": "model {path}",
    "wake word {name} (soglia {threshold})": "wake word {name} (threshold {threshold})",
    "GPU CUDA: {count} (tipi: {types})": "CUDA GPU: {count} (types: {types})",
    "microfono": "microphone",
    "uscita audio": "audio output",
    " (segue l'uscita predefinita di Windows)": " (follows the Windows default output)",
    "Qualcosa manca: vedi le righe ERR. Modelli: uv run python scripts/download_models.py": (
        "Something is missing: see the ERR lines. Models: uv run python scripts/download_models.py"
    ),
    "WARN voce %s (%s) mancante: risponderò con quella principale. Scaricala con: "
    "uv run python scripts/download_models.py --skip-whisper": (
        "WARN voice %s (%s) missing: I will answer with the main one. Download it with: "
        "uv run python scripts/download_models.py --skip-whisper"
    ),
    "WARN voce Kokoro %s (%s) sconosciuta: risponderò con quella principale": (
        "WARN Kokoro voice %s (%s) unknown: I will answer with the main one"
    ),
    "WARN nessuna GPU CUDA: lo STT userà la CPU (%s)": (
        "WARN no CUDA GPU: STT will use the CPU (%s)"
    ),
    "WARN controllo GPU fallito: %s": "WARN GPU check failed: %s",
    "modello Whisper {name} ({size} GB)": "Whisper model {name} ({size} GB)",
    "modello Whisper {name} non scaricato in {folder}": (
        "Whisper model {name} not downloaded in {folder}"
    ),
    "modello Whisper {name} incompleto in {folder}: mancano {files}": (
        "Whisper model {name} incomplete in {folder}: missing {files}"
    ),
    "Scaricalo con": "Download it with",
    "senza GPU": "without a GPU",
    "con la GPU": "with the GPU",
    "WARN %s: serve solo %s (%s)": "WARN %s: only needed %s (%s)",
    '[stt] device = "cuda" senza GPU CUDA: Whisper non partirà': (
        '[stt] device = "cuda" without a CUDA GPU: Whisper will not start'
    ),
    # config
    "File di configurazione non trovato: {path}": "Configuration file not found: {path}",
    "{path}: TOML non valido ({error})": "{path}: invalid TOML ({error})",
    "{path}: valori non validi -> {problems}": "{path}: invalid values -> {problems}",
    # metrics
    "Latenza udibile=%s ms M1=%s ms M2=%s ms (STT %s ms, TTS prima frase %s ms)": (
        "Latency audible=%s ms M1=%s ms M2=%s ms (STT %s ms, TTS first sentence %s ms)"
    ),
    "Metriche: %s": "Metrics: %s",
    # router
    "Azione eseguita: %s": "Action done: %s",
    "Azione sconosciuta '{action}' nel comando '{command}'": (
        "Unknown action '{action}' in command '{command}'"
    ),
    "{path}: il comando '{command}' ha un livello non valido ({level})": (
        "{path}: command '{command}' has an invalid level ({level})"
    ),
    "{path}: comando duplicato '{command}'": "{path}: duplicate command '{command}'",
    "{path}: il comando '{command}' non ha frasi": "{path}: command '{command}' has no phrases",
    "Frase '{phrase}' ambigua: {first} e {second}": (
        "Ambiguous phrase '{phrase}': {first} and {second}"
    ),
    "Spento, ignoro: %r": "Off, ignoring: %r",
    "In pausa, ignoro: %r": "Paused, ignoring: %r",
    "Richiesta non riconosciuta: %r": "Request not recognised: %r",
    "Errore eseguendo %s": "Error running %s",
    # stt
    "STT riscaldato in %.0f ms": "STT warmed up in %.0f ms",
    "Lingua: %s (%.2f)": "Language: %s (%.2f)",
    "Trascrizione scartata (allucinazione nota): %r": (
        "Transcript dropped (known hallucination): %r"
    ),
    "Trascrizione scartata (ripetizione): %r": "Transcript dropped (repetition): %r",
    "Trascrizione scartata (sembra silenzio, no_speech %.2f, logprob %.2f): %r": (
        "Transcript dropped (sounds like silence, no_speech %.2f, logprob %.2f): %r"
    ),
    "Trascrizione uguale a un pezzo del prompt, la rifaccio senza: %r": (
        "Transcript matches a piece of the prompt, redoing it without: %r"
    ),
    "nessuna GPU CUDA trovata": "no CUDA GPU found",
    "GPU non utilizzabile (%s): passo alla CPU con '%s' %s": (
        "GPU not usable (%s): switching to the CPU with '%s' %s"
    ),
    # system
    "Sistema: %s": "System: %s",
    "Comando di sistema sconosciuto '{command}'": "Unknown system command '{command}'",
    "Avviso del cambio di stato non riuscito": "State change notification failed",
    "Riprovato in %s: %r -> %r": "Retried in %s: %r -> %r",
    "Riprovato in %s, non capito neanche così: %r": "Retried in %s, still not understood: %r",
    # safety
    "Conferma richiesta (livello %d): %s": "Confirmation asked (level %d): %s",
    "Conferma data (livello %d): eseguo %s": "Confirmation given (level %d): running %s",
    "Conferma rifiutata (livello %d): %s non eseguito": (
        "Confirmation refused (level %d): %s not run"
    ),
    "Conferma non chiara (livello %d): %s non eseguito": (
        "Confirmation unclear (level %d): %s not run"
    ),
    "Conferma scaduta: %s non eseguito": "Confirmation expired: %s not run",
    "Domanda scaduta: %s non eseguito": "Question expired: %s not run",
    "Messaggio scritto con una domanda a voce in attesa: la annullo": (
        "Message typed while a spoken question was waiting: cancelling it"
    ),
    "Nuova richiesta sopra la risposta: %s non eseguito": "New request over the reply: %s not run",
    "Offerta di Sonnet scaduta: interrotta": "Sonnet offer expired: interrupted",
    "Offerta di Sonnet non sentita: annullata": "Sonnet offer not heard: cancelled",
    "Offerta di Sonnet non fatta: spento o in pausa": "Sonnet offer not made: off or paused",
    "Domanda non posta: spento o in pausa": "Question not asked: off or paused",
    "Domanda non sentita: la ripeto (%s)": "Question not heard: saying it again (%s)",
    "Basta: fine della conversazione": "Stop: end of the conversation",
    "Ripeto: %r": "Repeating: %r",
    "Fine della conversazione: torno in attesa della wake word": (
        "End of the conversation: waiting for the wake word again"
    ),
    "Log: %d file più vecchi di %d giorni eliminati": "Logs: %d files older than %d days deleted",
    "Impossibile eliminare il vecchio log %s": "Could not delete the old log %s",
    "Impossibile tagliare il vecchio log %s": "Could not trim the old log %s",
    "Metriche: %d righe vecchie tolte da metrics.jsonl": (
        "Metrics: %d old rows removed from metrics.jsonl"
    ),
    "Log: %d righe più vecchie di %d giorni tolte da %s": (
        "Log: %d lines older than %d days removed from %s"
    ),
    "Risposta non sentita (%s), la scarto: %r": "Answer not heard well (%s), discarded: %r",
    "Conferma non sentita: chiedo ancora": "Confirmation not heard: asking again",
    "Conferma non sentita: chiedo ancora (%s)": "Confirmation not heard: asking again (%s)",
    "Il nome sopra la domanda: %s annullato": "Name over the question: %s cancelled",
    "Rumore scambiato per parole (%s), ignoro: %r": "Noise heard as words (%s), ignored: %r",
    "Frase vuota mentre aspetto una risposta: continuo ad ascoltare": (
        "Empty phrase while an answer is expected: still listening"
    ),
    "Browser %r sconosciuto: uso quello predefinito": "Unknown browser %r: using the default one",
    "Non è una richiesta, fine della conversazione: %r": (
        "Not a request, end of the conversation: %r"
    ),
    "Ascolto durante la risposta non riuscito": "Listening while speaking failed",
    "Sentito mentre parlo, non è per me: %r": "Heard while speaking, not for me: %r",
    "Interrotto a voce: %r": "Interrupted by voice: %r",
    "Sentito mentre elaboravo, non è un 'basta': lo ignoro: %r": (
        "Heard while processing, not a 'basta': ignored: %r"
    ),
    "Risposta interrotta": "Reply interrupted",
    "Controllo voce Voice fallito: %s": "Voice voice check failed: %s",
    "Voce Voice %s: f0 %s, melodia %s, salti %d, tremolii %d, %.1f LUFS, "
    "picco %.1f dBFS (take %.1f LUFS)%s - %s": (
        "Voice voice %s: f0 %s, melody %s, jumps %d, flicker %d, %.1f LUFS, "
        "peak %.1f dBFS (take %.1f LUFS)%s - %s"
    ),
    "Take di Voice scartata (seme %s): %s - %s": "Voice take dropped (seed %s): %s - %s",
    "Take di Voice suonata anche se non buona (%s) - %s": (
        "Voice take played although not good (%s) - %s"
    ),
    "Tabella delle take di Voice illeggibile (%s): riparto da zero": (
        "Voice takes table unreadable (%s): starting from scratch"
    ),
    "Take salvata di Voice illeggibile (%s): la genero": (
        "Saved Voice take unreadable (%s): generating it"
    ),
    "Tabella delle take di Voice non salvata: %s": "Voice takes table not saved: %s",
    "Interrotto da una nuova richiesta: %r": "Interrupted by a new request: %r",
    "Riprendo la risposta interrotta: %r": "Resuming the interrupted reply: %r",
    "Non riprendo la risposta interrotta: rispondeva a una frase incerta": (
        "Not resuming the interrupted reply: it answered a phrase Whisper doubted"
    ),
    "Non riprendo la risposta interrotta: troppo breve": (
        "Not resuming the interrupted reply: too short"
    ),
    "Non riprendo la risposta interrotta: la sua azione è stata fermata": (
        "Not resuming the interrupted reply: its action was stopped"
    ),
    "Continua: ridico il testo mancante": "Go on: saying the missing text again",
    "Seconda opinione di Whisper non riuscita": "Whisper's second opinion failed",
    "Seconda opinione di Whisper spenta: Whisper %s su %s": (
        "Whisper's second opinion off: Whisper %s on %s"
    ),
    "Seconda opinione: %r era %r": "Second opinion: %r was %r",
    "Seconda opinione incerta: %r, forse %r": "Unsure second opinion: %r, maybe %r",
    "Seconda opinione: %r, Whisper propone %r: scartata": (
        "Second opinion: %r, Whisper proposes %r: dropped"
    ),
    "Seconda trascrizione scartata (allucinazione nota): %r": (
        "Second transcription dropped (known hallucination): %r"
    ),
    "Frase lasciata a metà, ascolto il resto: %r": "Phrase left halfway, waiting for the rest: %r",
    "Vocabolario di Whisper: %d cartelle, %d programmi (%.0f ms)": (
        "Whisper vocabulary: %d folders, %d programs (%.0f ms)"
    ),
    "Lettura dei nomi per Whisper non riuscita": "Could not read the names for Whisper",
    "Finestre aperte non lette per Whisper": "Could not read the open windows for Whisper",
    "La mia voce nel microfono, la ignoro: %r": "My own voice heard again, ignored: %r",
    "La mia voce nel microfono dopo la risposta, la ignoro: %r": (
        "My own voice heard again after the reply, ignored: %r"
    ),
    "Interrotto a voce (insieme alla mia eco): %r": "Stopped by voice (along with my echo): %r",
    "Sentito mentre parlo, senza il mio nome: lo ignoro: %r": (
        "Heard while speaking, without my name: ignored: %r"
    ),
    "Voce troppo debole mentre parlo (%.0f dBFS, %.0f prima del guadagno): ignorata": (
        "Voice too quiet while speaking (%.0f dBFS, %.0f before the gain): ignored"
    ),
    "La frase era cominciata mentre non ascoltavo: tengo anche quell'audio": (
        "The phrase began while I was not listening: keeping that audio too"
    ),
    "Misura della voce sorda non riuscita": "Measuring the voice heard while deaf failed",
    "Impossibile salvare l'audio scartato": "Could not save the dropped audio",
    "Salvato in %s (%.0f dBFS)": "Saved in %s (%.0f dBFS)",
    "Abbasso la risposta: voce a %.0f dBFS (%.0f prima del guadagno)": (
        "Lowering the reply: voice at %.0f dBFS (%.0f before the gain)"
    ),
    "Risposta di nuovo a volume pieno": "Reply back to full volume",
    # cost
    "Nessun prezzo per il modello '{model}' in config/pricing.toml": (
        "No price for model '{model}' in config/pricing.toml"
    ),
    "File dei prezzi non trovato: {path}": "Prices file not found: {path}",
    "Budget giornaliero: %d%% speso": "Daily budget: %d%% spent",
    "Costo chiamata %s: %.5f %s": "Call cost %s: %.5f %s",
    # tts
    "Effetto voce '{name}' sconosciuto (disponibili: {known})": (
        "Unknown voice effect '{name}' (available: {known})"
    ),
    "Kokoro: mancano {files} in {folder}. Esegui: uv run python scripts/download_models.py": (
        "Kokoro: {files} missing in {folder}. Run: uv run python scripts/download_models.py"
    ),
    "Frase troppo lunga per Kokoro (%d fonemi): la taglio": (
        "Sentence too long for Kokoro (%d phonemes): cutting it"
    ),
    "Voce Kokoro '{voice}' sconosciuta (disponibili: {known})": (
        "Unknown Kokoro voice '{voice}' (available: {known})"
    ),
    "Voce Piper '{voice}' mancante in {folder}. Esegui: uv run python scripts/download_models.py": (
        "Piper voice '{voice}' missing in {folder}. Run: uv run python scripts/download_models.py"
    ),
    "TTS (%s): %s": "TTS (%s): %s",
    "Voice non disponibile (%s): uso %s": "Voice not available (%s): using %s",
    "worker Voice non avviabile: {error}": "Voice worker cannot start: {error}",
    "worker Voice: {error}": "Voice worker: {error}",
    "worker Voice: nessuna risposta in {seconds} s": "Voice worker: no answer in {seconds} s",
    "worker Voice terminato": "Voice worker ended",
    "Worker Voice pronto in %.1f s (VRAM GPU %d MB)": (
        "Voice worker ready in %.1f s (GPU VRAM %d MB)"
    ),
    "Worker Voice: protocollo rotto (%s)": "Voice worker: broken protocol (%s)",
    "Voice non ha risposto (%s): uso la voce di ripiego": (
        "Voice did not answer (%s): using the fallback voice"
    ),
    "Riavvio del worker Voice fallito: %s": "Voice worker restart failed: %s",
    "Accenti di Voice spenti: lessico non leggibile (%s)": (
        "Voice's written accents off: lexicon not readable (%s)"
    ),
    "Voice: parola sconosciuta %r, candidata per [tts.jack_words]": (
        "Voice: unknown word %r, a candidate for [tts.jack_words]"
    ),
    "Voice: parola sconosciuta %r (proposta: %r), candidata per [tts.jack_words]": (
        "Voice: unknown word %r (proposal: %r), a candidate for [tts.jack_words]"
    ),
    # wake word
    "Modello wake word '{model}' non trovato in {folder}. Se lo hai addestrato tu, "
    "copialo lì (scripts/wakeword/README.md); altrimenti esegui: "
    "uv run python scripts/download_models.py": (
        "Wake word model '{model}' not found in {folder}. If you trained it yourself, "
        "copy it there (scripts/wakeword/README.md); otherwise run: "
        "uv run python scripts/download_models.py"
    ),
    "Modello {name} mancante in {folder}": "Model {name} missing in {folder}",
    "Wake word: %s": "Wake word: %s",
    "Wake word sotto soglia: %s %.2f (soglia %.2f)": (
        "Wake word below threshold: %s %.2f (threshold %.2f)"
    ),
    "Wake word, soglie %s: %s": "Wake word, %s thresholds: %s",
    "da spento": "off",
    "normali": "normal",
    "Verifica della wake word non riuscita": "Wake word check failed",
    "Nome sentito prima della richiesta: %r": "Name heard before the request: %r",
    "Conversazione non salvata": "Conversation not saved",
    "Rotazione di %s non riuscita": "Rotation of %s failed",
    "Metriche non salvate": "Metrics not saved",
    "Lettura della GPU non avviata": "GPU reading not started",
    "Lettura della GPU non riuscita": "GPU reading failed",
    "Nuova scansione dei dispositivi non riuscita": "Device re-scan failed",
    "Audio bloccato: %d nuove scansioni fallite di seguito (%s), mi riavvio": (
        "Audio stuck: %d device re-scans failed in a row (%s), restarting"
    ),
    "Sessione salvata in %s": "Session saved in %s",
    "Chat: %d messaggi più vecchi di %d giorni eliminati": (
        "Chat: %d messages older than %d days deleted"
    ),
    "Chat non salvata": "Chat not saved",
    "Chat aperta": "Chat opened",
    "Chat chiusa": "Chat closed",
    "Comando chat sconosciuto '{command}'": "Unknown chat command '{command}'",
    "Avviso a voce: %s": "Spoken notice: %s",
    "Voice si sta ancora caricando: questa frase la dice la voce di riserva": (
        "Voice is still loading: the fallback voice says this sentence"
    ),
    "La voce di Voice non è partita: uso quella di riserva.": (
        "Voice's voice did not start: using the backup voice."
    ),
    "All'avvio la scheda video era quasi piena.": "At startup the graphics card was almost full.",
    "Scheda video occupata (libera %d MB su %d%s): finché Voice non è pronto risponde la "
    "voce di riserva": (
        "Graphics card busy (%d MB free of %d%s): the backup voice answers until Voice is ready"
    ),
    ", calcolo al {pct}%": ", compute at {pct}%",
    # gpu
    "nvidia-smi non disponibile: %s": "nvidia-smi not available: %s",
    "nvidia-smi non disponibile: nessuna risposta in %.0f s": (
        "nvidia-smi not available: no answer in %.0f s"
    ),
    "nvidia-smi: risposta non letta: %r": "nvidia-smi: answer not understood: %r",
    "La scheda video non è disponibile: ti capisco più lentamente.": (
        "The graphics card is not available: I understand you more slowly."
    ),
    "Il motivo è nel log.": "The reason is in the log.",
    # Claude (brain/, Phase 2)
    "Claude: %s (ragionamenti: %s), max %d token (con strumenti %d), thinking %s, "
    "cache %s, budget %.2f al giorno, personalità %d caratteri": (
        "Claude: %s (reasoning: %s), max %d tokens (with tools %d), thinking %s, "
        "cache %s, budget %.2f a day, personality %d characters"
    ),
    "Personalità creata in %s (modificala quando vuoi)": (
        "Personality created in %s (edit it whenever you like)"
    ),
    "Non riesco a creare %s (%s): uso %s": "Cannot create %s (%s): using %s",
    "Personalità non letta (%s): tono neutro": "Personality not read (%s): neutral tone",
    "%s supera %d caratteri: tengo solo l'inizio (ogni carattere costa a ogni richiesta)": (
        "%s is over %d characters: keeping only the start (every character costs on every request)"
    ),
    "Sonnet spento, solo Haiku: %s": "Sonnet off, Haiku only: %s",
    "Ipotesi di Claude spente: %s": "Claude guesses off: %s",
    "Haiku propone Sonnet: chiedo conferma": "Haiku proposes Sonnet: asking first",
    "Sonnet chiesto per una storia: risponde Haiku": "Sonnet asked for a story: Haiku answers",
    "Sonnet approvato": "Sonnet approved",
    "Sonnet rifiutato: risponde Haiku": "Sonnet declined: Haiku answers",
    "Richiesta dettagliata: propongo Sonnet": "Detailed request: proposing Sonnet",
    "Wake word debole (%.2f): Whisper controlla il nome": (
        "Weak wake word (%.2f): Whisper checks the name"
    ),
    "Richiesta di ragionare: chiedo direttamente a Sonnet": (
        "Asked to reason: asking Sonnet directly"
    ),
    "Claude: connessione anticipata non riuscita: %s": "Claude: early connection failed: %s",
    "Preparazione della risposta non riuscita": "Getting the reply ready failed",
    "Scritto nella finestra: %r": "Written in the window: %r",
    "Errore rispondendo al messaggio scritto": "Error answering the written message",
    "Messaggi della finestra non letti": "Window messages not read",
    "Messaggio dalla finestra rifiutato (origine %s)": "Window message refused (origin %s)",
    "Messaggio dalla finestra in coda: %d": "Window message queued: %d",
    "Finestra della chat non portata in primo piano": "Chat window not brought to the front",
    "Claude spento ([claude] enabled = false): solo comandi locali": (
        "Claude off ([claude] enabled = false): local commands only"
    ),
    "ANTHROPIC_API_KEY mancante nel file .env: Claude non risponderà": (
        "ANTHROPIC_API_KEY missing from the .env file: Claude will not answer"
    ),
    "Claude spento: %s": "Claude off: %s",
    "Claude: chiave API mancante (ANTHROPIC_API_KEY nel file .env)": (
        "Claude: API key missing (ANTHROPIC_API_KEY in the .env file)"
    ),
    "Claude bloccato: budget di oggi finito (%d%%)": (
        "Claude blocked: today's budget is spent (%d%%)"
    ),
    "Claude ha rifiutato la richiesta": "Claude refused the request",
    "Promessa senza azione": "Promise without an action",
    "Parole prima dell'azione trattenute e scartate: %d": (
        "Words before the action held and dropped: %d"
    ),
    "Claude: stream interrotto, riprovo una volta: %s": "Claude: stream broken, retrying once: %s",
    "Claude: risposta tagliata al limite di %d token": "Claude: reply cut at the %d token limit",
    "Claude: chiamata tagliata al limite di %d token": "Claude: call cut at the %d token limit",
    "Claude %s: %d in, %d out, cache %d letti / %d scritti (TTL %s), "
    "primo token %s ms, prima parola %s ms, fine %s ms%s": (
        "Claude %s: %d in, %d out, cache %d read / %d written (TTL %s), "
        "first token %s ms, first word %s ms, end %s ms%s"
    ),
    ", interrotta (stima)": ", cut short (estimate)",
    "Claude: chiave API non valida (401)": "Claude: invalid API key (401)",
    "Claude non raggiungibile: %s": "Claude unreachable: %s",
    "Claude: evento illeggibile nello stream: %s": "Claude: unreadable event in the stream: %s",
    "Claude errore %s: %s": "Claude error %s: %s",
    "Claude: spesa non registrata": "Claude: spending not recorded",
    "Non è un comando, chiedo a Claude: %r": "Not a command, asking Claude: %r",
    # Phase 3: actions on the PC
    "Azioni sul PC: %d strumenti, cartelle %s, %d tasti senza conferma": (
        "PC actions: %d tools, folders %s, %d keys without confirmation"
    ),
    "Azioni sul PC spente ([pc] enabled = false)": "PC actions off ([pc] enabled = false)",
    "Azioni sul PC: solo su Windows": "PC actions: Windows only",
    "Conferma data (livello %d): eseguo": "Confirmed (level %d): running",
    "Conferma %s: azione non eseguita": "Confirmation %s: action not run",
    "Azione PC %s livello %d: %s (%d ms)": "PC action %s level %d: %s (%d ms)",
    "[pc] safe_keys: tasto non valido ignorato: %r": "[pc] safe_keys: invalid key ignored: %r",
    "Azione PC fallita: %s": "PC action failed: %s",
    "Comando proposto: %s": "Command proposed: %s",
    "Percorso %r non trovato: uso %s": "Path %r not found: using %s",
    "Elenco delle cartelle: %d in %d ms%s": "Folder list: %d in %d ms%s",
    "Elenco delle cartelle non letto": "Folder list not read",
    "Ricerca %r: niente, %d nomi simili": "Search %r: nothing, %d similar names",
    "Indice: %d risultati fuori dalle cartelle permesse": (
        "Index: %d results outside the allowed folders"
    ),
    "Incolla non riuscito (%s): scrivo tasto per tasto": "Paste failed (%s): typing key by key",
    "Finestra della chat non aperta": "Chat window not opened",
    "Comando: albero di processi non chiuso, chiudo solo PowerShell": (
        "Command: process tree not closed, closing PowerShell only"
    ),
    "Screenshot di %s: %d x %d, %d KB": "Screenshot of %s: %d x %d, %d KB",
    "Claudio gira come amministratore: i comandi da terminale sono spenti": (
        "Claudio runs as administrator: terminal commands are off"
    ),
    "Non so se Claudio gira come amministratore: comandi spenti": (
        "Cannot tell whether Claudio runs as administrator: commands off"
    ),
    "Comando eseguito: %s -> %s": "Command run: %s -> %s",
    "Comando rifiutato: %r (%s)": "Command refused: %r (%s)",
    "Finestra %r non visibile: screenshot dello schermo": (
        "Window %r not visible: screenshot of the screen"
    ),
    "Risposta alla conferma di Claude: %r": "Answer to Claude's confirmation: %r",
    "App nel menu Start: %d": "Apps in the Start menu: %d",
    "Lettura di %r interrotta dopo %.1f s": "Reading %r stopped after %.1f s",
    "Lettura di %r fallita dopo l'azione": "Reading %r failed after the action",
    "Appunti: formato %s non ripristinato": "Clipboard: format %s not restored",
    "Appunti non ripristinati": "Clipboard not restored",
    "Focus su %r non riuscito (%s)": "Focus on %r failed (%s)",
    "Elenco finestre fallito dopo l'avvio": "Window list failed after the launch",
    "COM non inizializzato per le azioni sul PC": "COM not initialised for the PC actions",
    "Indice di Windows non disponibile (%s): cerco nelle cartelle": (
        "Windows Search index unavailable (%s): walking the folders"
    ),
    # IT-0: a misheard command, guessed by Claude (brain/guess.py)
    "Ipotesi sulla frase incerta non riuscita": "Guess on the unclear phrase failed",
    "Ipotesi di Claude illeggibile: %r": "Claude's guess unreadable: %r",
    "Budget di oggi finito: non chiedo a Claude cosa hai detto": (
        "Today's budget is spent: not asking Claude what you said"
    ),
    "Claude non ha risposto in %.1f s: frase scartata": (
        "Claude did not answer in %.1f s: phrase dropped"
    ),
    "Ipotesi di Claude non riuscita: %s": "Claude's guess failed: %s",
    "Ipotesi di Claude: spesa non registrata": "Claude's guess: spending not recorded",
    "Frase incerta %r: forse %r (%d%%, %s) -> %s": "Unclear phrase %r: maybe %r (%d%%, %s) -> %s",
    "Chiedo conferma della richiesta dedotta: %r": "Asking to confirm the guessed request: %r",
    "Richiesta dedotta rifiutata: %r": "Guessed request refused: %r",
    "Nessuna risposta: %r non eseguito": "No answer: %r not done",
    "La mia domanda nel microfono, non è una risposta: %r": (
        "My own question in the microphone, not an answer: %r"
    ),
    "Sì: rispondo a %r": "Yes: answering %r",
    "Non era %r: nuova richiesta %r": "It was not %r: new request %r",
    # Phase 4: long-term memory (memory/)
    "Memoria spenta ([memory] enabled = false)": "Memory off ([memory] enabled = false)",
    "Memoria non disponibile (%s): %s": "Memory unavailable (%s): %s",
    "Memoria: %d ricordi in %s": "Memory: %d memories in %s",
    "Memoria: %s": "Memory: %s",
    "Ricordo rifiutato: sembra una password o un codice": (
        "Memory refused: it looks like a password or a code"
    ),
    "Ricordo salvato (%s, %s): %s": "Memory saved (%s, %s): %s",
    "Ricordi dimenticati: %s": "Memories forgotten: %s",
    "Memoria non disponibile": "Memory unavailable",
    "Il file della memoria non c'è più: riparto senza ricordi": (
        "The memory file is gone: starting again with no memories"
    ),
    "Ricordo dimenticato dopo la proposta di Sonnet: proposta annullata": (
        "A memory was forgotten after the Sonnet offer: offer dropped"
    ),
    "Memoria svuotata: %d ricordi dimenticati": "Memory wiped: %d memories forgotten",
    # IT-1: always on (single_instance.py, supervisor.py, tray.py)
    "CLAUDIO è già acceso: questa copia si chiude": "CLAUDIO is already running: this copy closes",
    "CLAUDIO si è fermato per un errore": "CLAUDIO stopped because of an error",
    "Nessun audio dal microfono: chiudo senza aspettarlo": (
        "No audio from the microphone: closing without waiting for it"
    ),
    "Supervisore: avvio %s": "Supervisor: starting %s",
    "CLAUDIO chiuso (codice %d): il supervisore si ferma": (
        "CLAUDIO closed (code %d): the supervisor stops"
    ),
    "CLAUDIO si è chiuso per errore %d volte in %.0f minuti: non lo riavvio più. "
    "Il motivo è in logs/claudio.log.jsonl": (
        "CLAUDIO crashed %d times in %.0f minutes: not restarting it again. "
        "The reason is in logs/claudio.log.jsonl"
    ),
    "CLAUDIO si è chiuso per errore (codice %d dopo %.0f s): lo riavvio tra %.0f s": (
        "CLAUDIO crashed (code %d after %.0f s): restarting it in %.0f s"
    ),
    "si avvia...": "starting...",
    "acceso": "on",
    'in pausa: di\' "Claudio, svegliati"': 'paused: say "Claudio, wake up"',
    'spento: di\' "Claudio, accenditi"': 'off: say "Claudio, turn yourself on"',
    "si chiude...": "closing...",
    "Accendi": "Turn on",
    "Spegni": "Turn off",
    "Pausa": "Pause",
    "Apri la chat": "Open the chat",
    "Chiudi CLAUDIO": "Close CLAUDIO",
    "Icona nella system tray non disponibile (%s): CLAUDIO va avanti senza": (
        "System tray icon not available (%s): CLAUDIO goes on without it"
    ),
    "Icona nella system tray: %s": "System tray icon: %s",
    "Icona nella system tray chiusa per errore": "System tray icon closed by an error",
    "Icona nella system tray non aggiornata": "System tray icon not updated",
    "Icona nella system tray non chiusa": "System tray icon not closed",
    "Icona nella system tray: il suo thread non si è fermato": (
        "System tray icon: its thread did not stop"
    ),
    "Chiusura chiesta dall'icona nella system tray": "Close requested from the system tray icon",
}


def set_language(code: str) -> None:
    global _current
    if code not in LANGUAGES:
        raise ValueError(f"language must be one of {', '.join(LANGUAGES)}, not '{code}'")
    _current = code


def current() -> str:
    return _current


def tr(text: str, **values: Any) -> str:
    """`text` in the program's language, with {names} filled in from `values`."""
    if _current == "en":
        text = EN.get(text, text)
    return text.format(**values) if values else text


class TranslateFilter(logging.Filter):
    """Translates every log message on its way to a handler (the %-arguments stay as they are)."""

    def filter(self, record: logging.LogRecord) -> bool:
        if _current != "it" and isinstance(record.msg, str):
            record.msg = EN.get(record.msg, record.msg)
        return True
