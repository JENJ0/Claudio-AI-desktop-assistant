"""The exit crash of 26/11-12/12 (0xC0000409): GPU memory of CTranslate2 freed on the main
thread while the model lives on another one. Windows then ends the process inside ExitProcess
with an uncaught C++ exception from a CUDA object of CTranslate2, and abort().

Claudio hears in worker threads (asyncio.to_thread) and drops what they hand back on the
asyncio loop, the main thread. So what hear_name() and listen_again() hand back must hold no
GPU memory. Needs a CUDA GPU and the configured Whisper model in models/.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

from claudio.config import load_settings

pytestmark = pytest.mark.slow

SETTINGS = load_settings()
WHISPER_DIR = SETTINGS.resolve(SETTINGS.models_dir) / "whisper"
STATUS_STACK_BUFFER_OVERRUN = 0xC0000409  # how abort() ends a process on Windows

CHILD = textwrap.dedent(
    """
    import math
    import sys
    import threading

    import numpy as np

    from claudio.config import load_settings
    from claudio.stt.transcriber import WhisperTranscriber

    settings = load_settings()
    box = {}


    def hear() -> None:
        on_gpu = settings.stt.model_copy(update={"device": "cuda"})  # no CPU fallback
        stt = WhisperTranscriber(on_gpu, settings.resolve(settings.models_dir) / "whisper")
        audio = (np.random.default_rng(1).standard_normal(32000) * 0.05).astype(np.float32)
        if sys.argv[1] == "hear_name":
            heard = stt.hear_name(audio)
        else:
            heard = stt.listen_again(audio, "Apri Chrome.")
        (fit,) = heard.fit(["Claudio."])  # scored on what is handed back
        assert math.isfinite(fit.total), fit
        box["heard"], box["stt"] = heard, stt  # the model outlives the worker, as in Claudio


    worker = threading.Thread(target=hear)
    worker.start()
    worker.join()
    if "heard" not in box:
        sys.exit(1)  # the worker's traceback is on stderr
    del box["heard"]  # dropped on the main thread, as the asyncio loop does
    """
)


# An error after the GPU work: its traceback keeps every frame's locals, the encoder output
# and the logits on the GPU included, and asyncio.to_thread hands it to the loop.
CHILD_ERROR = textwrap.dedent(
    """
    import sys
    import threading

    import numpy as np

    from claudio.config import load_settings
    from claudio.stt import transcriber

    settings = load_settings()
    box = {}


    def broken(*args, **kwargs):
        raise RuntimeError("Whisper failed after its GPU work")


    def hear() -> None:
        on_gpu = settings.stt.model_copy(update={"device": "cuda"})
        stt = transcriber.WhisperTranscriber(
            on_gpu, settings.resolve(settings.models_dir) / "whisper"
        )
        audio = (np.random.default_rng(1).standard_normal(32000) * 0.05).astype(np.float32)
        box["stt"] = stt
        try:
            if sys.argv[1] == "after_encode":
                stt._heard = broken  # hear_name() holds the encoder output in its frame
                stt.hear_name(audio)
            else:
                transcriber.host_logits = broken  # _forced() holds the logits in its frame
                stt.hear_name(audio).fit(["Claudio."])
        except RuntimeError as exc:
            box["error"] = exc


    worker = threading.Thread(target=hear)
    worker.start()
    worker.join()
    if "error" not in box:
        sys.exit(1)
    del box["error"]  # the loop logs it and drops it on the main thread
    """
)


def run_child(script: str, case: str) -> subprocess.CompletedProcess[str]:
    import ctranslate2

    if not ctranslate2.get_cuda_device_count():
        pytest.skip("nessuna GPU CUDA")
    if not any(WHISPER_DIR.glob(f"models--*--faster-whisper-{SETTINGS.stt.model}")):
        pytest.skip(f"Whisper {SETTINGS.stt.model} non scaricato")
    return subprocess.run(
        [sys.executable, "-c", script, case], capture_output=True, text=True, timeout=300
    )


def assert_clean_exit(child: subprocess.CompletedProcess[str], case: str) -> None:
    assert child.returncode != STATUS_STACK_BUFFER_OVERRUN, (
        f"{case}: crash all'uscita (0xC0000409), memoria GPU liberata sul thread principale"
    )
    assert child.returncode == 0, child.stderr[-1500:]


@pytest.mark.skipif(sys.platform != "win32", reason="the crash is in Windows' ExitProcess")
@pytest.mark.parametrize("method", ["hear_name", "listen_again"])
def test_what_whisper_hands_back_can_be_dropped_on_the_main_thread(method: str) -> None:
    assert_clean_exit(run_child(CHILD, method), method)


@pytest.mark.skipif(sys.platform != "win32", reason="the crash is in Windows' ExitProcess")
@pytest.mark.parametrize("case", ["after_encode", "in_fit"])
def test_an_error_of_whisper_can_be_dropped_on_the_main_thread(case: str) -> None:
    assert_clean_exit(run_child(CHILD_ERROR, case), case)
