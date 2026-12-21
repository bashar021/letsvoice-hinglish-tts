"""FastAPI TTS microservice for alpha-ai/LetsVoice-Hinglish-TTS-0.5B (Spark-TTS)."""
from __future__ import annotations

import audioop
import io
import os
import re
import sys
import threading
import wave
from pathlib import Path
from typing import Literal

import numpy as np
import torch
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn, *args, **kwargs: fn  # type: ignore[attr-defined]
from fastapi import FastAPI, Response
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
SPARK_SRC = ROOT / "spark_tts_src"
if str(SPARK_SRC) not in sys.path:
    sys.path.insert(0, str(SPARK_SRC))

from sparktts.models.bicodec import BiCodec  # noqa: E402
from sparktts.utils.file import load_config  # noqa: E402

VOICES = ["riya", "riya_narrator", "arjun", "arjun_narrator"]

app = FastAPI(title="LetsVoice Hinglish TTS 0.5B Server", version="1.0.0")
_lock = threading.Lock()
_state: dict = {}


def _select_device() -> torch.device:
    forced = os.environ.get("LETSVOICE_DEVICE", "").strip()
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _get_models():
    if _state:
        return _state
    device = _select_device()
    configs = load_config(str(ROOT / "config.yaml"))
    sample_rate = int(configs.get("sample_rate", 16000))

    tokenizer = AutoTokenizer.from_pretrained(str(ROOT / "LLM"))
    llm = AutoModelForCausalLM.from_pretrained(str(ROOT / "LLM"))
    llm.to(device)
    llm.eval()

    bicodec = BiCodec.load_from_checkpoint(str(ROOT / "BiCodec")).to(device)
    bicodec.eval()

    _state["device"] = device
    _state["sample_rate"] = sample_rate
    _state["tokenizer"] = tokenizer
    _state["llm"] = llm
    _state["bicodec"] = bicodec
    return _state


def _synthesize(text: str, voice: str) -> tuple[np.ndarray, int]:
    st = _get_models()
    device: torch.device = st["device"]
    sample_rate: int = st["sample_rate"]
    tokenizer = st["tokenizer"]
    llm = st["llm"]
    bicodec = st["bicodec"]

    clean_voice = voice if voice in VOICES else "riya"
    prompt = (
        f"<|task_tts|><|start_content|>{clean_voice}: {text.strip()}"
        f"<|end_content|><|start_global_token|>"
    )
    model_inputs = tokenizer([prompt], return_tensors="pt").to(device)

    with torch.no_grad():
        generated_ids = llm.generate(
            **model_inputs,
            max_new_tokens=1500,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            temperature=0.8,
        )
        output_ids = generated_ids[:, model_inputs.input_ids.shape[1]:]
        predicts = tokenizer.batch_decode(output_ids, skip_special_tokens=False)[0]

        global_matches = [int(x) for x in re.findall(r"bicodec_global_(\d+)", predicts)]
        semantic_matches = [int(x) for x in re.findall(r"bicodec_semantic_(\d+)", predicts)]
        if not global_matches or not semantic_matches:
            return np.zeros(0, dtype=np.float32), sample_rate

        global_ids = torch.tensor(global_matches[:32], dtype=torch.long, device=device).unsqueeze(0).unsqueeze(0)
        semantic_ids = torch.tensor(semantic_matches, dtype=torch.long, device=device).unsqueeze(0)
        wav = bicodec.detokenize(semantic_ids, global_ids)
        audio = wav.squeeze().detach().cpu().float().numpy()
        return audio, sample_rate


class TtsRequest(BaseModel):
    text: str
    voice: str = "riya"
    lang: str = "hinglish"
    format: Literal["pcm16", "wav", "mulaw"] = "pcm16"
    sample_rate: int = 24000


@app.on_event("startup")
def _startup():
    _get_models()


@app.get("/health")
def health():
    return {"status": "ok", "model": "LetsVoice-Hinglish-TTS-0.5B", "voices": VOICES}


@app.get("/v1/voices")
@app.get("/voices")
def voices():
    return {"voices": VOICES}


@app.post("/v1/tts")
@app.post("/tts")
def tts(req: TtsRequest):
    with _lock:
        samples, native_sr = _synthesize(req.text, req.voice)
    if len(samples) == 0:
        return Response(content=b"", media_type="application/octet-stream", status_code=422)

    pcm = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype("<i2").tobytes()

    if req.sample_rate != native_sr:
        pcm16, _ = audioop.ratecv(pcm16, 2, 1, native_sr, req.sample_rate, None)

    if req.format == "mulaw":
        out = audioop.lin2ulaw(pcm16, 2)
        return Response(content=out, media_type=f"audio/basic;rate={req.sample_rate}")
    if req.format == "wav":
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(req.sample_rate)
            wf.writeframes(pcm16)
        return Response(content=buf.getvalue(), media_type="audio/wav")

    return Response(content=pcm16, media_type=f"audio/L16;rate={req.sample_rate}")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("LETSVOICE_PORT", "8792"))
    uvicorn.run(app, host="127.0.0.1", port=port)
