import os, threading, urllib.request
import numpy as np
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from pydantic import BaseModel, Field
from tokenizers import Tokenizer
from engine import Engine

REPO = os.environ.get("MODEL_REPO", "").strip()   # например: ваш-логин/noda-model
STATE = {"engine": None, "tok": None, "eos": None, "error": None}
LOCK = threading.Lock()


def _fetch(name):
    path = "/tmp/" + name
    if not os.path.exists(path):
        urllib.request.urlretrieve("https://huggingface.co/%s/resolve/main/%s" % (REPO, name), path)
    return path


def _load():
    try:
        tok = Tokenizer.from_file(_fetch("tokenizer.json"))
        eng = Engine.load(_fetch("model_fp16.npz"))
        STATE.update(tok=tok, eos=tok.token_to_id("<|endoftext|>"), engine=eng)
    except Exception as e:
        STATE["error"] = repr(e)


# модель грузится в фоне, чтобы сервер сразу открыл порт
threading.Thread(target=_load, daemon=True).start()

app = FastAPI()


class Req(BaseModel):
    prompt: str = Field(max_length=4000)
    max_new_tokens: int = Field(300, ge=1, le=400)
    temperature: float = Field(0.5, ge=0.05, le=1.5)
    top_k: int = Field(40, ge=1, le=100)


def sample(logits, temp, top_k, rng):
    l = logits.astype(np.float64) / temp
    k = min(top_k, l.size)
    idx = np.argpartition(l, -k)[-k:]
    p = np.exp(l[idx] - l[idx].max())
    p /= p.sum()
    return int(idx[rng.choice(k, p=p)])


def gen(r: Req):
    eng, tok, eos = STATE["engine"], STATE["tok"], STATE["eos"]
    ids = tok.encode(r.prompt).ids[-(eng.B - 32):] or [eos]
    budget = min(r.max_new_tokens, eng.B - len(ids))
    cache, rng = eng.new_cache(), np.random.default_rng()
    out, sent = [], ""
    with LOCK:
        logits = eng.step(ids, 0, cache)
        pos = len(ids)
        for _ in range(budget):
            t = sample(logits, r.temperature, r.top_k, rng)
            if t == eos:
                break
            out.append(t)
            text = tok.decode(out)
            if not text.endswith("\ufffd"):
                if len(text) > len(sent):
                    yield text[len(sent):]
                sent = text
            logits = eng.step([t], pos, cache)
            pos += 1


@app.get("/api/health")
def health():
    return {"ready": STATE["engine"] is not None, "error": STATE["error"]}


@app.post("/api/generate")
def generate(r: Req):
    if STATE["engine"] is None:
        return JSONResponse({"detail": "loading"}, status_code=503)
    return StreamingResponse(gen(r), media_type="text/plain; charset=utf-8",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/")
def index():
    return FileResponse("index.html")
