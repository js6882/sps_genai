"""FastAPI deployment for the Assignment 5 GPT-2 policy."""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

import torch
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from train_rl import EVAL_SEED, FORMAT, load_policy, rollouts

HERE = Path(__file__).resolve().parent


@asynccontextmanager
async def lifespan(app: FastAPI):
    base_dir = Path(os.environ.get("GPT2_BASE_DIR", "/models/gpt2-nectar"))
    adapter_dir = HERE / "results/adapter"
    if not (base_dir / "model.safetensors").is_file():
        raise RuntimeError(f"Module 9 checkpoint missing at {base_dir}. Prepare or mount it before starting the API.")
    torch.set_num_threads(4)
    app.state.model, app.state.tokenizer = load_policy(base_dir, adapter_dir)
    app.state.generation_lock = Lock()
    yield


app = FastAPI(title="Assignment 5", lifespan=lifespan)


class GenerationRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    context: str = Field(min_length=1, max_length=6000, examples=["Saturn is best known for its rings."])
    question: str = Field(min_length=1, max_length=600, examples=["Which planet is best known for its rings?"])
    seed: int = Field(default=EVAL_SEED, ge=0, le=2**32 - 1)


class GenerationResponse(BaseModel):
    generated_text: str
    format_ok: bool


@app.get("/health")
def health(request: Request):
    return {"status": "ready", "model": "gpt2-nectar", "rl_adapter_loaded": bool(request.app.state.model.active_adapters)}


@app.post("/generate_with_llm", response_model=GenerationResponse)
def generate_with_llm(payload: GenerationRequest, request: Request):
    state = request.app.state
    try:
        with state.generation_lock, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(payload.seed)
            _, _, _, texts = rollouts(state.model, state.tokenizer, payload.context, payload.question, 1)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    text = texts[0]
    return GenerationResponse(generated_text=text, format_ok=FORMAT.fullmatch(text) is not None)
