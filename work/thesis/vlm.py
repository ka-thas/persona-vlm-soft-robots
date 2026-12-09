"""Client for a local llama.cpp server (`llama serve`) that judges one image and returns the answer with its token probabilities.

Every call is appended to a JSONL log, including failed and unparsable ones, so rejected attempts are never lost.
"""
import base64
import json
import math
import re
import time
import urllib.request
from pathlib import Path

DEFAULT_URL = "http://127.0.0.1:8080"
ANSWERS = ("top", "bottom")


def server_info(url=DEFAULT_URL):
    """Build and model of the running server, recorded with every call."""
    props = json.load(urllib.request.urlopen(f"{url}/props"))
    return {"build": props.get("build_info"), "model_path": props.get("model_path")}


def parse_selection(text):
    """Miyazaki's rule: the last double-quoted string in the reply, or None."""
    matches = re.findall(r'"([^"]*)"', text)
    return matches[-1] if matches else None


def answer_probs(tokens):
    """Probabilities of "top" and "bottom" at the last answer token of the reply.

    Spellings that differ only in case, spaces, quotes or asterisks ("Top", " top", "*top") are summed.
    Returns (p_top, p_bottom, index of the answer token) or (None, None, None) if no answer token is found.
    """
    for i in range(len(tokens) - 1, -1, -1):
        if _norm(tokens[i]["token"]) in ANSWERS:
            p = {a: 0.0 for a in ANSWERS}
            for alt in tokens[i]["top_logprobs"]:
                a = _norm(alt["token"])
                if a in p:
                    p[a] += math.exp(alt["logprob"])
            return p["top"], p["bottom"], i
    return None, None, None


def _norm(token):
    return token.strip().strip('"*').lower()


def judge(image_path, prompt, log_path, *, url=DEFAULT_URL, temperature=0.0, top_p=0.95, seed=42,
          max_tokens=4096, top_logprobs=20, thinking=False, meta=None):
    """Ask the VLM about one image and log the call. `meta` is stored with the record (e.g. term, pair id, screen order).

    Prompt caching is off: a prompt the server has already seen is only partly recomputed, which changes the
    numerics enough to flip answers at temperature 0 (see thesis-notes/Inference determinism.md).
    Thinking is off by default: llama-server switches it on for models whose chat template supports it (e.g. Gemma 4),
    and the thinking then replaces the prompt's own step-by-step reasoning.
    """
    b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
    params = {"temperature": temperature, "top_p": top_p, "seed": seed, "max_tokens": max_tokens,
              "logprobs": True, "top_logprobs": top_logprobs, "cache_prompt": False,
              "chat_template_kwargs": {"enable_thinking": thinking}}
    body = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        {"type": "text", "text": prompt}]}], **params}
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "image": str(image_path), "prompt": prompt,
           "params": params, "server": server_info(url), **(meta or {})}
    t0 = time.time()
    try:
        req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        resp = json.load(urllib.request.urlopen(req))
        choice = resp["choices"][0]
        text = choice["message"]["content"]
        tokens = choice["logprobs"]["content"]
        p_top, p_bottom, idx = answer_probs(tokens)
        rec.update(
            text=text,
            reasoning=choice["message"].get("reasoning_content"),  # separate "thinking" output, if the model has one
            selection=parse_selection(text),
            p_top=p_top,
            p_bottom=p_bottom,
            answer_top_logprobs=tokens[idx]["top_logprobs"] if idx is not None else None,
            finish_reason=choice.get("finish_reason"),
            usage=resp.get("usage"),
            tokens_per_second=resp.get("timings", {}).get("predicted_per_second"),
        )
    except Exception as e:  # log the failure too, then re-raise
        rec["error"] = repr(e)
        raise
    finally:
        rec["seconds"] = round(time.time() - t0, 2)
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec
