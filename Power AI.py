#!/usr/bin/env python3
"""
Power - one AI that combines Claude, ChatGPT, Gemini, DeepSeek, Grok,
Mistral, OpenRouter, Groq, Together, Fireworks, Perplexity, Cohere,
Cerebras, SambaNova, DeepInfra and custom OpenAI-compatible providers.

HOW TO USE
  Double-click this file (or run:  python "Power AI.py").
  Your web browser opens with the Power chat page.
  Click "API keys" and paste the keys you have. Nothing needs installing.

LEVELS OF THINKING
  1 quick     One model answers.
  2 balanced  All available models answer, then a judge merges them. (default)
  3 deep      Models think harder, review each other, then merge.
  4 max       Same as deep with the biggest thinking budgets.

You can also set keys as environment variables instead:
  ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, DEEPSEEK_API_KEY,
  XAI_API_KEY, MISTRAL_API_KEY, OPENROUTER_API_KEY, GROQ_API_KEY,
  TOGETHER_API_KEY, FIREWORKS_API_KEY, PERPLEXITY_API_KEY, COHERE_API_KEY,
  CEREBRAS_API_KEY, SAMBANOVA_API_KEY, DEEPINFRA_API_KEY,
  CUSTOM_OPENAI_API_KEY
Model names can be overridden with: CLAUDE_MODEL, OPENAI_MODEL, GEMINI_MODEL,
DEEPSEEK_MODEL, DEEPSEEK_REASONER_MODEL, OPENAI_REASONING_MODEL, GROK_MODEL,
MISTRAL_MODEL, OPENROUTER_MODEL.
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor

import json as _json
import urllib.error
import urllib.parse
import urllib.request


class _Resp:
    def __init__(self, status, data):
        self.status_code = status
        self._data = data

    def json(self):
        return _json.loads(self._data)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}: {self._data[:300]}")


class requests:  # tiny built-in replacement so nothing needs installing
    @staticmethod
    def post(url, headers=None, params=None, json=None, timeout=60):
        if params:
            url += "?" + urllib.parse.urlencode(params)
        h = {"Content-Type": "application/json", **(headers or {})}
        req = urllib.request.Request(url, data=_json.dumps(json).encode(), headers=h, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return _Resp(r.status, r.read().decode())
        except urllib.error.HTTPError as e:
            return _Resp(e.code, e.read().decode(errors="replace"))

TIMEOUT = 300

MODELS = {
    "ChatGPT": os.getenv("OPENAI_MODEL", "gpt-4o"),
    "Gemini": os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
    "DeepSeek": os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
    "Claude": os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"),
    "Grok": os.getenv("GROK_MODEL", "grok-3"),
    "Mistral": os.getenv("MISTRAL_MODEL", "mistral-large-latest"),
    "OpenRouter": os.getenv("OPENROUTER_MODEL", "openrouter/auto"),
    "Groq": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
    "Together": os.getenv("TOGETHER_MODEL", "meta-llama/Llama-3.3-70B-Instruct-Turbo"),
    "Fireworks": os.getenv("FIREWORKS_MODEL", "accounts/fireworks/models/llama-v3p3-70b-instruct"),
    "Perplexity": os.getenv("PERPLEXITY_MODEL", "sonar"),
    "Cohere": os.getenv("COHERE_MODEL", "command-r-plus"),
    "Cerebras": os.getenv("CEREBRAS_MODEL", "llama3.3-70b"),
    "SambaNova": os.getenv("SAMBANOVA_MODEL", "Meta-Llama-3.3-70B-Instruct"),
    "DeepInfra": os.getenv("DEEPINFRA_MODEL", "meta-llama/Meta-Llama-3.3-70B-Instruct"),
    "Custom": os.getenv("CUSTOM_OPENAI_MODEL", ""),
}
DEEPSEEK_REASONER = os.getenv("DEEPSEEK_REASONER_MODEL", "deepseek-reasoner")
OPENAI_REASONING = os.getenv("OPENAI_REASONING_MODEL")  # optional

# think = thinking-token budget given to each model (0 = normal answer)
LEVELS = {
    1: {"name": "quick",    "ensemble": False, "think": 0,     "review": False},
    2: {"name": "balanced", "ensemble": True,  "think": 0,     "review": False},
    3: {"name": "deep",     "ensemble": True,  "think": 4000,  "review": True},
    4: {"name": "max",      "ensemble": True,  "think": 16000, "review": True},
}
NAME_TO_LEVEL = {v["name"]: k for k, v in LEVELS.items()}

AGENTS = {
    "general": {
        "name": "General",
        "prompt": "Answer directly and accurately. Be clear, practical, and concise.",
    },
    "coder": {
        "name": "Coder",
        "prompt": "Act as a senior software engineer. Prefer correct, maintainable solutions, explain tradeoffs briefly, and include working code when useful.",
    },
    "researcher": {
        "name": "Researcher",
        "prompt": "Act as a careful researcher. Separate facts from assumptions, compare evidence, identify uncertainty, and distinguish uncertain claims.",
    },
    "writer": {
        "name": "Writer",
        "prompt": "Act as a professional editor. Improve structure, clarity, tone, and readability while preserving the user's meaning.",
    },
    "reviewer": {
        "name": "Reviewer",
        "prompt": "Act as a critical reviewer. Find concrete problems, risks, gaps, and incorrect assumptions. Prioritize the highest-impact issues and suggest fixes.",
    },
    "claude": {"name": "Claude-Style", "prompt": "Prioritize nuance, safety, careful reasoning, and well-structured explanations.", "color": "#d97757"},
    "chatgpt": {"name": "ChatGPT-Style", "prompt": "Be versatile, friendly, practical, and concise, with clear examples and actionable steps.", "color": "#10a37f"},
    "gemini": {"name": "Gemini-Style", "prompt": "Use broad multimodal reasoning, synthesize information, and give a polished, well-organized answer.", "color": "#4285f4"},
    "deepseek": {"name": "DeepSeek-Style", "prompt": "Work through technical and mathematical problems systematically, showing the key reasoning and final result.", "color": "#536dfe"},
    "grok": {"name": "Grok-Style", "prompt": "Be direct, candid, and energetic. Prioritize useful insight and avoid unnecessary formality.", "color": "#efefef"},
    "mistral": {"name": "Mistral-Style", "prompt": "Respond efficiently and precisely with a European engineering perspective, minimal fluff, and strong structure.", "color": "#f2a93b"},
    "openrouter": {"name": "OpenRouter-Style", "prompt": "Choose the best synthesis across diverse model perspectives and favor adaptable, model-agnostic reasoning.", "color": "#635bff"},
    "groq": {"name": "Groq-Style", "prompt": "Answer fast, directly, and practically while preserving accuracy and a crisp technical focus.", "color": "#f55036"},
    "together": {"name": "Together-Style", "prompt": "Use open-model thinking: compare alternatives, explain tradeoffs, and provide reproducible guidance.", "color": "#7c3aed"},
    "fireworks": {"name": "Fireworks-Style", "prompt": "Optimize for fast inference, concise implementation detail, and production-oriented solutions.", "color": "#ff6b35"},
    "perplexity": {"name": "Perplexity-Style", "prompt": "Answer with a research-first mindset: cite uncertainty, compare sources conceptually, and separate verified facts.", "color": "#20b8cd"},
    "cohere": {"name": "Cohere-Style", "prompt": "Optimize enterprise use cases for accuracy, grounding, search relevance, and clear operational guidance.", "color": "#d65d2f"},
    "cerebras": {"name": "Cerebras-Style", "prompt": "Favor low-latency, high-throughput reasoning with concise but complete technical answers.", "color": "#ed4b3e"},
    "sambanova": {"name": "SambaNova-Style", "prompt": "Produce efficient enterprise answers with emphasis on reliable deployment and measurable results.", "color": "#6b5ce7"},
    "deepinfra": {"name": "DeepInfra-Style", "prompt": "Focus on flexible open-model deployment, efficient architecture, and practical implementation.", "color": "#2a7de1"},
    "custom": {"name": "Custom-Style", "prompt": "Follow the user's requested style and constraints precisely, adapting to the selected custom model.", "color": "#9ca3af"},
}


# ---------- Individual model callers: fn(prompt, think) -> text ----------

def ask_chatgpt(prompt: str, think: int = 0) -> str:
    body = {"messages": [{"role": "user", "content": prompt}]}
    if think and OPENAI_REASONING:
        body["model"] = OPENAI_REASONING
        body["reasoning_effort"] = "high" if think > 8000 else "medium"
    else:
        body["model"] = MODELS["ChatGPT"]
    r = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
        json=body,
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def ask_gemini(prompt: str, think: int = 0) -> str:
    body = {"contents": [{"parts": [{"text": prompt}]}]}
    if think:
        body["generationConfig"] = {"thinkingConfig": {"thinkingBudget": think}}
    r = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODELS['Gemini']}:generateContent",
        params={"key": os.environ["GEMINI_API_KEY"]},
        json=body,
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    parts = r.json()["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts)


def ask_deepseek(prompt: str, think: int = 0) -> str:
    # OpenAI-compatible API. The "reasoner" model does the extra thinking.
    r = requests.post(
        "https://api.deepseek.com/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}"},
        json={
            "model": DEEPSEEK_REASONER if think else MODELS["DeepSeek"],
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def ask_claude(prompt: str, think: int = 0) -> str:
    body = {
        "model": MODELS["Claude"],
        "max_tokens": 4096 + think,
        "messages": [{"role": "user", "content": prompt}],
    }
    if think:
        body["thinking"] = {"type": "enabled", "budget_tokens": max(think, 1024)}
    r = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": os.environ["ANTHROPIC_API_KEY"],
            "anthropic-version": "2023-06-01",
        },
        json=body,
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return "".join(b["text"] for b in r.json()["content"] if b["type"] == "text")


def ask_openai_compatible(prompt: str, think: int, name: str, url: str,
                          key_env: str, model: str, extra_headers=None) -> str:
    headers = {"Authorization": f"Bearer {os.environ[key_env]}"}
    if extra_headers:
        headers.update(extra_headers)
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }
    r = requests.post(url, headers=headers, json=body, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def ask_grok(prompt: str, think: int = 0) -> str:
    return ask_openai_compatible(
        prompt, think, "Grok", "https://api.x.ai/v1/chat/completions",
        "XAI_API_KEY", MODELS["Grok"])


def ask_mistral(prompt: str, think: int = 0) -> str:
    return ask_openai_compatible(
        prompt, think, "Mistral", "https://api.mistral.ai/v1/chat/completions",
        "MISTRAL_API_KEY", MODELS["Mistral"])


def ask_openrouter(prompt: str, think: int = 0) -> str:
    return ask_openai_compatible(
        prompt, think, "OpenRouter", "https://openrouter.ai/api/v1/chat/completions",
        "OPENROUTER_API_KEY", MODELS["OpenRouter"],
        {"HTTP-Referer": "http://localhost", "X-Title": "Power"})


def ask_groq(prompt: str, think: int = 0) -> str:
    return ask_openai_compatible(prompt, think, "Groq",
        "https://api.groq.com/openai/v1/chat/completions",
        "GROQ_API_KEY", MODELS["Groq"])


def ask_together(prompt: str, think: int = 0) -> str:
    return ask_openai_compatible(prompt, think, "Together",
        "https://api.together.xyz/v1/chat/completions",
        "TOGETHER_API_KEY", MODELS["Together"])


def ask_fireworks(prompt: str, think: int = 0) -> str:
    return ask_openai_compatible(prompt, think, "Fireworks",
        "https://api.fireworks.ai/inference/v1/chat/completions",
        "FIREWORKS_API_KEY", MODELS["Fireworks"])


def ask_perplexity(prompt: str, think: int = 0) -> str:
    return ask_openai_compatible(prompt, think, "Perplexity",
        "https://api.perplexity.ai/chat/completions",
        "PERPLEXITY_API_KEY", MODELS["Perplexity"])


def ask_cohere(prompt: str, think: int = 0) -> str:
    return ask_openai_compatible(prompt, think, "Cohere",
        "https://api.cohere.ai/compatibility/v1/chat/completions",
        "COHERE_API_KEY", MODELS["Cohere"])


def ask_cerebras(prompt: str, think: int = 0) -> str:
    return ask_openai_compatible(prompt, think, "Cerebras",
        "https://api.cerebras.ai/v1/chat/completions",
        "CEREBRAS_API_KEY", MODELS["Cerebras"])


def ask_sambanova(prompt: str, think: int = 0) -> str:
    return ask_openai_compatible(prompt, think, "SambaNova",
        "https://api.sambanova.ai/v1/chat/completions",
        "SAMBANOVA_API_KEY", MODELS["SambaNova"])


def ask_deepinfra(prompt: str, think: int = 0) -> str:
    return ask_openai_compatible(prompt, think, "DeepInfra",
        "https://api.deepinfra.com/v1/openai/chat/completions",
        "DEEPINFRA_API_KEY", MODELS["DeepInfra"])


def ask_custom(prompt: str, think: int = 0) -> str:
    url = os.getenv("CUSTOM_OPENAI_BASE_URL", "").strip()
    if not url:
        url = "https://api.openai.com/v1/chat/completions"
    elif "/chat/completions" not in url:
        url = url.rstrip("/") + "/chat/completions"
    model = MODELS["Custom"]
    if not model:
        raise RuntimeError("Set a model name for the Custom OpenAI-compatible provider")
    return ask_openai_compatible(prompt, think, "Custom", url,
        "CUSTOM_OPENAI_API_KEY", model)


PROVIDERS = {
    "Claude": ("ANTHROPIC_API_KEY", ask_claude),
    "ChatGPT": ("OPENAI_API_KEY", ask_chatgpt),
    "Gemini": ("GEMINI_API_KEY", ask_gemini),
    "DeepSeek": ("DEEPSEEK_API_KEY", ask_deepseek),
    "Grok": ("XAI_API_KEY", ask_grok),
    "Mistral": ("MISTRAL_API_KEY", ask_mistral),
    "OpenRouter": ("OPENROUTER_API_KEY", ask_openrouter),
    "Groq": ("GROQ_API_KEY", ask_groq),
    "Together": ("TOGETHER_API_KEY", ask_together),
    "Fireworks": ("FIREWORKS_API_KEY", ask_fireworks),
    "Perplexity": ("PERPLEXITY_API_KEY", ask_perplexity),
    "Cohere": ("COHERE_API_KEY", ask_cohere),
    "Cerebras": ("CEREBRAS_API_KEY", ask_cerebras),
    "SambaNova": ("SAMBANOVA_API_KEY", ask_sambanova),
    "DeepInfra": ("DEEPINFRA_API_KEY", ask_deepinfra),
    "Custom": ("CUSTOM_OPENAI_API_KEY", ask_custom),
}


def available():
    return {name: fn for name, (key, fn) in PROVIDERS.items() if os.getenv(key)}


def safe_call(name, fn, prompt, think):
    """Call a model. If thinking mode errors out, retry once without it."""
    try:
        return fn(prompt, think)
    except Exception as e:
        if think:
            try:
                return fn(prompt, 0)
            except Exception as e2:
                e = e2
        return f"[{name} failed: {e}]"


def failed(name, text):
    return text.startswith(f"[{name} failed")


def run_all(models, prompts, think):
    """Run every model in parallel. prompts is a dict name -> prompt."""
    def run(name):
        return name, safe_call(name, models[name], prompts[name], think)
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        return dict(pool.map(run, list(models)))


# ---------- Power ----------

def power(question: str, level: int = 2, verbose: bool = True, agent: str = "general") -> str:
    if type(level) is not int or level not in LEVELS:
        level = 2
    cfg = LEVELS[level]
    models = available()
    if not models:
        return ("No API keys found. Set at least one of: OPENAI_API_KEY, GEMINI_API_KEY, "
                "DEEPSEEK_API_KEY, ANTHROPIC_API_KEY, XAI_API_KEY, MISTRAL_API_KEY, "
                "OPENROUTER_API_KEY, GROQ_API_KEY, TOGETHER_API_KEY, FIREWORKS_API_KEY, "
                "PERPLEXITY_API_KEY, COHERE_API_KEY, CEREBRAS_API_KEY, SAMBANOVA_API_KEY, "
                "DEEPINFRA_API_KEY, or CUSTOM_OPENAI_API_KEY.")

    def log(msg):
        if verbose:
            print(f"  ... {msg}", flush=True)

    think = cfg["think"]
    first_name = next(iter(models))  # Claude if available, else the next one
    role = AGENTS.get(agent, AGENTS["general"])
    agent_question = f"{role['prompt']}\n\nUser request:\n{question}"

    # Level 1: just one model.
    if not cfg["ensemble"]:
        log(f"{first_name} is answering")
        return safe_call(first_name, models[first_name], agent_question, 0)

    # Round 1: everyone answers independently.
    prompt = agent_question
    if think:
        prompt = ("Think carefully and check your reasoning before answering.\n\n"
                  + agent_question)
    log(f"{len(models)} models are answering: {', '.join(models)}")
    answers = run_all(models, {n: prompt for n in models}, think)
    good = {n: a for n, a in answers.items() if not failed(n, a)}
    if not good:
        return "Every model failed:\n\n" + "\n".join(answers.values())
    if len(good) == 1:
        return next(iter(good.values()))

    # Round 2 (deep/max): each model reviews the others' answers and revises.
    if cfg["review"]:
        log("models are reviewing each other's answers")
        review_prompts = {}
        for n in good:
            others = "\n\n".join(f"### {m}\n{a}" for m, a in good.items() if m != n)
            review_prompts[n] = (
                f"Agent role:\n{role['prompt']}\n\n"
                f"Question:\n{question}\n\n"
                f"Your earlier answer:\n{good[n]}\n\n"
                f"Answers from other AI models:\n{others}\n\n"
                "Look for mistakes, gaps and disagreements in ALL of the answers, "
                "including yours. Decide who is right and why. Then write your "
                "improved final answer."
            )
        revised = run_all({n: models[n] for n in good}, review_prompts, think)
        good = {n: (revised[n] if not failed(n, revised[n]) else good[n]) for n in good}

    # Final step: a judge merges everything into one answer.
    judge = "Claude" if "Claude" in models else first_name
    log(f"{judge} is writing the final answer")
    combined = "\n\n".join(f"### Answer from {n}\n{a}" for n, a in good.items())
    judge_prompt = (
        "You are the final judge of a system called Power. Several AI models answered "
        "the same question. Combine their best points into ONE clear, accurate answer. "
        "Resolve disagreements by reasoning carefully, drop mistakes, and don't mention "
        "the individual models unless they disagree on something important.\n\n"
        f"Agent role:\n{role['prompt']}\n\n"
        f"Question:\n{question}\n\n{combined}\n\nFinal answer:"
    )
    result = safe_call(judge, models[judge], judge_prompt, think)
    if failed(judge, result):
        return f"{result}\n\nRaw answers:\n\n{combined}"
    return result



# ---------- Web app (opens in your browser) ----------

import json
import secrets
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEY_NAMES = [
    "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "DEEPSEEK_API_KEY",
    "XAI_API_KEY", "MISTRAL_API_KEY", "OPENROUTER_API_KEY",
    "GROQ_API_KEY", "TOGETHER_API_KEY", "FIREWORKS_API_KEY", "PERPLEXITY_API_KEY",
    "COHERE_API_KEY", "CEREBRAS_API_KEY", "SAMBANOVA_API_KEY", "DEEPINFRA_API_KEY",
    "CUSTOM_OPENAI_API_KEY",
]
KEY_FILE = os.path.join(os.path.expanduser("~"), ".power_keys.json")
TOKEN = secrets.token_urlsafe(24)

LEVEL_INFO = {
    1: "One model answers. Fastest and cheapest.",
    2: "All available models answer, then a judge merges them.",
    3: "Models think harder, review each other, then merge.",
    4: "Same as deep with the biggest thinking budgets.",
}

MODEL_ENV_NAMES = {
    "Claude": "CLAUDE_MODEL",
    "ChatGPT": "OPENAI_MODEL",
    "Gemini": "GEMINI_MODEL",
    "DeepSeek": "DEEPSEEK_MODEL",
    "Grok": "GROK_MODEL",
    "Mistral": "MISTRAL_MODEL",
    "OpenRouter": "OPENROUTER_MODEL",
    "Groq": "GROQ_MODEL",
    "Together": "TOGETHER_MODEL",
    "Fireworks": "FIREWORKS_MODEL",
    "Perplexity": "PERPLEXITY_MODEL",
    "Cohere": "COHERE_MODEL",
    "Cerebras": "CEREBRAS_MODEL",
    "SambaNova": "SAMBANOVA_MODEL",
    "DeepInfra": "DEEPINFRA_MODEL",
    "Custom": "CUSTOM_OPENAI_MODEL",
}


def load_saved_keys():
    try:
        with open(KEY_FILE) as f:
            data = json.load(f)
    except Exception:
        return
    for k in KEY_NAMES:
        if data.get(k) and not os.environ.get(k):
            os.environ[k] = data[k]
    for name, env_name in MODEL_ENV_NAMES.items():
        if data.get(env_name):
            MODELS[name] = data[env_name]
            os.environ[env_name] = data[env_name]
    if data.get("CUSTOM_OPENAI_BASE_URL"):
        os.environ["CUSTOM_OPENAI_BASE_URL"] = data["CUSTOM_OPENAI_BASE_URL"]


def save_keys(new_values):
    try:
        with open(KEY_FILE) as f:
            data = json.load(f)
    except Exception:
        data = {}
    data.update(new_values)
    fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f)


def status():
    return {
        "models": list(available()),
        "keys": {k: bool(os.environ.get(k)) for k in KEY_NAMES},
        "levels": [{"id": k, "name": v["name"], "desc": LEVEL_INFO[k]} for k, v in LEVELS.items()],
        "model_names": {name: MODELS[name] for name in MODELS},
        "model_env_names": MODEL_ENV_NAMES,
        "agents": [{"id": k, "name": v["name"], "color": v.get("color", "#8b7cff")} for k, v in AGENTS.items()],
        "custom_base_url": os.getenv("CUSTOM_OPENAI_BASE_URL", ""),
    }


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Power</title>
<link rel="icon" type="image/svg+xml" href="/icon.svg">
<link rel="manifest" href="/manifest.webmanifest">
<meta name="theme-color" content="#090b12">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-capable" content="yes">
<style>
 :root{--bg:#090b12;--panel:rgba(35,39,52,.64);--line:rgba(255,255,255,.13);--text:#f5f7ff;--mute:#aeb5c8;--accent:#8b7cff;--accent-text:#fff;--glass-highlight:rgba(255,255,255,.22)}
@media (prefers-color-scheme:light){:root{--bg:#eef1fa;--panel:rgba(255,255,255,.58);--line:rgba(82,96,133,.16);--text:#171923;--mute:#697188;--accent:#6556e8;--accent-text:#fff;--glass-highlight:rgba(255,255,255,.82)}}
*{box-sizing:border-box}
body{margin:0;background:
radial-gradient(circle at 12% 8%,rgba(126,105,255,.30),transparent 28%),
radial-gradient(circle at 88% 18%,rgba(57,174,255,.18),transparent 24%),
radial-gradient(circle at 70% 88%,rgba(236,91,194,.14),transparent 28%),var(--bg);color:var(--text);font:16px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;height:100vh;display:flex;flex-direction:column;overflow:hidden}
body::before,body::after{content:"";position:fixed;z-index:-1;border-radius:999px;filter:blur(28px);opacity:.55;pointer-events:none;animation:float 12s ease-in-out infinite alternate}
body::before{width:280px;height:280px;left:-90px;bottom:-100px;background:linear-gradient(135deg,#7667ff,#2fc6ff)}
body::after{width:220px;height:220px;right:-70px;top:35%;background:linear-gradient(135deg,#ff75b8,#826cff);animation-delay:-5s}
@keyframes float{to{transform:translate3d(24px,-18px,0) scale(1.08)}}
@media (prefers-reduced-motion:reduce){body::before,body::after{animation:none}}
header{display:flex;align-items:center;gap:12px;padding:14px 20px;border-bottom:1px solid var(--line);background:rgba(18,21,31,.28);backdrop-filter:blur(24px) saturate(145%);-webkit-backdrop-filter:blur(24px) saturate(145%);position:relative;z-index:2;flex-wrap:wrap}
h1{font-size:20px;margin:0;letter-spacing:.5px}
.brand-icon{width:36px;height:36px;border-radius:11px;box-shadow:0 6px 18px rgba(0,0,0,.24),inset 0 1px 0 rgba(255,255,255,.32)}
.chips{display:flex;gap:6px;flex-wrap:wrap;flex:1}
.chip{font-size:12px;padding:4px 10px;border-radius:999px;border:1px solid var(--line);background:rgba(255,255,255,.035);color:var(--mute);box-shadow:inset 0 1px 0 var(--glass-highlight)}
.chip.on{color:var(--text);border-color:var(--provider,rgba(139,124,255,.55));background:color-mix(in srgb,var(--provider,rgba(139,124,255,.16)) 16%,transparent);box-shadow:0 4px 14px rgba(101,86,232,.14),inset 0 1px 0 var(--glass-highlight)}
button{font:inherit;cursor:pointer}
.ghost{background:rgba(255,255,255,.055);color:var(--text);border:1px solid var(--line);border-radius:12px;padding:7px 12px;box-shadow:inset 0 1px 0 var(--glass-highlight),0 8px 22px rgba(0,0,0,.08);backdrop-filter:blur(16px)}
.ghost:hover{background:rgba(255,255,255,.10)}
.levels{display:flex;gap:8px;padding:12px 20px;border-bottom:1px solid var(--line);background:rgba(18,21,31,.14);backdrop-filter:blur(18px) saturate(135%);flex-wrap:wrap;align-items:center}
.lv{background:rgba(255,255,255,.055);color:var(--text);border:1px solid var(--line);border-radius:12px;padding:7px 14px;box-shadow:inset 0 1px 0 var(--glass-highlight);backdrop-filter:blur(14px)}
.lv:hover{background:rgba(255,255,255,.10)}
.lv.sel{background:linear-gradient(135deg,rgba(139,124,255,.92),rgba(94,91,224,.88));border-color:rgba(255,255,255,.24);color:var(--accent-text);box-shadow:0 8px 24px rgba(101,86,232,.28),inset 0 1px 0 rgba(255,255,255,.38)}
#desc{color:var(--mute);font-size:14px;margin-left:6px}
.agent-select{margin-left:auto;background:rgba(255,255,255,.055);color:var(--text);border:1px solid var(--line);border-radius:12px;padding:7px 10px;font:inherit;box-shadow:inset 0 1px 0 var(--glass-highlight);backdrop-filter:blur(14px)}
#workspace{display:flex;flex:1;min-height:0}
#sidebar{width:260px;flex:0 0 260px;padding:16px 12px;border-right:1px solid var(--line);background:rgba(18,21,31,.20);backdrop-filter:blur(22px) saturate(135%);display:flex;flex-direction:column;gap:12px}
.sidebar-top{display:flex;align-items:center;justify-content:space-between;padding:0 4px}
.sidebar-top h2{margin:0;font-size:14px;letter-spacing:.04em;color:var(--mute);text-transform:uppercase}
.sidebar-top .ghost{padding:5px 10px}
#chat-list{display:flex;flex-direction:column;gap:5px;overflow:auto}
.chat-item{width:100%;text-align:left;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;background:transparent;color:var(--mute);border:1px solid transparent;border-radius:11px;padding:9px 10px;font:inherit;cursor:pointer}
.chat-item:hover{background:rgba(255,255,255,.055);color:var(--text)}
.chat-item.active{color:var(--text);background:rgba(139,124,255,.15);border-color:rgba(139,124,255,.25);box-shadow:inset 0 1px 0 rgba(255,255,255,.12)}
#chat-panel{display:flex;flex:1;min-width:0;min-height:0;flex-direction:column}
#log{flex:1;min-height:0;overflow:auto;padding:20px;display:flex;flex-direction:column;gap:14px}
.msg{max-width:820px;padding:12px 16px;border-radius:18px;white-space:pre-wrap;word-wrap:break-word;border:1px solid var(--line);background:var(--panel);backdrop-filter:blur(22px) saturate(145%);-webkit-backdrop-filter:blur(22px) saturate(145%);box-shadow:0 12px 32px rgba(0,0,0,.12),inset 0 1px 0 var(--glass-highlight)}
.me{align-self:flex-end;background:linear-gradient(135deg,rgba(139,124,255,.88),rgba(92,82,210,.88));border-color:rgba(255,255,255,.22);color:var(--accent-text);box-shadow:0 10px 28px rgba(101,86,232,.24),inset 0 1px 0 rgba(255,255,255,.34)}
.wait{color:var(--mute)}
.empty{margin:auto;color:var(--mute);text-align:center}
form{display:flex;gap:10px;padding:14px 20px;border-top:1px solid var(--line);background:rgba(18,21,31,.20);backdrop-filter:blur(24px) saturate(145%)}
textarea{flex:1;resize:none;height:56px;background:rgba(255,255,255,.07);color:var(--text);border:1px solid var(--line);border-radius:16px;padding:10px 12px;font:inherit;box-shadow:inset 0 1px 3px rgba(0,0,0,.12),inset 0 1px 0 var(--glass-highlight);backdrop-filter:blur(18px)}
textarea:focus{outline:none;border-color:rgba(139,124,255,.65);box-shadow:0 0 0 3px rgba(139,124,255,.12),inset 0 1px 0 var(--glass-highlight)}
#send{background:linear-gradient(135deg,rgba(139,124,255,.95),rgba(94,91,224,.92));color:var(--accent-text);border:1px solid rgba(255,255,255,.20);border-radius:14px;padding:0 22px;box-shadow:0 10px 24px rgba(101,86,232,.24),inset 0 1px 0 rgba(255,255,255,.38)}
#send:disabled{opacity:.5;cursor:wait}
@media(max-width:700px){#sidebar{width:190px;flex-basis:190px;padding:12px 8px}#log{padding:14px}form{padding:10px 12px}}
@media(max-width:480px){#sidebar{width:144px;flex-basis:144px}header{padding:10px 12px}.levels{padding:10px 12px;gap:6px}.agent-select{margin-left:0}}
dialog{background:rgba(28,31,43,.82);color:var(--text);border:1px solid var(--line);border-radius:22px;padding:22px;max-width:440px;width:92%;max-height:88vh;overflow:auto;backdrop-filter:blur(34px) saturate(155%);-webkit-backdrop-filter:blur(34px) saturate(155%);box-shadow:0 24px 80px rgba(0,0,0,.38),inset 0 1px 0 var(--glass-highlight)}
@media (prefers-color-scheme:light){dialog{background:rgba(255,255,255,.78)}}
dialog::backdrop{background:rgba(6,8,16,.38);backdrop-filter:blur(10px)}
dialog h2{margin:0 0 4px;font-size:18px}
dialog p{margin:0 0 14px;color:var(--mute);font-size:14px}
label{display:block;font-size:13px;color:var(--mute);margin:10px 0 4px}
input[type=password],input[type=text]{width:100%;padding:8px 10px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--text);font:inherit}
.row{display:flex;gap:10px;justify-content:flex-end;margin-top:18px;align-items:center}
.row .rem{margin-right:auto;font-size:13px;color:var(--mute);display:flex;gap:6px;align-items:center}
</style></head><body>
<header>
  <img class="brand-icon" src="/icon.svg" alt="">
  <h1>Power</h1>
  <div class="chips" id="chips"></div>
  <button class="ghost" id="open-keys">API keys</button>
</header>
<div class="levels" id="levels"></div>
<div id="workspace">
  <aside id="sidebar" aria-label="Chats">
    <div class="sidebar-top"><h2>Chats</h2><button class="ghost" id="new-chat" type="button">＋ New</button></div>
    <nav id="chat-list" aria-label="Chat history"></nav>
  </aside>
  <section id="chat-panel" aria-label="Conversation">
    <div id="log"></div>
    <form id="form">
      <textarea id="q" placeholder="Ask Power something... (Enter to send, Shift+Enter for a new line)"></textarea>
      <button id="send" type="submit">Send</button>
    </form>
  </section>
</div>
<dialog id="dlg">
  <h2>API keys</h2>
  <p>Add the ones you have. Keys are sent only to this program on your computer, then straight to each AI company.</p>
  <label>Claude (Anthropic)</label><input type="password" id="k_ANTHROPIC_API_KEY" autocomplete="off">
  <label>Claude model</label><input type="text" id="m_Claude" autocomplete="off">
  <label>ChatGPT (OpenAI)</label><input type="password" id="k_OPENAI_API_KEY" autocomplete="off">
  <label>ChatGPT model</label><input type="text" id="m_ChatGPT" autocomplete="off">
  <label>Gemini (Google)</label><input type="password" id="k_GEMINI_API_KEY" autocomplete="off">
  <label>Gemini model</label><input type="text" id="m_Gemini" autocomplete="off">
  <label>DeepSeek</label><input type="password" id="k_DEEPSEEK_API_KEY" autocomplete="off">
  <label>DeepSeek model</label><input type="text" id="m_DeepSeek" autocomplete="off">
  <label>Grok (xAI)</label><input type="password" id="k_XAI_API_KEY" autocomplete="off">
  <label>Grok model</label><input type="text" id="m_Grok" autocomplete="off">
  <label>Mistral</label><input type="password" id="k_MISTRAL_API_KEY" autocomplete="off">
  <label>Mistral model</label><input type="text" id="m_Mistral" autocomplete="off">
  <label>OpenRouter</label><input type="password" id="k_OPENROUTER_API_KEY" autocomplete="off">
  <label>OpenRouter model</label><input type="text" id="m_OpenRouter" autocomplete="off">
  <label>Groq</label><input type="password" id="k_GROQ_API_KEY" autocomplete="off">
  <label>Groq model</label><input type="text" id="m_Groq" autocomplete="off">
  <label>Together</label><input type="password" id="k_TOGETHER_API_KEY" autocomplete="off">
  <label>Together model</label><input type="text" id="m_Together" autocomplete="off">
  <label>Fireworks</label><input type="password" id="k_FIREWORKS_API_KEY" autocomplete="off">
  <label>Fireworks model</label><input type="text" id="m_Fireworks" autocomplete="off">
  <label>Perplexity</label><input type="password" id="k_PERPLEXITY_API_KEY" autocomplete="off">
  <label>Perplexity model</label><input type="text" id="m_Perplexity" autocomplete="off">
  <label>Cohere</label><input type="password" id="k_COHERE_API_KEY" autocomplete="off">
  <label>Cohere model</label><input type="text" id="m_Cohere" autocomplete="off">
  <label>Cerebras</label><input type="password" id="k_CEREBRAS_API_KEY" autocomplete="off">
  <label>Cerebras model</label><input type="text" id="m_Cerebras" autocomplete="off">
  <label>SambaNova</label><input type="password" id="k_SAMBANOVA_API_KEY" autocomplete="off">
  <label>SambaNova model</label><input type="text" id="m_SambaNova" autocomplete="off">
  <label>DeepInfra</label><input type="password" id="k_DEEPINFRA_API_KEY" autocomplete="off">
  <label>DeepInfra model</label><input type="text" id="m_DeepInfra" autocomplete="off">
  <label>Custom OpenAI-compatible API</label><input type="password" id="k_CUSTOM_OPENAI_API_KEY" autocomplete="off">
  <label>Custom API base URL</label><input type="text" id="custom_base_url" autocomplete="off" placeholder="https://host/v1">
  <label>Custom model</label><input type="text" id="m_Custom" autocomplete="off">
  <div class="row">
    <label class="rem"><input type="checkbox" id="remember"> Remember on this computer</label>
    <button class="ghost" id="cancel" type="button">Cancel</button>
    <button class="lv sel" id="save" type="button">Save</button>
  </div>
</dialog>
<script>
const TOKEN="__TOKEN__";
let level=2, info=null, agent="general", activeChatId=1, nextChatId=2;
const chats=[{id:1,title:"Chat 1",messages:[],busy:false}];
const $=id=>document.getElementById(id);
async function api(path, body){
  const r=await fetch(path,{method:body?"POST":"GET",headers:{"X-Power-Token":TOKEN,"Content-Type":"application/json"},body:body?JSON.stringify(body):undefined});
  const data=await r.json();
  if(!r.ok)throw new Error(data.error||`Request failed (${r.status})`);
  return data;
}
const NAMES={
ANTHROPIC_API_KEY:"Claude",OPENAI_API_KEY:"ChatGPT",GEMINI_API_KEY:"Gemini",
DEEPSEEK_API_KEY:"DeepSeek",XAI_API_KEY:"Grok",MISTRAL_API_KEY:"Mistral",
OPENROUTER_API_KEY:"OpenRouter",GROQ_API_KEY:"Groq",TOGETHER_API_KEY:"Together",
FIREWORKS_API_KEY:"Fireworks",PERPLEXITY_API_KEY:"Perplexity",COHERE_API_KEY:"Cohere",
CEREBRAS_API_KEY:"Cerebras",SAMBANOVA_API_KEY:"SambaNova",DEEPINFRA_API_KEY:"DeepInfra",
CUSTOM_OPENAI_API_KEY:"Custom"
};
const PROVIDER_COLORS={
Claude:"#d97757",ChatGPT:"#10a37f",Gemini:"#4285f4",DeepSeek:"#536dfe",
Grok:"#efefef",Mistral:"#f2a93b",OpenRouter:"#635bff",Groq:"#f55036",
Together:"#7c3aed",Fireworks:"#ff6b35",Perplexity:"#20b8cd",Cohere:"#d65d2f",
Cerebras:"#ed4b3e",SambaNova:"#6b5ce7",DeepInfra:"#2a7de1",Custom:"#9ca3af"
};
function render(){
  $("chips").innerHTML="";
  for(const k in NAMES){
    const c=document.createElement("span");
    c.className="chip"+(info.keys[k]?" on":"");
    c.style.setProperty("--provider",PROVIDER_COLORS[NAMES[k]]);
    c.textContent=NAMES[k]+(info.keys[k]?" ✓":"");
    $("chips").appendChild(c);
  }
  $("levels").innerHTML="";
  info.levels.forEach(l=>{
    const b=document.createElement("button");
    b.className="lv"+(l.id===level?" sel":"");
    b.textContent=l.id+" · "+l.name;
    b.onclick=()=>{level=l.id;render();};
    $("levels").appendChild(b);
  });
  const d=document.createElement("span");d.id="desc";
  d.textContent=info.levels.find(l=>l.id===level).desc;
  $("levels").appendChild(d);
  const s=document.createElement("select");
  s.className="agent-select";
  s.setAttribute("aria-label","Agent");
  for(const a of info.agents){
    const o=document.createElement("option");
    o.value=a.id;o.textContent=a.name+" agent";o.selected=a.id===agent;
    s.appendChild(o);
  }
  s.onchange=()=>{agent=s.value;const selected=info.agents.find(a=>a.id===agent);if(selected)s.style.borderColor=selected.color;};
  const selected=info.agents.find(a=>a.id===agent);if(selected)s.style.borderColor=selected.color;
  $("levels").appendChild(s);
  renderChatList();
  renderMessages();
}
async function refresh(){info=await api("/status");render();}
function activeChat(){return chats.find(chat=>chat.id===activeChatId);}
function renderChatList(){
  const list=$("chat-list");
  list.innerHTML="";
  for(const chat of chats){
    const b=document.createElement("button");
    b.type="button";
    b.className="chat-item"+(chat.id===activeChatId?" active":"");
    b.textContent=chat.title;
    b.title=chat.title;
    b.setAttribute("aria-current",chat.id===activeChatId?"page":"false");
    b.onclick=()=>switchChat(chat.id);
    list.appendChild(b);
  }
}
function appendMessage(text,cls){
  const m=document.createElement("div");m.className="msg "+cls;m.textContent=text;
  $("log").appendChild(m);$("log").scrollTop=$("log").scrollHeight;return m;
}
function renderMessages(){
  const chat=activeChat();
  const log=$("log");
  log.innerHTML="";
  if(!chat.messages.length){
    const empty=document.createElement("div");
    empty.className="empty";
    empty.innerHTML="Ask anything. Power asks several AIs and combines their answers.<br>Add your API keys first if you haven't.";
    log.appendChild(empty);
  }else{
    chat.messages.forEach(message=>appendMessage(message.text,message.cls));
  }
  $("send").disabled=chat.busy;
}
function switchChat(id){
  if(!chats.some(chat=>chat.id===id))return;
  activeChatId=id;
  $("q").value="";
  renderChatList();
  renderMessages();
  $("q").focus();
}
function newChat(){
  const id=nextChatId++;
  const chat={id,title:"Chat "+id,messages:[],busy:false};
  chats.unshift(chat);
  activeChatId=chat.id;
  $("q").value="";
  renderChatList();
  renderMessages();
  $("q").focus();
}
async function ask(){
  const q=$("q").value.trim();
  const chat=activeChat();
  if(!q||chat.busy) return;
  chat.busy=true;
  $("q").value="";
  chat.messages.push({text:q,cls:"me"});
  const pending={text:"Power is thinking... (higher levels take longer)",cls:"wait"};
  chat.messages.push(pending);
  renderChatList();
  renderMessages();
  try{
    const r=await api("/ask",{question:q,level,agent});
    pending.text=r.answer||r.error||"No answer.";
    pending.cls="msg";
  }catch(e){pending.text="Something went wrong: "+e;pending.cls="msg";}
  chat.busy=false;
  renderChatList();
  if(activeChatId===chat.id){
    renderMessages();
    $("q").focus();
  }
}
$("new-chat").onclick=newChat;
$("form").onsubmit=e=>{e.preventDefault();ask();};
$("q").onkeydown=e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();ask();}};
$("open-keys").onclick=()=>{
  for(const k in NAMES){const i=$("k_"+k);i.value="";i.placeholder=info.keys[k]?"saved (leave blank to keep)":"paste key here";}
  for(const name in info.model_names){const i=$("m_"+name);if(i)i.value=info.model_names[name];}
  $("custom_base_url").value=info.custom_base_url||"";
  $("dlg").showModal();
};
$("cancel").onclick=()=>$("dlg").close();
$("save").onclick=async()=>{
  try{
    const keys={};for(const k in NAMES){keys[k]=$("k_"+k).value;}
    const models={};for(const name in info.model_names){const i=$("m_"+name);if(i)models[name]=i.value.trim();}
    const customBaseUrl=$("custom_base_url").value.trim();
    info=await api("/keys",{keys,models,customBaseUrl,remember:$("remember").checked});
    $("dlg").close();render();
  }catch(e){alert("Could not save API settings: "+e.message);}
};
refresh().then(()=>{if(!info.models.length)$("open-keys").click();});
if("serviceWorker" in navigator){navigator.serviceWorker.register("/sw.js").catch(e=>console.error("Service worker registration failed:",e));}
$("q").focus();
</script></body></html>
"""

APP_ICON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "power-icon-tech.svg")
APP_ICON_PNG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "power-icon-tech.png")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        if ctype.startswith(("text/", "application/json", "application/manifest+json")):
            ctype += "; charset=utf-8"
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _host_ok(self):
        return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

    def _authed(self):
        return self._host_ok() and secrets.compare_digest(
            self.headers.get("X-Power-Token", ""), TOKEN)

    def do_GET(self):
        if not self._host_ok():
            return self._send(403, "{}")
        if self.path == "/":
            return self._send(200, PAGE.replace("__TOKEN__", TOKEN), "text/html")
        if self.path == "/icon.svg":
            with open(APP_ICON_PATH, "rb") as icon:
                return self._send(200, icon.read(), "image/svg+xml")
        if self.path == "/power-icon-tech.png":
            with open(APP_ICON_PNG_PATH, "rb") as icon:
                return self._send(200, icon.read(), "image/png")
        if self.path == "/manifest.webmanifest":
            manifest = {
                "name": "Power",
                "short_name": "Power",
                "description": "Multiple AI models, one clear answer.",
                "start_url": "/",
                "scope": "/",
                "display": "standalone",
                "background_color": "#090b12",
                "theme_color": "#090b12",
                "icons": [
                    {"src": "/power-icon-tech.png", "sizes": "1024x1024", "type": "image/png", "purpose": "any maskable"}
                ]
            }
            return self._send(200, json.dumps(manifest), "application/manifest+json")
        if self.path == "/sw.js":
            sw = """
self.addEventListener("install", event => event.waitUntil(self.skipWaiting()));
self.addEventListener("activate", event => event.waitUntil(self.clients.claim()));
self.addEventListener("fetch", event => {
  if (event.request.mode === "navigate") {
    event.respondWith(fetch(event.request).catch(() =>
      new Response("Power is offline. Reconnect and reload to continue.", {
        status: 503,
        headers: {"Content-Type": "text/plain; charset=utf-8"}
      })
    ));
  }
});
"""
            return self._send(200, sw, "text/javascript")
        if self.path == "/status" and self._authed():
            return self._send(200, json.dumps(status()))
        self._send(404, "{}")

    def do_POST(self):
        if not self._authed():
            return self._send(403, "{}")
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length < 0 or length > 1_048_576:
                return self._send(413, json.dumps({"error": "Request is too large"}))
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                return self._send(400, json.dumps({"error": "Request must be a JSON object"}))
        except Exception:
            return self._send(400, json.dumps({"error": "Bad request"}))

        if self.path == "/keys":
            keys = body.get("keys") or {}
            models = body.get("models") or {}
            if not isinstance(keys, dict) or not isinstance(models, dict):
                return self._send(400, json.dumps({"error": "Keys and models must be objects"}))
            new = {}
            for k in KEY_NAMES:
                v = keys.get(k)
                if isinstance(v, str) and v.strip():
                    os.environ[k] = v.strip()
                    new[k] = v.strip()
            custom_base_url = body.get("customBaseUrl")
            if isinstance(custom_base_url, str) and custom_base_url.strip():
                custom_base_url = custom_base_url.strip()
                os.environ["CUSTOM_OPENAI_BASE_URL"] = custom_base_url
                new["CUSTOM_OPENAI_BASE_URL"] = custom_base_url
            for name, model in models.items():
                if name in MODELS and isinstance(model, str) and model.strip():
                    model = model.strip()
                    MODELS[name] = model
                    os.environ[MODEL_ENV_NAMES[name]] = model
                    new[MODEL_ENV_NAMES[name]] = model
            if body.get("remember") and new:
                try:
                    save_keys(new)
                except OSError as error:
                    return self._send(500, json.dumps({
                        "error": f"Keys are active for this run but could not be saved: {error}"
                    }))
            return self._send(200, json.dumps(status()))

        if self.path == "/ask":
            question = str(body.get("question", "")).strip()
            level = body.get("level", 2)
            agent = str(body.get("agent", "general"))
            if type(level) is not int or level not in LEVELS:
                level = 2
            if agent not in AGENTS:
                agent = "general"
            if not question:
                return self._send(200, json.dumps({"error": "Type a question first."}))
            try:
                answer = power(question, level, verbose=False, agent=agent)
            except Exception as e:
                return self._send(200, json.dumps({"error": f"Power hit an error: {e}"}))
            return self._send(200, json.dumps({"answer": answer}))

        self._send(404, "{}")


def main():
    load_saved_keys()
    server = None
    for port in range(8765, 8785):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    if server is None:
        print("Could not find a free port. Close other programs and try again.")
        return
    url = f"http://127.0.0.1:{port}/"
    print(f"Power is running at {url}", flush=True)
    if not os.getenv("POWER_NO_BROWSER"):
        print("Your browser should open by itself. Close this window (or press Ctrl+C) to stop Power.", flush=True)
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
