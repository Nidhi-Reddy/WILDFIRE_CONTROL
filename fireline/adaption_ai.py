"""Adaption AI integration (organiser-mandated platform, https://docs.adaptionlabs.ai).

What Adaption is used for in Fireline (its documented capabilities are TEXT / language-model data tools):
  1. Adaptive Data: the briefing dataset built by scripts/build_briefing_dataset.py (incident facts from the simulator
     -> reference situation report) is uploaded, adapted/augmented and evaluated by Adaption
     (scripts/adaption_pipeline.py). Held-out incidents are never uploaded.
  2. Chat completions: the dashboard asks an Adaption-served model to write the incident briefing and to translate
     simulated alerts into Tamil, Kannada and Malayalam. Every output is checked by briefing.check_grounding; text
     with a number not present in the simulation facts is rejected and the deterministic template is shown instead.
  3. Fallback: without the `adaption` package, an ADAPTION_API_KEY or network access, everything falls back to the
     offline templates and says so. The simulation, forecast, optimiser and metrics NEVER depend on Adaption.

The key is read from the ADAPTION_API_KEY environment variable or a git-ignored `.env`; it is never stored or printed.
"""
from __future__ import annotations
import os
import time
from pathlib import Path

from fireline.briefing import check_grounding, facts_to_prompt, template_briefing, alert_text

ROOT = Path(__file__).resolve().parents[1]
LANGS = {"en": "English", "ta": "Tamil", "kn": "Kannada", "ml": "Malayalam", "hi": "Hindi"}
SYSTEM = ("You are a wildfire incident briefing assistant. Rephrase the provided facts into a short, clear briefing. "
          "Use ONLY numbers that appear in the facts, copied exactly. Do not invent numbers, places, units or advice "
          "that is not in the facts. Plain text, at most 140 words.")


def read_key() -> str | None:
    key = os.environ.get("ADAPTION_API_KEY", "").strip()
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith("ADAPTION_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    return key or None


def get_client():
    """Adaption client, or (None, reason) when unavailable."""
    key = read_key()
    if not key:
        return None, "ADAPTION_API_KEY not set"
    try:
        from adaption import Adaption
    except ImportError:
        return None, "python package 'adaption' not installed"
    try:
        return Adaption(api_key=key, timeout=60, max_retries=1), "ok"
    except Exception as e:  # never echo the key
        return None, f"client error: {type(e).__name__}"


def default_model(client) -> str:
    m = os.environ.get("ADAPTION_MODEL")
    if m:
        return m
    ids = [x.id for x in client.models.list().data] if hasattr(client.models.list(), "data") else []
    return ids[0] if ids else ""


def _chat(client, model, system, user, max_tokens=400):
    r = client.chat.completions.create(model=model, messages=[{"role": "system", "content": system},
                                                              {"role": "user", "content": user}],
                                       temperature=0.2, max_tokens=max_tokens)
    return r.choices[0].message.content.strip()


def generate_briefing(facts: dict, client=None, model=None) -> dict:
    """Returns {text, source, grounding, latency_s, note}. source = 'adaption:<model>' or 'template (offline fallback)'."""
    ref = template_briefing(facts)
    if client is None:
        client, why = get_client()
        if client is None:
            return {"text": ref, "source": "template (offline fallback)", "grounding": check_grounding(ref, facts), "note": why}
    t0 = time.time()
    try:
        model = model or default_model(client)
        text = _chat(client, model, SYSTEM, "FACTS (from the Fireline simulation):\n" + ref +
                     "\n\nRewrite these facts as a briefing for the incident commander: one headline line, then 4-6 short bullet "
                     "points (situation, forecast, weather, resources, priorities, alerts). Plain words, no field names, no markdown "
                     "headings. Keep every number exactly as given.")
    except Exception as e:
        return {"text": ref, "source": "template (offline fallback)", "grounding": check_grounding(ref, facts),
                "note": f"Adaption call failed: {type(e).__name__}"}
    g = check_grounding(text, facts)
    if not g["ok"]:
        return {"text": ref, "source": "template (Adaption output rejected by grounding check)", "grounding": g,
                "rejected_text": text, "latency_s": time.time() - t0, "note": f"unsupported numbers {g['unsupported_numbers']}"}
    return {"text": text, "source": f"adaption:{model}", "grounding": g, "latency_s": time.time() - t0, "note": "ok"}


def translate_alert(alert: dict, facts: dict, lang: str, client=None, model=None) -> dict:
    en = alert_text(alert, facts)
    if lang == "en":
        return {"text": en, "source": "template", "lang": "en"}
    if client is None:
        client, why = get_client()
        if client is None:
            return {"text": en, "source": f"English only (offline fallback: {why})", "lang": "en"}
    try:
        model = model or default_model(client)
        out = _chat(client, model, "Translate the emergency alert into " + LANGS[lang] + ". Keep every number and the zone "
                    "identifier exactly as written. Keep '[EXERCISE]'. Output only the translation.", en, max_tokens=300)
    except Exception as e:
        return {"text": en, "source": f"English only (Adaption call failed: {type(e).__name__})", "lang": "en"}
    g = check_grounding(out, {"alert": en})
    if not g["ok"]:
        return {"text": en, "source": "English only (translation rejected: number mismatch)", "lang": "en", "rejected_text": out}
    return {"text": out, "source": f"adaption:{model}", "lang": lang, "english": en}
