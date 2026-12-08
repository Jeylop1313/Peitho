"""
Peitho — Trace Summarizer
=========================
Toma las trazas largas de razonamiento de Peitho (4 SECs por tweet) y genera
un resumen conciso de cada una usando Groq API + Llama 4 Scout.

El resumen es un párrafo fluido de 1-2 oraciones sin headers ni markdown,
diseñado para comparación por BERTScore con trazas humanas.

Checkpointing: guarda progresivamente. Si se interrumpe, al re-ejecutar
retoma desde donde quedó.

Uso:
    Asegúrate de tener un archivo .env en la misma carpeta con:
        GROQ_API_KEY=tu-key

    pip install httpx python-dotenv
    python summarize_traces.py

    Qué se ejecuta lo decides en ACTIVE_MODES (más abajo).
"""

import json
import os
import sys
import time
import httpx
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# CONFIGURACIÓN
# ============================================================
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"

MAX_RETRIES = 5
BASE_DELAY = 2  # seconds, doubles each retry

SEC_NAMES = {
    "relevance": "Relevancia",
    "implication": "Implicaciones",
    "coping": "Potencial de Afrontamiento",
    "normative": "Significancia Normativa",
}

# Cada modo define su archivo de entrada, su salida, las "secciones" que
# se resumen por tweet y de dónde sale cada traza.
MODES = {
    "peitho": {
        "input": "peitho_traces_40.json",
        "output": "peitho_traces_40_summarized.json",
        "secs": ["relevance", "implication", "coping", "normative"],
        "sec_names": SEC_NAMES,
    },
}

# Modos a ejecutar.
ACTIVE_MODES = ["peitho"]

SYSTEM_PROMPT = """Eres un asistente que resume trazas de razonamiento de un agente de análisis de sentimiento.

Tu tarea: dado un texto largo de razonamiento sobre un tweet, produce un RESUMEN CONCISO en español de 1 a 2 oraciones (máximo 40 palabras).

Reglas:
- Máximo 2 oraciones cortas. Sé directo y breve.
- Conserva SOLO la conclusión principal, no el proceso ni los pasos intermedios.
- Escribe un texto plano, sin headers, sin bullets, sin markdown.
- No escribas "El agente concluye que..." ni meta-comentarios. Escribe directamente la conclusión.
- El resumen debe estar en español.
"""


# ============================================================
# EXTRACCIÓN DE TRAZAS POR MODO
# ============================================================
def get_traces(record: dict, mode: str) -> dict:
    """Devuelve {sec_key: texto_de_traza} para un registro según el modo."""
    if mode == "peitho":
        return record["traces"]
    raise ValueError(f"Modo desconocido: {mode}")


def get_predicted_label(record: dict, mode: str) -> str:
    """Peitho guarda predicted_label."""
    return record["predicted_label"]


# ============================================================
# API CALL WITH RETRY
# ============================================================
def call_groq(prompt: str) -> str:
    """Call Groq API with exponential backoff on retryable errors."""
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": 300,
    }

    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = httpx.post(
                GROQ_URL,
                headers=headers,
                json=payload,
                timeout=30.0,
            )
            if resp.status_code == 429 or resp.status_code >= 500:
                raise Exception(f"HTTP {resp.status_code}: {resp.text[:200]}")

            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()

        except Exception as e:
            if attempt < MAX_RETRIES:
                delay = BASE_DELAY * (2 ** attempt)
                print(f"    Retry {attempt + 1}/{MAX_RETRIES}: {e}")
                print(f"    Waiting {delay}s...")
                time.sleep(delay)
            else:
                raise


def build_prompt(sec_key: str, trace: str, comment: str, sec_names: dict) -> str:
    sec_name = sec_names[sec_key]
    sec_line = f"SEC evaluado: {sec_name}\n\n" if sec_name else ""
    return (
        f"Tweet analizado: \"{comment}\"\n\n"
        f"{sec_line}"
        f"Traza de razonamiento completa:\n{trace}\n\n"
        f"Resume el razonamiento anterior en 2-4 oraciones."
    )


# ============================================================
# CHECKPOINT
# ============================================================
def load_checkpoint(path: str) -> dict:
    """Load existing results. Returns {index: result_dict}."""
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        results = json.load(f)
    return {r["index"]: r for r in results}


def save_checkpoint(path: str, results_map: dict):
    """Save all results sorted by index."""
    results = sorted(results_map.values(), key=lambda r: r["index"])
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


# ============================================================
# MAIN
# ============================================================
def run_mode(mode: str):
    cfg = MODES[mode]
    input_file, output_file = cfg["input"], cfg["output"]
    secs, sec_names = cfg["secs"], cfg["sec_names"]

    print(f"\n##### Modo: {mode}  |  entrada: {input_file}  |  salida: {output_file}")

    with open(input_file, "r", encoding="utf-8") as f:
        tweets = json.load(f)

    checkpoint = load_checkpoint(output_file)
    print(f"Loaded {len(tweets)} tweets. Checkpoint: {len(checkpoint)} already done.")

    for i, tweet in enumerate(tweets):
        idx = tweet["index"]

        # Check if fully summarized already
        if idx in checkpoint:
            existing = checkpoint[idx]
            missing_secs = [s for s in secs if not existing.get("summaries", {}).get(s)]
            if not missing_secs:
                continue
            print(f"[{i+1}/{len(tweets)}] idx={idx} — resuming {len(missing_secs)} missing SECs")
        else:
            missing_secs = secs
            existing = {
                "index": idx,
                "tweet_id": tweet["tweet_id"],
                "comment": tweet["comment"],
                "gold_label": tweet["gold_label"],
                "predicted_label": get_predicted_label(tweet, mode),
                "summaries": {},
            }
            print(f"[{i+1}/{len(tweets)}] idx={idx} — summarizing {len(secs)} SEC(s)")

        traces = get_traces(tweet, mode)
        for sec_key in missing_secs:
            trace = traces[sec_key]
            prompt = build_prompt(sec_key, trace, tweet["comment"], sec_names)

            try:
                summary = call_groq(prompt)
                existing["summaries"][sec_key] = summary
                print(f"  ✓ {sec_key}: {len(summary)} chars")
            except Exception as e:
                print(f"  ✗ {sec_key}: FAILED after {MAX_RETRIES} retries — {e}")
                existing["summaries"][sec_key] = ""

            # Small delay to avoid rate limits
            time.sleep(0.5)

        checkpoint[idx] = existing
        save_checkpoint(output_file, checkpoint)

    # Final verification
    total_secs = len(tweets) * len(secs)
    done = sum(
        1 for r in checkpoint.values()
        for s in secs
        if r.get("summaries", {}).get(s)
    )
    empty = total_secs - done

    print(f"\n=== DONE ===")
    print(f"Tweets: {len(checkpoint)}/{len(tweets)}")
    print(f"SECs summarized: {done}/{total_secs}")
    if empty:
        print(f"SECs vacíos: {empty} — re-ejecuta el script para reintentar")
    else:
        print("Todo completo ✓")
    print(f"Output: {output_file}")


def main():
    if not GROQ_API_KEY:
        print("ERROR: Set GROQ_API_KEY environment variable.")
        return

    if not ACTIVE_MODES:
        print("ACTIVE_MODES está vacío: no hay nada que ejecutar.")
        return

    for mode in ACTIVE_MODES:
        if mode not in MODES:
            print(f"ERROR: modo '{mode}' no válido en ACTIVE_MODES. Usa: {', '.join(MODES)}")
            return

    for mode in ACTIVE_MODES:
        run_mode(mode)


if __name__ == "__main__":
    main()
