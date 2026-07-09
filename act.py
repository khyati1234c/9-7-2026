

"""
Zero-Shot, One-Shot & Few-Shot Learning Activity
Standalone single file — Groq primary, HuggingFace automatic fallback.

WHAT THIS TEACHES:
    Zero-shot  — no examples given, model uses only its training knowledge
    One-shot   — one example given, model learns the pattern from it
    Few-shot   — multiple examples given, model generalizes the pattern
    Creative   — few-shot applied to creative writing tasks

WHY THIS MATTERS FOR RAG:
    Retrieved chunks in a RAG system ARE few-shot examples.
    The model uses retrieved context the same way it uses few-shot examples —
    as in-context demonstrations of what a good answer looks like.
    Better examples → better answers.

INSTALL:
    pip install openai huggingface-hub python-dotenv

GET FREE KEYS:
    Groq → https://console.groq.com
    HF   → https://huggingface.co/settings/tokens
"""
import os
import sys

# ── Dependency Check ─────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    from openai import OpenAI
    from huggingface_hub import InferenceClient
except ImportError as e:
    print(f"❌ Missing: {e.name}")
    print("   Run: pip install openai huggingface-hub python-dotenv")
    sys.exit(1)

# ── Load API Keys ────────────────────────────────────────────────
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
HF_API_KEY   = os.getenv("HF_API_KEY", "")
GROQ_URL     = "https://api.groq.com/openai/v1"

GROQ_MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "mixtral-8x7b-32768",
]

HF_MODELS = [
    "Qwen/Qwen2.5-72B-Instruct:nebius",
    "Qwen/Qwen2.5-32B-Instruct:together",
    "mistralai/Mixtral-8x7B-Instruct-v0.1:together",
]

RATE_LIMIT_SIGNALS = [
    "rate_limit", "rate limit", "429",
    "too many requests", "quota", "exceeded",
]


# ── HuggingFace Fallback ─────────────────────────────────────────
def _generate_hf(prompt: str, temperature: float, max_tokens: int) -> str:
    if not HF_API_KEY:
        return (
            "❌ HF_API_KEY not found — cannot fall back to HuggingFace.\n"
            "   Add to .env: HF_API_KEY=hf_xxxxxxxxxxxxxxxxxxxx"
        )
    last_err = None
    for model in HF_MODELS:
        try:
            provider = model.split(":")[-1] if ":" in model else "auto"
            model_id = model.split(":")[0]
            print(f"  → [HF] Trying: {model}")
            client = InferenceClient(provider=provider, api_key=HF_API_KEY)
            r = client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            print(f"  ✅ [HF] Success with {model}")
            return r.choices[0].message.content
        except Exception as e:
            print(f"  ✗ [HF] {model} failed: {e}")
            last_err = e
    return (
        f"❌ All HuggingFace fallback models failed.\n"
        f"   Last error: {type(last_err).__name__}: {last_err}"
    )


def _is_rate_limit(error: Exception) -> bool:
    return any(s in str(error).lower() for s in RATE_LIMIT_SIGNALS)


# ── Core LLM Call — Groq + Auto Fallback ─────────────────────────
def generate_response(prompt: str, temperature: float = 0.3, max_tokens: int = 512) -> str:
    """
    Tries Groq first. On rate limit or total failure → falls back to HuggingFace.
    """
    if not GROQ_API_KEY:
        print("⚠️  No GROQ_API_KEY — using HuggingFace...")
        return _generate_hf(prompt, temperature, max_tokens)

    client   = OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_URL)
    last_err = None
    hit_rate_limit = False

    for model in GROQ_MODELS:
        try:
            print(f"  → [Groq] Trying: {model}")
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            print(f"  ✅ [Groq] Success with {model}")
            return r.choices[0].message.content
        except Exception as e:
            last_err = e
            if _is_rate_limit(e):
                hit_rate_limit = True
                print(f"  ⚠️  [Groq] Rate limit hit — switching to HuggingFace...")
                break
            print(f"  ✗ [Groq] {model} failed: {e}")

    reason = "rate limit" if hit_rate_limit else "all models failed"
    print(f"  🔄 Groq {reason} — falling back to HuggingFace...")
    return _generate_hf(prompt, temperature, max_tokens)


# ── Helpers ──────────────────────────────────────────────────────
def section(title: str):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def divider(label: str):
    print(f"\n{'─' * 60}")
    print(f"  {label}")
    print("─" * 60)


# ── Shot Learning Activity ────────────────────────────────────────
def run_activity():
    section("ZERO-SHOT, ONE-SHOT & FEW-SHOT LEARNING")
    print("""
This activity shows how giving examples inside the prompt
changes the quality and style of the LLM's response.

  Zero-shot → no examples, model relies on training knowledge alone
  One-shot  → one example, model picks up the pattern
  Few-shot  → multiple examples, model generalizes more reliably

In RAG: retrieved chunks = few-shot examples injected at runtime.
""")

    category = input("Enter a category (e.g., animal, fruit, city, disease):\n> ").strip()
    item     = input(f"Enter a specific {category} to classify:\n> ").strip()

    if not category or not item:
        print("❌ Both fields required. Exiting.")
        return

    # ── Zero-Shot ────────────────────────────────────────────────
    divider("ZERO-SHOT — No examples given")
    print("""
Model answers using only its training knowledge.
No guidance on format or reasoning — raw output.
""")
    zero_shot = f"Is '{item}' a type of {category}? Answer yes or no and explain briefly."
    print(f"Prompt: {zero_shot}\n")
    print(generate_response(zero_shot, temperature=0.3, max_tokens=512))

    # ── One-Shot ─────────────────────────────────────────────────
    divider("ONE-SHOT — One example given")
    print("""
One example teaches the model the expected format.
Output becomes more structured and consistent.
""")
    one_shot = f"""Example:
Category: fruit
Item: apple
Answer: Yes, apple is a fruit. It grows on trees and is sweet and edible.

Now you try:
Category: {category}
Item: {item}
Answer:"""
    print(f"Prompt:\n{one_shot}\n")
    print(generate_response(one_shot, temperature=0.3, max_tokens=512))

    # ── Few-Shot ─────────────────────────────────────────────────
    divider("FEW-SHOT — Multiple examples given")
    print("""
Multiple examples let the model generalize the pattern reliably.
Note: original code had identical one-shot and few-shot prompts — fixed here
with 3 distinct examples so the model actually learns from multiple cases.
In RAG: this is equivalent to retrieving 3 relevant document chunks.
""")
    few_shot = f"""Example 1:
Category: fruit
Item: apple
Answer: Yes, apple is a fruit. It is sweet, grows on trees, and is commonly eaten raw.

Example 2:
Category: vegetable
Item: carrot
Answer: Yes, carrot is a vegetable. It is a root vegetable rich in beta-carotene.

Example 3:
Category: planet
Item: Mars
Answer: Yes, Mars is a planet. It is the fourth planet from the Sun in our solar system.

Now you try:
Category: {category}
Item: {item}
Answer:"""
    print(f"Prompt:\n{few_shot}\n")
    print(generate_response(few_shot, temperature=0.3, max_tokens=512))

    # ── Creative Few-Shot ────────────────────────────────────────
    divider("CREATIVE FEW-SHOT — Story generation")
    print("""
Few-shot also works for creative tasks.
Examples shape the tone, length, and style of creative output.
Useful in clinical NLP for patient-friendly explanations.
""")
    creative = f"""Write a vivid one-sentence story about the given word.

Example 1:
Word: moon
Story: The moon hung like a silver coin tossed by God into the endless dark.

Example 2:
Word: rain
Story: Rain drummed on the tin roof as the old farmer smiled — his crops were saved.

Example 3:
Word: clock
Story: The clock on the mantle ticked its last tick, and the house fell into silence.

Now you try:
Word: {item}
Story:"""
    print(f"Prompt:\n{creative}\n")
    print(generate_response(creative, temperature=0.7, max_tokens=512))

    # ── Reflection ───────────────────────────────────────────────
    section("REFLECTION")
    print(f"""
You tested '{item}' as a '{category}' across 4 prompt styles:

1. ZERO-SHOT
   Model answered from training alone — variable format, may be verbose
   or terse depending on the model's default behavior.

2. ONE-SHOT
   One example anchored the format — response became more structured
   and matched the example's length and style.

3. FEW-SHOT (3 examples)
   Multiple examples reinforced the pattern — most consistent output.
   This is directly how RAG works:
   retrieved chunks → injected as examples → model follows the pattern.

4. CREATIVE FEW-SHOT
   Examples shaped tone and style — model matched the vivid, concise
   storytelling style rather than generating generic prose.

RAG CONNECTION:
   ┌──────────────────────────────────────────────────────────┐
   │ Retrieved chunk 1: "Patient A, 45M, HbA1c 8.2%, ..."   │
   │ Retrieved chunk 2: "Patient B, 52F, HbA1c 7.9%, ..."   │
   │ Retrieved chunk 3: "Patient C, 61M, HbA1c 9.1%, ..."   │
   │                                                          │
   │ Question: "Summarize risk level for new patient?"        │
   │                                                          │
   │ The 3 chunks are few-shot examples — the model learns    │
   │ the summary format from them and applies it to the new   │
   │ patient's data. Temperature: 0.1 for clinical accuracy.  │
   └──────────────────────────────────────────────────────────┘

KEY TAKEAWAY:
   Zero-shot  → use when no examples available
   One-shot   → use when you have one good template
   Few-shot   → use in production RAG (most reliable)
   Temperature → keep low (0.1-0.3) for clinical classification
""")


# ── Main ─────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  🧠  Shot-Based Prompt Engineering")
    print("  Zero-Shot | One-Shot | Few-Shot")
    print("=" * 60)
    print(f"""
  Provider strategy:
  1. Groq  → {GROQ_API_KEY[:8] + '...' if GROQ_API_KEY else '❌ missing'}
  2. HF    → {HF_API_KEY[:8]   + '...' if HF_API_KEY   else '❌ missing'}
""")

    if not GROQ_API_KEY and not HF_API_KEY:
        print("❌ No API keys found. Add to .env:")
        print("   GROQ_API_KEY=gsk_...  → https://console.groq.com")
        print("   HF_API_KEY=hf_...    → https://huggingface.co/settings/tokens")
        sys.exit(1)

    run_activity()
    print("\n✅ Activity complete!")


if __name__ == "__main__":
    main()
