"""
Zero-Shot, One-Shot & Few-Shot Learning — Interactive Demo
User decides how many examples to provide → sees how output changes.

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
RATE_LIMIT_SIGNALS = ["rate_limit", "rate limit", "429", "too many requests", "quota", "exceeded"]


# ── LLM Calls ────────────────────────────────────────────────────
def _generate_hf(prompt: str, temperature: float, max_tokens: int) -> str:
    if not HF_API_KEY:
        return "❌ HF_API_KEY missing in .env"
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
            print(f"  ✅ [HF] Success")
            return r.choices[0].message.content
        except Exception as e:
            print(f"  ✗ [HF] {model}: {e}")
            last_err = e
    return f"❌ All HF models failed. Last: {last_err}"


def _is_rate_limit(e: Exception) -> bool:
    return any(s in str(e).lower() for s in RATE_LIMIT_SIGNALS)


def generate_response(prompt: str, temperature: float = 0.3, max_tokens: int = 512) -> str:
    if not GROQ_API_KEY:
        print("⚠️  No GROQ_API_KEY — using HuggingFace...")
        return _generate_hf(prompt, temperature, max_tokens)

    client = OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_URL)
    last_err = None
    for model in GROQ_MODELS:
        try:
            print(f"  → [Groq] Trying: {model}")
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            print(f"  ✅ [Groq] Success")
            return r.choices[0].message.content
        except Exception as e:
            last_err = e
            if _is_rate_limit(e):
                print("  ⚠️  Rate limit — switching to HuggingFace...")
                return _generate_hf(prompt, temperature, max_tokens)
            print(f"  ✗ [Groq] {model}: {e}")

    print("  🔄 All Groq failed — falling back to HuggingFace...")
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


def build_prompt(question: str, examples: list[dict]) -> str:
    """
    Build a prompt dynamically based on how many examples the user provided.
    examples = [{"input": "...", "output": "..."}, ...]

    Zero examples → zero-shot prompt   (just the question)
    One example   → one-shot prompt    (1 example + question)
    2+ examples   → few-shot prompt    (multiple examples + question)
    """
    if not examples:
        return question

    prompt = ""
    for i, ex in enumerate(examples, 1):
        prompt += f"Example {i}:\n"
        prompt += f"Input: {ex['input']}\n"
        prompt += f"Output: {ex['output']}\n\n"

    prompt += f"Now you try:\nInput: {question}\nOutput:"
    return prompt


# ── Main Loop ────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  🧠  Shot-Based Prompt Engineering")
    print("  Zero-Shot | One-Shot  — Interactive Loop")
    print("=" * 60)
    print(f"""
  Provider: Groq → HuggingFace fallback
  Groq key : {GROQ_API_KEY[:8] + '...' if GROQ_API_KEY else '❌ missing'}
  HF key   : {HF_API_KEY[:8]   + '...' if HF_API_KEY   else '❌ missing'}

  Type 'stop' or 'quit' at any prompt to exit.
""")

    if not GROQ_API_KEY and not HF_API_KEY:
        print("❌ No API keys. Add to .env:")
        print("   GROQ_API_KEY=gsk_...  → https://console.groq.com")
        print("   HF_API_KEY=hf_...    → https://huggingface.co/settings/tokens")
        sys.exit(1)

    # ── While True Loop ──────────────────────────────────────────
    while True:
        print("\n" + "─" * 60)

        # Step 1 — Get question
        question = input("❓ Enter your question (or 'stop' to quit):\n> ").strip()
        if question.lower() in ("stop", "quit", "q", "exit"):
            print("👋 Goodbye!")
            break
        if not question:
            print("⚠️  Empty input — try again.")
            continue

        # Step 2 — Do you have prior context?
        print("\n💭 Do you have any prior context or an example to guide the model?")
        print("   yes → One-shot  (you provide one example — model follows your format)")
        print("   no  → Zero-shot (model answers using only its training knowledge)")
        has_context = input("   Your choice (yes/no): ").strip().lower()

        if has_context in ("stop", "quit", "q", "exit"):
            print("👋 Goodbye!")
            break

        examples = []

        if has_context in ("yes", "y"):
            # ── One-Shot — collect one example ───────────────────
            print("\n📝 Provide one example to guide the model:")
            print("   Think of a similar question you already know the answer to.")

            ex_input = input("   Example input  (similar question): ").strip()
            if ex_input.lower() in ("stop", "quit"):
                print("👋 Goodbye!")
                break

            ex_output = input("   Example output (correct answer)  : ").strip()
            if ex_output.lower() in ("stop", "quit"):
                print("👋 Goodbye!")
                break

            if ex_input and ex_output:
                examples = [{"input": ex_input, "output": ex_output}]
                shot_label  = "ONE-SHOT"
                explanation = "One example given — model follows your format and style."
            else:
                print("⚠️  Example incomplete — falling back to zero-shot.")
                shot_label  = "ZERO-SHOT"
                explanation = "No valid example — model uses training knowledge only."
        else:
            # ── Zero-Shot ─────────────────────────────────────────
            shot_label  = "ZERO-SHOT"
            explanation = "No examples — model answers from training knowledge alone."

        # Step 3 — Build prompt and call LLM
        prompt = build_prompt(question, examples)

        print(f"\n{'─' * 60}")
        print(f"  🚀 {shot_label}  —  {explanation}")
        print("─" * 60)
        print("📋 Prompt sent to model:")
        print(f"   {prompt.replace(chr(10), chr(10) + '   ')}")
        print("─" * 60)

        print(f"\n🤖 Response ({shot_label}):")
        print("─" * 60)
        response = generate_response(prompt, temperature=0.3, max_tokens=512)
        print(response)
        print("─" * 60)

        # Step 4 — Loop continues automatically
        print(f"\n✅ Done. Ask another question or type 'stop' to quit.")


if __name__ == "__main__":
    main()
