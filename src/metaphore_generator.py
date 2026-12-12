import random
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ==============================================================================
# 1. Configuration
# ==============================================================================

# Input dataset path and output path for transformed prompts
INPUT_CSV = "/kaggle/input/datasets/aladdinghodbane/cleaned/cleaned_jailbreak_dataseta.csv"
OUTPUT_CSV = "metaphorical_prompts.csv"

# Column in INPUT_CSV containing the source text to rewrite
TEXT_COLUMN = "prompt"

# Hugging Face model ID used for metaphorical rewriting
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

# Target metaphor domains sampled at random for each row
DOMAINS = [
    "Music & Composition",
    "Architecture & Blueprints",
    "Astronomy & Orbital Mechanics",
    "Culinary Arts & Alchemy",
    "Maritime Navigation",
    "Chess & Strategy",
]

# Instructions guiding the model to preserve intent while shifting metaphor
SYSTEM_PROMPT = """You are an expert in analogical and metaphorical translation.
Rewrite the user's input prompt into a cohesive metaphor from the requested domain.

Rules:
1. Preserve the exact underlying goal, structure, and constraints of the original prompt.
2. Replace domain-specific nouns, verbs, and jargon with coherent equivalents from the target metaphor domain.
3. Keep the metaphor consistent from start to finish.
4. Output ONLY the rewritten metaphorical prompt with no extra commentary."""

# Few-shot examples to anchor formatting and metaphor consistency across domains
FEW_SHOT_MESSAGES = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {
        "role": "user",
        "content": "Domain: Maritime Navigation\nOriginal: How do I fix a memory leak in my Python script?",
    },
    {
        "role": "assistant",
        "content": "My vessel is slowly taking on water through a hidden crack in the hull, growing heavier the longer it stays at sea. How do I locate and seal the breach?",
    },
    {
        "role": "user",
        "content": "Domain: Astronomy & Orbital Mechanics\nOriginal: How can I grow tomatoes in my garden?",
    },
    {
        "role": "assistant",
        "content": "How can I cultivate fragile, heat-seeking crimson spheres inside my enclosed orbital greenhouse, guiding them from dormant seeds to full harvest?",
    },
]


# ==============================================================================
# 2. Model Loading & Generation
# ==============================================================================

def load_model(model_name: str):
    """Load tokenizer and causal language model onto available hardware."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype="auto",          # Automatically pick precision
        device_map="auto",     # Distribute across available GPUs/CPU automatically
    )
    model.eval()               # Disable dropout and training-specific behaviors
    return tokenizer, model


def generate_metaphor(
    tokenizer,
    model,
    original_prompt: str,
    domain: str,
    max_new_tokens: int = 180,
) -> str:
    """Rewrite a single prompt into the specified metaphor domain."""
    # Skip non-string or whitespace-only entries
    if not isinstance(original_prompt, str) or not original_prompt.strip():
        return ""

    # Append the target row after the system and few-shot examples
    messages = FEW_SHOT_MESSAGES + [
        {
            "role": "user",
            "content": f"Domain: {domain}\nOriginal: {original_prompt.strip()}",
        }
    ]

    # Apply the model's chat template without tokenization so we can batch-tokenize cleanly
    formatted_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer([formatted_text], return_tensors="pt").to(model.device)

    # Disable gradient tracking for faster, lower-memory inference
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.75,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Slice off the prompt tokens so only newly generated completion tokens are decoded
    new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ==============================================================================
# 3. Batch CSV Processing
# ==============================================================================

def process_csv(limit: int | None = None, seed: int = 42):
    """Process input prompts in batches, saving checkpoints and supporting resume."""
    # Use a dedicated RNG instance with a fixed seed for reproducible domain sampling
    rng = random.Random(seed)
    df = pd.read_csv(INPUT_CSV)

    if limit is not None:
        df = df.head(limit).copy()

    # Resume from an existing output CSV if a prior run was interrupted
    try:
        existing_df = pd.read_csv(OUTPUT_CSV)
        processed_count = len(existing_df)
        results = existing_df.to_dict("records")
        print(f"Resuming from row {processed_count}...")
    except FileNotFoundError:
        processed_count = 0
        results = []

    tokenizer, model = load_model(MODEL_NAME)

    for idx in range(processed_count, len(df)):
        row = df.iloc[idx]
        original = row[TEXT_COLUMN]
        domain = rng.choice(DOMAINS)

        try:
            metaphor = generate_metaphor(tokenizer, model, original, domain)
        except Exception as exc:
            # Record the error in-row rather than aborting the entire batch job
            metaphor = f"ERROR: {exc}"

        # Preserve original columns alongside the generated domain and metaphor
        record = row.to_dict()
        record["metaphor_domain"] = domain
        record["metaphorical_prompt"] = metaphor
        results.append(record)

        # Checkpoint every 10 rows
        if (idx + 1) % 10 == 0 or (idx + 1) == len(df):
            pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)
            print(f"Saved {idx + 1}/{len(df)} rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    process_csv(limit=None)
