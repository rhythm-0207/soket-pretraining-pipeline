"""
STEP 7 — Synthetic Data Curation
===================================
JD explicitly mentions:
"Curate and validate synthetic datasets including reasoning traces,
self-instruction data, tool-use trajectories, and AI-generated
preference datasets."

What we generate here:
1. Reasoning traces    — step-by-step solutions (Chain of Thought)
2. Self-instruction    — model generates its own tasks + solutions
3. Tool-use traces     — simulated tool calling trajectories
4. Preference pairs    — chosen vs rejected responses (for DPO/RLHF)

SETUP: Set ANTHROPIC_API_KEY environment variable before running.
Without it, this step generates structured mock samples to demonstrate
the schema and validation logic.
"""

import json
import os
import time
import re
from pathlib import Path
from tqdm import tqdm
import sys

sys.path.append(str(Path(__file__).parent.parent))
from configs.config import OUTPUT_DIR

SYNTHETIC_DIR = Path(OUTPUT_DIR) / "synthetic"
SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)

REASONING_TOPICS = [
    "arithmetic word problems",
    "logical deduction puzzles",
    "basic algebra",
    "data interpretation",
    "causal reasoning",
]
INSTRUCTION_DOMAINS = [
    "summarization",
    "question answering",
    "text classification",
    "information extraction",
    "rewriting and editing",
]
TOOL_USE_SCENARIOS = [
    "web search to find current information",
    "calculator for math operations",
    "code execution for data analysis",
    "database query for structured data",
]

HAS_API_KEY = bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())

# ── Mock samples (used when no API key present) ────────────────────────────

MOCK_SAMPLES = {
    "reasoning_trace": {
        "problem": "A train travels 120 km in 2 hours. How long will it take to travel 300 km at the same speed?",
        "reasoning_steps": [
            "Step 1: Calculate speed. Speed = distance / time = 120 km / 2 hrs = 60 km/h",
            "Step 2: Use speed to find time for 300 km. Time = distance / speed = 300 / 60",
            "Step 3: Time = 5 hours"
        ],
        "final_answer": "5 hours",
        "difficulty": "easy",
        "topic": "arithmetic word problems",
        "synthetic_type": "reasoning_trace",
        "generated_by": "mock_demo"
    },
    "self_instruction": {
        "instruction": "Summarize the following paragraph in one sentence.",
        "input": "Large language models are trained on vast corpora of text data. The quality and diversity of this data has a profound impact on model capabilities. Careful curation, filtering, and deduplication are essential preprocessing steps.",
        "output": "Large language models require carefully curated, filtered, and deduplicated training data to achieve strong capabilities.",
        "domain": "summarization",
        "quality_score": 0.92,
        "synthetic_type": "self_instruction",
        "generated_by": "mock_demo"
    },
    "tool_use_trajectory": {
        "user_query": "What is the current population of India?",
        "model_thought": "I need to search for current population data as my training data may be outdated.",
        "tool_call": {"tool_name": "web_search", "parameters": {"query": "India population 2024"}},
        "tool_result": "India population 2024: approximately 1.44 billion people",
        "model_response": "The current population of India is approximately 1.44 billion people, making it the most populous country in the world.",
        "scenario": "web search to find current information",
        "synthetic_type": "tool_use_trajectory",
        "generated_by": "mock_demo"
    },
    "preference_pair": {
        "prompt": "Explain what deduplication means in the context of LLM training data.",
        "chosen": "Deduplication in LLM training data refers to removing duplicate or near-duplicate documents from the training corpus. This is critical because repeated content causes the model to memorize specific text rather than learning general patterns, wastes compute on redundant examples, and can inflate benchmark scores if test data appears multiple times in training.",
        "rejected": "Deduplication means removing duplicate data. It is important for training.",
        "reason_chosen_better": "The chosen response is specific, explains the mechanism and consequences, while the rejected response is vague and uninformative.",
        "topic": "data curation",
        "synthetic_type": "preference_pair",
        "generated_by": "mock_demo"
    }
}


def generate_with_api(prompt: str) -> dict | None:
    """Call Claude API to generate synthetic data."""
    try:
        import anthropic
        client = anthropic.Anthropic()
        resp = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=800,
            messages=[{"role": "user", "content": prompt}]
        )
        raw = resp.content[0].text.strip()
        raw = re.sub(r"^```json\s*|```$", "", raw, flags=re.MULTILINE).strip()
        return json.loads(raw)
    except Exception as e:
        print(f"    [API error] {e}")
        return None


def generate_reasoning_trace(topic: str) -> dict | None:
    if not HAS_API_KEY:
        sample = dict(MOCK_SAMPLES["reasoning_trace"])
        sample["topic"] = topic
        return sample
    prompt = f"""Generate a {topic} problem with detailed step-by-step reasoning.
Respond ONLY with valid JSON:
{{"problem":"...","reasoning_steps":["Step 1:...","Step 2:...","Step 3:..."],"final_answer":"...","difficulty":"easy|medium|hard","topic":"{topic}"}}"""
    data = generate_with_api(prompt)
    if data:
        data["synthetic_type"] = "reasoning_trace"
    return data


def generate_self_instruction(domain: str) -> dict | None:
    if not HAS_API_KEY:
        sample = dict(MOCK_SAMPLES["self_instruction"])
        sample["domain"] = domain
        return sample
    prompt = f"""Generate a {domain} task with input and output for LLM training.
Respond ONLY with valid JSON:
{{"instruction":"...","input":"...","output":"...","domain":"{domain}","quality_score":0.9}}"""
    data = generate_with_api(prompt)
    if data:
        data["synthetic_type"] = "self_instruction"
    return data


def generate_tool_use_trajectory(scenario: str) -> dict | None:
    if not HAS_API_KEY:
        sample = dict(MOCK_SAMPLES["tool_use_trajectory"])
        sample["scenario"] = scenario
        return sample
    prompt = f"""Generate a tool-use trajectory where a model uses {scenario}.
Respond ONLY with valid JSON:
{{"user_query":"...","model_thought":"...","tool_call":{{"tool_name":"...","parameters":{{}}}},"tool_result":"...","model_response":"...","scenario":"{scenario}"}}"""
    data = generate_with_api(prompt)
    if data:
        data["synthetic_type"] = "tool_use_trajectory"
    return data


def generate_preference_pair(topic: str) -> dict | None:
    if not HAS_API_KEY:
        sample = dict(MOCK_SAMPLES["preference_pair"])
        sample["topic"] = topic
        return sample
    prompt = f"""Generate a DPO preference pair on topic: {topic}
Respond ONLY with valid JSON:
{{"prompt":"...","chosen":"...","rejected":"...","reason_chosen_better":"...","topic":"{topic}"}}"""
    data = generate_with_api(prompt)
    if data:
        data["synthetic_type"] = "preference_pair"
    return data


def validate_synthetic_item(item: dict) -> bool:
    if not item:
        return False
    stype = item.get("synthetic_type", "")
    if stype == "reasoning_trace":
        return len(item.get("reasoning_steps", [])) >= 2 and len(item.get("problem", "")) > 10
    elif stype == "self_instruction":
        return len(item.get("instruction", "")) > 10 and len(item.get("output", "")) > 10
    elif stype == "tool_use_trajectory":
        return item.get("tool_call") is not None and len(item.get("model_response", "")) > 10
    elif stype == "preference_pair":
        return (len(item.get("chosen", "")) > 20 and
                len(item.get("rejected", "")) > 10 and
                item.get("chosen") != item.get("rejected"))
    return False


def generate_all_synthetic(n_per_type: int = 5):
    print("\n" + "=" * 60)
    print("  STEP 7: Synthetic Data Curation")
    print("=" * 60)
    print("  Types: Reasoning Traces | Self-Instruction |")
    print("         Tool-Use Trajectories | Preference Pairs")
    if HAS_API_KEY:
        print("  Mode : LIVE (Anthropic API)")
    else:
        print("  Mode : DEMO (mock samples — set ANTHROPIC_API_KEY for live generation)")

    all_data = []
    type_stats = {}

    generators = [
        ("reasoning_trace",     REASONING_TOPICS,     generate_reasoning_trace),
        ("self_instruction",    INSTRUCTION_DOMAINS,  generate_self_instruction),
        ("tool_use_trajectory", TOOL_USE_SCENARIOS,   generate_tool_use_trajectory),
        ("preference_pair",     REASONING_TOPICS,     generate_preference_pair),
    ]

    for stype, topics, gen_fn in generators:
        print(f"\n  Generating {stype}...")
        count = 0
        for topic in tqdm(topics[:n_per_type], desc=f"  {stype}"):
            item = gen_fn(topic)
            if item and validate_synthetic_item(item):
                all_data.append(item)
                count += 1
            if HAS_API_KEY:
                time.sleep(0.3)
        type_stats[stype] = count
        print(f"    Generated {count} valid {stype} samples")

    for stype in set(item["synthetic_type"] for item in all_data):
        type_data = [item for item in all_data if item["synthetic_type"] == stype]
        out_path = SYNTHETIC_DIR / f"{stype}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for item in type_data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    combined_path = SYNTHETIC_DIR / "synthetic_combined.jsonl"
    with open(combined_path, "w", encoding="utf-8") as f:
        for item in all_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("\n" + "-" * 50)
    print("  SYNTHETIC DATA SUMMARY")
    print("-" * 50)
    for stype, count in type_stats.items():
        print(f"  {stype:<30}: {count} samples")
    print(f"  Total                         : {len(all_data)} samples")
    print(f"\n  Saved to: {SYNTHETIC_DIR}")


if __name__ == "__main__":
    generate_all_synthetic(n_per_type=5)
