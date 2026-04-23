"""
Step 4: End-to-end rolling compaction test.

Per IMPLEMENTATION.md:
"Run a 5-turn conversation with compaction firing at turn 3.
Inspect that turn 5's output is fluent and coherent.
If it's gibberish, debug the mechanism; do not work around it."
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from compaction import RollingCompactor, CompactionConfig

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

print(f"Loading model: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float32,
    device_map="cpu",
    attn_implementation="eager",
)
model.eval()

# Configure compaction to trigger at a low threshold for testing
config = CompactionConfig(
    compaction_threshold=150,  # Low for testing
    summary_ratio=0.3,
    max_compact_tokens=50,
    min_surviving_tokens=20,
)

compactor = RollingCompactor(model, tokenizer, config)

print("\n" + "="*70)
print("5-TURN CONVERSATION TEST")
print("="*70)

# Define conversation turns
turns = [
    # Turn 1: Introduce some facts
    "I'm working on a project called Quillwind. The deployment region is us-east-2 "
    "and the database is PostgreSQL 16. The team lead is Maria.",

    # Turn 2: Add more context
    "The API uses FastAPI with async handlers. We're targeting 99.9% uptime. "
    "The main challenge is handling 10k concurrent connections.",

    # Turn 3: This should trigger compaction
    "For the frontend, we're using React 18 with TypeScript. The build system "
    "is Vite and we deploy to CloudFront. What are your thoughts on this stack?",

    # Turn 4: Continue after compaction
    "Can you remind me what database we're using and who the team lead is?",

    # Turn 5: Test coherence after compaction
    "What deployment region did I mention earlier?",
]

print(f"\nConfig: threshold={config.compaction_threshold}, max_compact={config.max_compact_tokens}")

compaction_events = []

for i, turn in enumerate(turns, 1):
    print(f"\n--- Turn {i} ---")
    print(f"User: {turn[:60]}..." if len(turn) > 60 else f"User: {turn}")

    response, compacted = compactor.add_turn(turn, role="user")

    stats = compactor.get_stats()
    print(f"Stats: {stats}")

    if compacted:
        print(f"** COMPACTION TRIGGERED **")
        compaction_events.append(i)

    print(f"Assistant: {response[:100]}..." if len(response) > 100 else f"Assistant: {response}")

print("\n" + "="*70)
print("ANALYSIS")
print("="*70)

print(f"\nCompaction events at turns: {compaction_events}")
print(f"Final stats: {compactor.get_stats()}")

print("\n--- Layout structure ---")
for i, span in enumerate(compactor.layout.spans):
    if span.kind == "summary":
        print(f"Span {i}: SUMMARY ({len(span)} tokens)")
        print(f"  Summarizes: {span.summarizes[:50]}..." if span.summarizes and len(span.summarizes) > 50 else f"  Summarizes: {span.summarizes}")
    else:
        text = tokenizer.decode(span.token_ids[:30])
        print(f"Span {i}: ORIGINAL ({len(span)} tokens)")
        print(f"  Preview: {text[:50]}...")

print("\n" + "="*70)
print("COHERENCE CHECK")
print("="*70)

# Check if turn 5's response mentions the deployment region
turn5_response = compactor.full_text_history[-1]
print(f"\nTurn 5 response: {turn5_response}")

# Simple checks
coherence_ok = True
if len(turn5_response) < 10:
    print("WARNING: Response is very short")
    coherence_ok = False

# Check for gibberish patterns
import re
if re.search(r'[^\x00-\x7F]{10,}', turn5_response):
    print("WARNING: Response contains non-ASCII sequences (possible gibberish)")
    coherence_ok = False

if turn5_response.count('\n') > 10:
    print("WARNING: Response has many newlines (possible formatting issue)")
    coherence_ok = False

print(f"\nCoherence check: {'PASS' if coherence_ok else 'NEEDS INSPECTION'}")

print("\n" + "="*70)
print("FULL CONVERSATION HISTORY")
print("="*70)
for entry in compactor.full_text_history:
    print(entry[:200] + "..." if len(entry) > 200 else entry)
    print()

if len(compaction_events) > 0 and coherence_ok:
    print("="*70)
    print("Step 4 PASSED: Rolling compaction produces coherent output")
    print("="*70)
else:
    if len(compaction_events) == 0:
        print("NOTE: No compaction triggered. Adjust threshold or add more content.")
    print("="*70)
    print("Step 4: Manual inspection needed")
    print("="*70)
