"""
Step 1: Load model, run forward pass, inspect KV cache structure.
Validates we understand the cache layout before implementing re-rotation.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Use smaller model for CPU development - mechanism is identical
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

print(f"Loading model: {MODEL_NAME}")
print(f"Device: CPU (no CUDA available)")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float32,  # CPU doesn't benefit from fp16
    device_map="cpu",
    attn_implementation="eager",  # Full tensor access per IMPLEMENTATION.md
)
model.eval()

print(f"\nModel config:")
print(f"  num_hidden_layers: {model.config.num_hidden_layers}")
print(f"  num_attention_heads: {model.config.num_attention_heads}")
print(f"  num_key_value_heads: {model.config.num_key_value_heads}")
print(f"  hidden_size: {model.config.hidden_size}")
head_dim = model.config.hidden_size // model.config.num_attention_heads
print(f"  head_dim: {head_dim}")

# Run a simple forward pass with caching
test_text = "Hello, my name is Alice and I work at Anthropic."
inputs = tokenizer(test_text, return_tensors="pt")

print(f"\nInput text: '{test_text}'")
print(f"Input tokens: {inputs['input_ids'].shape[1]}")
print(f"Token IDs: {inputs['input_ids'].tolist()}")

with torch.no_grad():
    outputs = model(
        **inputs,
        use_cache=True,
        return_dict=True,
    )

past_key_values = outputs.past_key_values

print(f"\n{'='*60}")
print("KV CACHE STRUCTURE (transformers 5.6.0 DynamicCache)")
print(f"{'='*60}")
print(f"Cache type: {type(past_key_values).__name__}")
print(f"Number of layers: {len(past_key_values)}")

# Access per-layer cache via .layers attribute
layer0 = past_key_values.layers[0]
k0 = layer0.keys
v0 = layer0.values

print(f"\nLayer 0 K tensor shape: {k0.shape}")
print(f"Layer 0 V tensor shape: {v0.shape}")
print(f"  [batch={k0.shape[0]}, num_kv_heads={k0.shape[1]}, seq_len={k0.shape[2]}, head_dim={k0.shape[3]}]")

# Verify all layers have same structure
all_shapes = []
for i, layer in enumerate(past_key_values.layers):
    all_shapes.append((layer.keys.shape, layer.values.shape))
all_same = all(s == all_shapes[0] for s in all_shapes)
print(f"\nAll {len(past_key_values)} layers have same K/V shape: {all_same}")

# Sample some values
print(f"\nK[0] sample (layer 0, head 0, first 3 positions, first 4 dims):")
print(k0[0, 0, :3, :4])

print(f"\nV[0] sample (layer 0, head 0, first 3 positions, first 4 dims):")
print(v0[0, 0, :3, :4])

# Verify we can continue generation with the cache
print(f"\n{'='*60}")
print("TESTING INCREMENTAL GENERATION WITH CACHE")
print(f"{'='*60}")

# Add one more token
continuation = " The"
cont_inputs = tokenizer(continuation, return_tensors="pt", add_special_tokens=False)
print(f"\nContinuation: '{continuation}'")
print(f"Continuation token IDs: {cont_inputs['input_ids'].tolist()}")

with torch.no_grad():
    outputs2 = model(
        input_ids=cont_inputs["input_ids"],
        past_key_values=past_key_values,
        use_cache=True,
        return_dict=True,
    )

new_cache = outputs2.past_key_values
new_k0 = new_cache.layers[0].keys

print(f"\nAfter adding 1 token:")
print(f"  New K shape: {new_k0.shape}")
print(f"  Original seq_len: {k0.shape[2]}, New seq_len: {new_k0.shape[2]}")

# Verify old cache is preserved in new cache
old_k_preserved = torch.allclose(new_k0[:, :, :k0.shape[2], :], k0)
print(f"  Old K entries preserved: {old_k_preserved}")

# Find the RoPE embedding module
print(f"\n{'='*60}")
print("FINDING ROPE EMBEDDING MODULE")
print(f"{'='*60}")

rotary_emb = None
for name, module in model.named_modules():
    if 'rotary' in name.lower():
        print(f"Found: {name} -> {type(module).__name__}")
        rotary_emb = module
        break

if rotary_emb is not None:
    print(f"\nRoPE config:")
    if hasattr(rotary_emb, 'inv_freq'):
        print(f"  inv_freq shape: {rotary_emb.inv_freq.shape}")
        print(f"  inv_freq[:4]: {rotary_emb.inv_freq[:4]}")
    if hasattr(rotary_emb, 'base'):
        print(f"  base: {rotary_emb.base}")
    if hasattr(rotary_emb, 'dim'):
        print(f"  dim: {rotary_emb.dim}")

print(f"\n{'='*60}")
print("Step 1 COMPLETE: KV cache structure understood")
print(f"{'='*60}")
print("""
Summary:
- Cache is DynamicCache with .layers list
- Each layer has .keys and .values tensors
- Shape: [batch, num_kv_heads, seq_len, head_dim]
- Old cache entries are preserved when continuing
- RoPE embedding is in model.model.layers[i].self_attn.rotary_emb
""")
