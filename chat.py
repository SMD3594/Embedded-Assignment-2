import torch
import time
import numpy as np
import psutil
import matplotlib.pyplot as plt
from transformers import GPT2Tokenizer, GPT2LMHeadModel

# -------------------
# Setup
# -------------------
MODEL_PATH = "distilgpt2-finetuned"
MAX_NEW_TOKENS = 50  # Generate this many tokens for timing
PROMPT_LENGTHS = [32, 128, 256]  # Vary prompt lengths
N_RUNS = 3  # Average over multiple runs for stability

device = torch.device("cpu")
model = GPT2LMHeadModel.from_pretrained(MODEL_PATH).to(device)
tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
model.eval()

# Create dummy text for different lengths
base_prompt = (
    "Artificial intelligence is transforming industries and changing the way humans interact with technology. "
    "It enables automation, learning from data, and adaptive decision-making across multiple domains. "
)

# -------------------
# Helpers
# -------------------
def get_memory_usage_mb():
    """Return current process memory usage (MB)."""
    process = psutil.Process()
    mem_info = process.memory_info()
    return mem_info.rss / (1024 ** 2)

@torch.no_grad()
def timed_generation(prompt_text):
    """Generate with KV cache, measure latency and memory."""
    input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    past_key_values = None
    generated = input_ids.clone()

    start_mem = get_memory_usage_mb()
    start_time = time.time()

    for _ in range(MAX_NEW_TOKENS):
        outputs = model(input_ids=generated[:, -1:], past_key_values=past_key_values, use_cache=True)
        logits = outputs.logits[:, -1, :]
        past_key_values = outputs.past_key_values
        next_token = torch.argmax(logits, dim=-1, keepdim=True)
        generated = torch.cat((generated, next_token), dim=-1)
        if next_token.item() == tokenizer.eos_token_id:
            break

    total_time = time.time() - start_time
    end_mem = get_memory_usage_mb()

    latency_per_token = total_time / MAX_NEW_TOKENS
    cache_memory = end_mem - start_mem

    return latency_per_token, cache_memory

# -------------------
# Benchmark routine
# -------------------
latencies = []
memories = []

for length in PROMPT_LENGTHS:
    # Prepare prompt with target token count
    tokenized = tokenizer(base_prompt, truncation=True, max_length=length, padding="max_length", return_tensors="pt")
    prompt_text = tokenizer.decode(tokenized.input_ids[0], skip_special_tokens=True)

    print(f"\nPrompt length: {length} tokens")
    run_latencies = []
    run_memories = []

    for i in range(N_RUNS):
        latency, mem = timed_generation(prompt_text)
        run_latencies.append(latency)
        run_memories.append(mem)
        print(f"  Run {i+1}: {latency*1000:.2f} ms/token, Cache ΔMem: {mem:.1f} MB")

    avg_latency = np.mean(run_latencies)
    avg_mem = np.mean(run_memories)
    latencies.append(avg_latency)
    memories.append(avg_mem)

# -------------------
# Plot results
# -------------------
plt.figure(figsize=(8, 5))
plt.subplot(1, 2, 1)
plt.plot(PROMPT_LENGTHS, [l * 1000 for l in latencies], marker='o')
plt.title("Latency per Token vs. Sequence Length")
plt.xlabel("Prompt Length (tokens)")
plt.ylabel("Latency (ms/token)")
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(PROMPT_LENGTHS, memories, marker='s', color='orange')
plt.title("Cache Memory vs. Sequence Length")
plt.xlabel("Prompt Length (tokens)")
plt.ylabel("Cache Memory (MB)")
plt.grid(True)

plt.tight_layout()
plt.show()
