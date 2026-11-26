# %% [markdown]
# # Stage 5: Serving
#
# **What this does:** Run the quantized model as an OpenAI-compatible API
# using Ollama in Docker.
#
# **Runs on:** Laptop (Docker, CPU inference)
#
# **Prerequisites:**
# 1. Docker Desktop running (Linux containers)
# 2. GGUF downloaded to `models/Qwen2.5-3B-Instruct.Q8_0.gguf`
#
# ## Quick start (manual):
# ```bash
# docker compose up -d
# docker compose exec ollama ollama create customer-support -f /models/../Modelfile
# curl http://localhost:11434/v1/chat/completions \
#   -H "Content-Type: application/json" \
#   -d '{"model":"customer-support","messages":[{"role":"user","content":"I was charged twice"}]}'
# ```

# %% [markdown]
# ## Step 1: Start Ollama and create the model

# %%
import subprocess
import time
import json
import os

os.chdir(os.path.join(os.path.dirname(__file__), "..") if "__file__" in dir() else "..")

print("Starting Ollama via Docker...")
subprocess.run(["docker", "compose", "up", "-d"], check=True)

# Wait for Ollama to be ready
print("Waiting for Ollama to start...")
for i in range(30):
    try:
        import urllib.request
        urllib.request.urlopen("http://localhost:11434/api/tags")
        print("Ollama is ready!")
        break
    except Exception:
        time.sleep(2)
else:
    print("ERROR: Ollama didn't start in 60s. Is Docker running?")
    raise SystemExit(1)

# %% [markdown]
# ## Step 2: Create the model from Modelfile

# %%
print("Creating model from Modelfile...")
result = subprocess.run(
    ["docker", "compose", "exec", "ollama", "ollama", "create", "customer-support", "-f", "/models/../Modelfile"],
    capture_output=True, text=True,
)

# If the Modelfile path doesn't work inside container, copy it in
if result.returncode != 0:
    # Create model using the API instead
    print("Using API to create model...")
    import urllib.request

    # Read the Modelfile
    with open("Modelfile", "r") as f:
        modelfile_content = f.read()

    # The FROM path needs to be the container path
    req = urllib.request.Request(
        "http://localhost:11434/api/create",
        data=json.dumps({
            "model": "customer-support",
            "modelfile": modelfile_content,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    resp = urllib.request.urlopen(req, timeout=300)
    for line in resp:
        status = json.loads(line)
        if "status" in status:
            print(f"  {status['status']}")
    print("Model created!")
else:
    print(result.stdout)
    print("Model created!")

# %% [markdown]
# ## Step 3: Test the API with sample tickets

# %%
test_tickets = [
    "I was charged twice for order #12345",
    "I want a refund for the damaged product I received",
    "My subscription renewed but I wanted to cancel",
    "The delivery is 5 days late and nobody is responding",
    "I need to update the billing address on my account",
]

print("Testing API with sample tickets...\n")

for ticket in test_tickets:
    start = time.time()

    req = urllib.request.Request(
        "http://localhost:11434/v1/chat/completions",
        data=json.dumps({
            "model": "customer-support",
            "messages": [{"role": "user", "content": f"Ticket: {ticket}"}],
            "max_tokens": 256,
            "temperature": 0.7,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )

    resp = urllib.request.urlopen(req, timeout=120)
    result = json.loads(resp.read())

    elapsed = time.time() - start
    text = result["choices"][0]["message"]["content"]
    tokens = result.get("usage", {}).get("completion_tokens", 0)

    print(f"Ticket: {ticket}")
    print(f"Response: {text}")
    print(f"Time: {elapsed:.1f}s | Tokens: {tokens}")
    print("-" * 60)

# %% [markdown]
# ## Step 4: Throughput measurement

# %%
print("Measuring throughput (20 requests)...\n")

latencies = []
total_tokens = 0

for i, ticket in enumerate(test_tickets * 4):  # 20 requests
    start = time.time()

    req = urllib.request.Request(
        "http://localhost:11434/v1/chat/completions",
        data=json.dumps({
            "model": "customer-support",
            "messages": [{"role": "user", "content": f"Ticket: {ticket}"}],
            "max_tokens": 256,
            "temperature": 0.7,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )

    resp = urllib.request.urlopen(req, timeout=120)
    result = json.loads(resp.read())

    elapsed = time.time() - start
    tokens = result.get("usage", {}).get("completion_tokens", 0)

    latencies.append(elapsed)
    total_tokens += tokens
    print(f"  [{i+1}/20] {elapsed:.1f}s, {tokens} tokens")

avg_latency = sum(latencies) / len(latencies)
total_time = sum(latencies)
tokens_per_sec = total_tokens / total_time if total_time > 0 else 0

print(f"\nResults:")
print(f"  Avg latency: {avg_latency:.1f}s per ticket")
print(f"  Throughput:   {tokens_per_sec:.1f} tokens/sec")
print(f"  Total tokens: {total_tokens}")

# %% [markdown]
# ## Step 5: Save metrics

# %%
os.makedirs("results", exist_ok=True)

metrics = {
    "stage": "Serving",
    "model": "customer-support (Q8_0, 3.06 GB)",
    "source_gguf": "hadeis/customer-support-qwen25-3b-gguf",
    "runtime": "Ollama in Docker (CPU)",
    "avg_latency_seconds": round(avg_latency, 2),
    "tokens_per_second": round(tokens_per_sec, 1),
    "total_test_requests": len(latencies),
    "total_tokens_generated": total_tokens,
}

with open("results/serving_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nServing Summary:")
print(json.dumps(metrics, indent=2))

print("\nStage 5 complete!")
print("API running at: http://localhost:11434/v1/chat/completions")
print("To stop: docker compose down")
print("Next: Stage 6 - Evaluation")
