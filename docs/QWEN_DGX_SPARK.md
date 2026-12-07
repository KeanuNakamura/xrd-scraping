# Running XRD Pipeline with Local Qwen3.5-27B (DGX Spark)

This guide covers hosting **Qwen3.5-27B** on an NVIDIA DGX Spark and pointing the existing XRD pipeline at it. The pipeline code does **not** run on the Spark; only inference does.

## Architecture

```
Mac / pipeline host                         DGX Spark (ARM64 / GB10)
─────────────────────                       ─────────────────────────
XRD pipeline  ──HTTP──►  SSH tunnel  ──►  vLLM OpenAI-compatible API
GROBID / CV / PlotDigitizer               Qwen3.5-27B @ :8000 (localhost)
```

SSH tunnel (from the machine running the pipeline):

```bash
ssh -N -L 8000:127.0.0.1:8000 \
  -p 10302 \
  keanunakamura375@210.123.40.55
```

Pipeline endpoint (host): `http://127.0.0.1:8000/v1`  
Pipeline endpoint (Docker Desktop): `http://host.docker.internal:8000/v1`

Do **not** bind the inference server to a public interface.

## 1. Inference server on the DGX Spark

### Model path

Weights are expected at:

```text
/home/keanunakamura375/models/Qwen3.5-27B
```

(Equivalent Hugging Face id: `Qwen/Qwen3.5-27B`.)

### Compatibility notes (important)

- Qwen3.5-27B is **multimodal** and is served by **vLLM ≥ 0.17** via OpenAI-compatible **Chat Completions** (`/v1/chat/completions`), including `image_url` inputs.
- Official OpenAI **Responses** API (`/v1/responses`) is **not** used against Qwen; the pipeline automatically switches to Chat Completions when `LLM_BACKEND=qwen`.
- **GB10 / ARM64 caveats:**
  - NVFP4 Qwen3.5 builds have reported CUDA illegal-instruction crashes on GB10; prefer BF16 or a verified AWQ INT4 build rather than NVFP4.
  - Nightly `vllm/vllm-openai` images may lack aarch64 builds — install/build vLLM for ARM64 on the Spark itself.
  - Unified memory is large (~128 GB) but keep `--max-model-len` conservative at first (e.g. 8192–32768) to leave headroom for vision encoder + KV cache.
- Prefer the [vLLM Qwen3.5-27B recipe](https://recipes.vllm.ai/Qwen/Qwen3.5-27B). Confirm the installed vLLM version actually lists Qwen3.5 support before relying on these flags.

### Recommended serve command (localhost only)

On the Spark, after a working vLLM install that supports Qwen3.5 multimodal:

```bash
# Example — adjust paths / flags after verifying your vLLM build
export CUDA_VISIBLE_DEVICES=0

vllm serve /home/keanunakamura375/models/Qwen3.5-27B \
  --host 127.0.0.1 \
  --port 8000 \
  --served-model-name Qwen/Qwen3.5-27B \
  --trust-remote-code \
  --dtype auto \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.85 \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

Notes:

- `--host 127.0.0.1` keeps the API off the public network; access via SSH tunnel.
- Disabling thinking by default reduces JSON-wrapping issues for structured pipeline calls. The pipeline also sends `chat_template_kwargs.enable_thinking=false` per request.
- If BF16 OOMs on GB10, try a verified AWQ checkpoint (e.g. community INT4 builds) with the matching vLLM quantization flags, and lower `--max-model-len`.
- **Do not** pass `--language-model-only` — vision is required for XRD classification and enrichment.

### Verify the server

```bash
# From the Spark (or via the tunnel from your Mac):
curl -s http://127.0.0.1:8000/v1/models | python3 -m json.tool

curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3.5-27B",
    "messages": [{"role": "user", "content": "Reply with pong"}],
    "max_tokens": 16,
    "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

Then confirm vision with a small PNG as `data:image/png;base64,...` in an `image_url` content part (see live test below).

### Alternatives if vLLM is unavailable on ARM64/GB10

Documented fallbacks (try in order; do not invent unsupported flags):

1. Rebuild/install a newer vLLM from source targeting the Spark’s CUDA / sm_121 stack.
2. SGLang or Hugging Face Text Generation Inference **only if** they expose OpenAI-compatible Chat Completions with multimodal `image_url` on your platform.
3. Keep `LLM_BACKEND=openai` until a local server is verified.

## 2. Pipeline configuration

Environment variables (host or Compose):

```bash
export LLM_BACKEND=qwen
export QWEN_BASE_URL=http://127.0.0.1:8000/v1
export QWEN_MODEL=Qwen/Qwen3.5-27B
export QWEN_API_KEY=EMPTY
export LLM_TIMEOUT=300
export LLM_MAX_RETRIES=3
export LLM_MAX_CONCURRENCY=1
# optional; defaults to 1 when backend=qwen
export XRD_ENRICH_WORKERS=1
```

Rollback to OpenAI:

```bash
export LLM_BACKEND=openai
export OPENAI_API_KEY=sk-...
# unset Qwen overrides if needed
unset QWEN_BASE_URL
```

| Variable | Purpose |
|----------|---------|
| `LLM_BACKEND` | `qwen` or `openai` |
| `QWEN_BASE_URL` | OpenAI-compatible base URL (include `/v1`) |
| `QWEN_MODEL` | Served model id |
| `QWEN_API_KEY` | Placeholder (`EMPTY`) for local/tunneled servers |
| `LLM_TIMEOUT` | Per-request timeout seconds |
| `LLM_MAX_RETRIES` | Transient failure retries |
| `LLM_MAX_CONCURRENCY` | Process-wide concurrent LLM calls (default 1 for Qwen) |
| `XRD_ANALYSIS_PROFILE` | `baseline` (default) or `optimized` (experimental; see `GPU_VALIDATION.md`) |
| `XRD_PAPER_WORKERS` | PDFs in flight at once (default 1); they share `LLM_MAX_CONCURRENCY` |
| `XRD_LLM_TRACE` | Optional JSONL file: tokens, latency, TTFT, finish reason per request |

### Throughput on the Spark

Single-stream decode on GB10 is memory-bandwidth bound (~4–5 tok/s for a
27B BF16 model), and a detailed analysis generates hundreds to ~1000 tokens.
With `LLM_MAX_CONCURRENCY=1` the server never batches. vLLM's continuous
batching can serve several sequences per weight read, so raising
`LLM_MAX_CONCURRENCY` (with `XRD_ENRICH_WORKERS` / `--paper-workers`) is
expected to raise figures/hour. **Measure before changing the default.**
`GPU_VALIDATION.md` Step 3 is the sweep; give the server headroom with
`--max-num-seqs` at least as large as the concurrency you test, and keep
`LLM_TIMEOUT` generous (requests take longer individually when batched).

Image size: Qwen-VL turns an image into roughly one token per 28×28 px patch,
so a 2048-px crop is ~1.3–3.5k tokens of prefill. Prefill is not the
bottleneck, and peak positions depend on resolution, so the pipeline keeps
2048 px by default. If you cap pixels on the server
(`--mm-processor-kwargs '{"max_pixels": ...}'` in builds that support it),
treat that as the same accuracy experiment as `optimized_side1280` in the
ablations.

Caches are namespaced by backend + model so OpenAI and Qwen results are not mixed. Enrichment resume fingerprints already include model names.

## 3. Docker Compose networking

`127.0.0.1` inside a container is **not** the host. Compose sets:

- `extra_hosts: host.docker.internal:host-gateway`
- default `QWEN_BASE_URL=http://host.docker.internal:8000/v1` when using Qwen

Example:

```bash
# Terminal A — SSH tunnel on the Mac host
ssh -N -L 8000:127.0.0.1:8000 -p 10302 keanunakamura375@210.123.40.55

# Terminal B
export LLM_BACKEND=qwen
export QWEN_BASE_URL=http://host.docker.internal:8000/v1
export QWEN_MODEL=Qwen/Qwen3.5-27B
export QWEN_API_KEY=EMPTY

docker compose up -d grobid
docker compose run --rm xrd
```

Host (non-Docker) run:

```bash
export LLM_BACKEND=qwen
export QWEN_BASE_URL=http://127.0.0.1:8000/v1
export QWEN_MODEL=Qwen/Qwen3.5-27B
export QWEN_API_KEY=EMPTY

python scripts/scrape_and_digitize.py papers/my_paper.pdf results/ \
  --grobid-url http://127.0.0.1:8070
```

## 4. End-to-end smoke test

1. Confirm tunnel: `curl -s http://127.0.0.1:8000/v1/models`
2. Optional live pytest (requires server):

```bash
XRD_LIVE_QWEN_TEST=1 \
QWEN_BASE_URL=http://127.0.0.1:8000/v1 \
QWEN_MODEL=Qwen/Qwen3.5-27B \
python -m pytest tests/test_llm_backend.py::LiveQwenIntegrationTests -v
```

3. Run one PDF through scrape + enrichment (digitize optional):

```bash
LLM_BACKEND=qwen \
QWEN_BASE_URL=http://127.0.0.1:8000/v1 \
QWEN_MODEL=Qwen/Qwen3.5-27B \
QWEN_API_KEY=EMPTY \
python scripts/scrape_and_digitize.py papers/sample.pdf results/ --overwrite
```

Expect the same `results/<stem>/` layout as before (`xrd_figures/`, `non_xrd_figures/`, `<stem>.figure_analysis.json`).

## 5. Troubleshooting

| Symptom | Likely cause | Action |
|---------|--------------|--------|
| Connection refused | Tunnel down / server not listening on Spark localhost | Restart `vllm serve` and SSH `-L` |
| Works on host, fails in Docker | Container hitting container-local `127.0.0.1` | Use `host.docker.internal:8000` |
| CUDA OOM / illegal instruction | Context too long, NVFP4, or unsupported kernels on GB10 | Lower `--max-model-len`; avoid NVFP4; try BF16/AWQ |
| Empty / non-JSON enrichment | Thinking mode or schema drift | Ensure `enable_thinking=false`; check logs; repair retry runs once |
| Slow / timed out | Vision + single GPU | Raise `LLM_TIMEOUT`; lower `LLM_MAX_CONCURRENCY` if requests queue too long (see Throughput above) |
| Wrong cache / resume skip | Model name changed | Expected — fingerprints include model ids |

## 6. What did **not** change

- GROBID, figure cropping, PlotDigitizer peak coordinates
- Scientific JSON schemas (`FigureAnalysisResult`, `PaperAnalysis`, triage payloads)
- Prompts and downstream field names (in the default `baseline` profile;
  the opt-in `optimized` profile uses a compact answer format that is
  expanded back to the same fields)
- Optional OpenAI backend (`LLM_BACKEND=openai`)
