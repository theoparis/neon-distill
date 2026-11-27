# Runpod fine-tuning guide

Target: make a Qwen ~35B-class model reproduce the teacher's reasoning style
using the `out/sft.jsonl` produced by neon-distill.

## 1. Produce the dataset (local)

```bash
export DISTILL_BASE_URL="https://api.runpod.ai/v2/<endpoint-id>/openai/v1"   # or any OpenAI-compatible URL
export DISTILL_API_KEY="rp_..."
export DISTILL_MODEL="deepseek-ai/DeepSeek-R1"   # teacher id as the endpoint knows it

bun run distill -- --mode final --concurrency 4 --tasks tasks/seed-tasks.jsonl --out out
```

Outputs:
- `out/sft.jsonl` — training samples (assistant contains `think`-tagged reasoning)
- `out/traces.jsonl` — full raw trajectories for inspection/filtering
- `out/failures.jsonl` — failed tasks

Aim for 2k–20k samples for style distillation; scale the task corpus first,
thinking level second.

## 2. Spin up the pod

- GPU: 4–8x H100 80GB for full fine-tune of a 35B model (bf16 weights ≈ 70 GB
  + optimizer states; use 8x with DeepSpeed/FSDP, or LoRA on 1–2x H100).
- Template: PyTorch 2.x + CUDA 12.x. Runpod's "Pytorch 2.x" template works.

```bash
pip install torch transformers trl peft datasets accelerate flash-attn --index-url https://download.pytorch.org/whl/cu124
```

## 3. Train

Full fine-tune (LoRA if you have fewer GPUs):

```bash
# full (8x H100)
accelerate launch --num_processes 8 train_sft.py \
  --model_name_or_path Qwen/Qwen3-32B \
  --data_path sft.jsonl \
  --output_dir ckpt/qwen-distilled \
  --mode full --epochs 2 --lr 1e-5

# LoRA (1–2x H100, 35B fits in bf16 + adapters with gradient checkpointing)
accelerate launch --num_processes 2 train_sft.py \
  --model_name_or_path Qwen/Qwen3-32B \
  --data_path sft.jsonl \
  --output_dir ckpt/qwen-distilled-lora \
  --mode lora --epochs 3 --lr 2e-4
```

Notes:
- Samples are plain chat messages; the Qwen tokenizer's chat template renders
  the reasoning inline in the assistant turn — nothing to strip.
- For a *base* (non-instruct) Qwen, train on the same template the inference
  stack will use; keep `add_generation_prompt=False`.
- If your teacher used `<think>` text but your student is a Qwen3 thinking
  model, keep the tags — they match the template's native convention.

## 4. Smoke-check the distilled model

```bash
pip install vllm
vllm serve ckpt/qwen-distilled --max-model-len 16384
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "ckpt/qwen-distilled",
  "messages": [{"role":"user","content":"Write a SQL query for top customers by revenue."}]
}' | jq
```

The completion should open with a reasoning block in the teacher's style
before the answer. Compare 20–30 held-out prompts against the teacher
side-by-side before declaring success.
