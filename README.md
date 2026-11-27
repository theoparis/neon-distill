# neon-distill

Custom reasoning-distillation engine built on the [pi coding agent](https://github.com/earendil-works/pi)
SDK + Bun. Runs coding tasks against any manually specified OpenAI- or
Anthropic-compatible endpoint (Runpod serverless, vLLM, OpenRouter, ...),
captures the teacher's full reasoning — thinking blocks, tool calls, tool
results — and converts it into SFT data for fine-tuning a Qwen-class student
that "thinks" in the same style.

## Architecture

```
tasks.jsonl ──► runner (pi AgentSession pool) ──► traces.jsonl (raw pi messages)
                     │ teacher model: manual base-url + api-key        │
                     │ registered as a custom pi provider              ▼
                 scratch dirs w/ fixture files               convert (final|trajectory)
                                                                       │
                                                                       ▼
                                                               sft.jsonl (Qwen chat format,
                                                               think-tagged reasoning inline)
                                                                       │
                                                                       ▼
                                                     train/train_sft.py (TRL) on Runpod
```

## Usage

```bash
bun install

export DISTILL_BASE_URL="https://api.runpod.ai/v2/<id>/openai/v1"
export DISTILL_API_KEY="rp_..."
export DISTILL_MODEL="deepseek-ai/DeepSeek-R1"

bun run distill -- --mode final --concurrency 4
```

Key flags: `--help` for the full list.

| Flag | Default | Meaning |
|---|---|---|
| `--mode` | `final` | `final`: prompt → thinking+answer. `trajectory`: full agent replay incl. tool calls |
| `--api` | `openai` | `openai` (OpenAI-compat) / `anthropic` / `google` (native Gemini API). Gemini 3+ teachers must use `google`: the `/v1beta/openai/` compat layer drops `thoughtSignature` on tool calls, and turn 2 fails with "Function call is missing a thought_signature in functionCall parts" |
| `--thinking` | `high` | pi thinking level passed to the teacher |
| `--concurrency` | `2` | parallel agent sessions |
| `--max-turns` | `12` | tool-call turns per task before abort |
| `--min-thinking-chars` | `1` | drop samples with shorter final reasoning |
| `--compat k=v` | `supportsStore=false supportsDeveloperRole=false` | OpenAI-compat overrides (`thinkingFormat=qwen`, `supportsReasoningEffort=false`, ...) |

Resume is automatic: completed task ids live in `out/done.txt`.

## Offline test

`scripts/mock-teacher.ts` fakes an OpenAI-compatible endpoint (thinking +
tool-call + final answer, SSE). E2E check without burning tokens:

```bash
bun run scripts/mock-teacher.ts 8971 &
bun run distill -- --base-url http://127.0.0.1:8971/v1 --api-key test --model mock-teacher \
  --tasks tasks/seed-tasks.jsonl --limit 1 --out /tmp/neon-test-out
```

`scripts/mock-google.ts` does the same for the native Gemini API and asserts
`thoughtSignature` replay on turn-2 function calls:

```bash
bun run scripts/mock-google.ts 8972 &
bun run distill -- --base-url http://127.0.0.1:8972 --api-key test --model gemini-3-mock \
  --api google --tasks tasks/seed-tasks.jsonl --limit 1 --out /tmp/neon-g-out
```

## Task corpus

`tasks/*.jsonl`, one JSON object per line:

```json
{"id":"my-task","prompt":"Fix the bug in parser.js","files":{"parser.js":"..."},"maxTurns":8}
```

`files` are materialized into an isolated scratch directory where the agent
runs. Seed corpus: `tasks/seed-tasks.jsonl` — replace with tasks matched to
your target domain (the student mirrors the *style*, the corpus sets the
*coverage*).

## Outputs

- `out/sft.jsonl` — `{"messages":[{role,content|tool_calls}...]}` OpenAI-style,
  reasoning inlined in assistant content as `` blocks; feeds
  `train/train_sft.py` directly (Qwen chat template renders it natively).
- `out/traces.jsonl` — raw pi messages + usage/cost per task, for filtering
  and replay.
- `out/failures.jsonl` — failed/aborted task ids + errors.

## Training on Runpod

See `train/runpod.md`: TRL SFT script (`train/train_sft.py`, full or LoRA)
with GPU sizing, commands, and a vLLM smoke check.

## Safety

The teacher agent runs pi's real `bash`/`write` tools inside the scratch
directory. Bash is **not** sandboxed to it — a prompt-injected teacher could
touch files outside the dir. For untrusted corpora or big runs, execute
`bun run distill` inside a container and set `NEON_DISTILL_WORKDIR` to a
mounted volume.
