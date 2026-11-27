/**
 * Configuration: CLI flags + env fallbacks.
 */

export type ApiKind = "openai-completions" | "anthropic-messages" | "google-generative-ai";
export type DistillMode = "final" | "trajectory";
export type ThinkingLevel = "off" | "minimal" | "low" | "medium" | "high" | "xhigh";

export interface CompatFlags {
  [key: string]: boolean | string;
}

export interface Config {
  baseUrl: string;
  apiKey: string;
  modelId: string;
  api: ApiKind;
  providerId: string;
  thinkingLevel: ThinkingLevel;
  mode: DistillMode;
  tasksPath: string;
  outDir: string;
  concurrency: number;
  maxTurns: number;
  timeoutMin: number;
  limit: number;
  minThinkingChars: number;
  includeSystem: boolean;
  systemOverride?: string;
  contextWindow: number;
  maxTokens: number;
  compat: CompatFlags;
  verbose: boolean;
}

const THINKING_LEVELS: ThinkingLevel[] = ["off", "minimal", "low", "medium", "high", "xhigh"];

function die(msg: string): never {
  console.error(`error: ${msg}`);
  console.error("run `bun run distill --help` for usage");
  process.exit(2);
}

function parseCompat(pairs: string[]): CompatFlags {
  const out: CompatFlags = {};
  for (const pair of pairs) {
    const idx = pair.indexOf("=");
    if (idx <= 0) die(`--compat expects key=value, got "${pair}"`);
    const key = pair.slice(0, idx);
    let raw = pair.slice(idx + 1);
    let value: boolean | string = raw;
    if (raw === "true") value = true;
    else if (raw === "false") value = false;
    out[key] = value;
  }
  return out;
}

export function usage(): string {
  return `neon-distill — reasoning distillation with the pi coding agent

Usage: bun run src/cli.ts [flags]

Required (flags or env):
  --base-url URL        Teacher endpoint, e.g. https://api.runpod.ai/v2/xxx/openai/v1   (env DISTILL_BASE_URL)
  --api-key KEY         Teacher API key                                               (env DISTILL_API_KEY)
  --model ID            Teacher model id, e.g. deepseek-ai/DeepSeek-R1                (env DISTILL_MODEL)

Options:
  --api KIND            Provider protocol: openai | anthropic | google  (default: openai)
                        Use "google" for Gemini 3+ teachers: multi-turn tool
                        calling fails through Google's OpenAI-compat layer with
                        "Function call is missing a thought_signature in
                        functionCall parts"; the native API replays signatures.
  --thinking LEVEL      off|minimal|low|medium|high|xhigh              (default: high)
  --mode MODE           final | trajectory                             (default: final)
  --tasks PATH          tasks.jsonl                                    (default: tasks/seed-tasks.jsonl)
  --out DIR             Output directory                               (default: out)
  --concurrency N       Parallel agent sessions                        (default: 2)
  --max-turns N         Turn cap per task                              (default: 12)
  --timeout-min M       Wall-clock cap per task                        (default: 30)
  --limit N             Only run the first N tasks                     (default: all)
  --min-thinking-chars  Drop samples whose final thinking is shorter   (default: 1)
  --no-system           Exclude the agent system prompt from samples
  --system-override S   Replace pi's system prompt entirely
  --context-window N    Reported context window                        (default: 131072)
  --max-tokens N        Max output tokens per request                  (default: 32768)
  --compat k=v          OpenAI-compat override, repeatable             (default: supportsStore=false supportsDeveloperRole=false)
                        e.g. --compat thinkingFormat=qwen --compat supportsReasoningEffort=false
  --verbose             Log every turn

Sampling modes:
  final       user prompt -> assistant thinking + final answer (classic distillation,
              best for making a student "think" like the teacher)
  trajectory  full multi-turn replay incl. tool calls + tool results (agentic SFT)`;
}

export function parseConfig(argv: string[]): Config {
  const args = [...argv];
  const flags = new Map<string, string[]>();
  const positional: string[] = [];
  for (let i = 0; i < args.length; i++) {
    const a = args[i]!;
    if (a === "--help" || a === "-h") {
      console.log(usage());
      process.exit(0);
    }
    if (a.startsWith("--")) {
      const key = a.slice(2);
      const value = args[i + 1];
      if (value === undefined || value.startsWith("--")) {
        // boolean-ish flag
        flags.set(key, ["true"]);
      } else {
        flags.set(key, [...(flags.get(key) ?? []), value]);
        i++;
      }
    } else {
      positional.push(a);
    }
  }
  if (positional.length > 0) die(`unexpected positional args: ${positional.join(" ")}`);

  const get = (key: string): string | undefined => {
    const v = flags.get(key);
    if (!v || v.length === 0) return undefined;
    return v[v.length - 1];
  };
  const num = (key: string, fallback: number): number => {
    const raw = get(key);
    if (raw === undefined) return fallback;
    const n = Number(raw);
    if (!Number.isFinite(n) || n < 0) die(`--${key} must be a number, got "${raw}"`);
    return n;
  };

  const baseUrl = get("base-url") ?? process.env.DISTILL_BASE_URL;
  const apiKey = get("api-key") ?? process.env.DISTILL_API_KEY;
  const modelId = get("model") ?? process.env.DISTILL_MODEL;
  if (!baseUrl) die("missing --base-url (or DISTILL_BASE_URL)");
  if (!apiKey) die("missing --api-key (or DISTILL_API_KEY)");
  if (!modelId) die("missing --model (or DISTILL_MODEL)");

  const apiRaw = (get("api") ?? "openai").toLowerCase();
  const apiByFlag: Record<string, ApiKind> = {
    openai: "openai-completions",
    anthropic: "anthropic-messages",
    google: "google-generative-ai",
  };
  const api = apiByFlag[apiRaw];
  if (!api) die(`--api must be openai, anthropic, or google, got "${apiRaw}"`);
  if (api === "google-generative-ai" && /\/openai\/?(\?|$)/.test(baseUrl)) {
    die("Google teachers must use the native API base url (https://generativelanguage.googleapis.com/v1beta), not the /openai/ compat layer — it drops thought signatures on multi-turn tool calls");
  }

  const thinkingRaw = (get("thinking") ?? "high") as ThinkingLevel;
  if (!THINKING_LEVELS.includes(thinkingRaw)) die(`--thinking must be one of ${THINKING_LEVELS.join("|")}`);

  const modeRaw = (get("mode") ?? "final") as DistillMode;
  if (modeRaw !== "final" && modeRaw !== "trajectory") die(`--mode must be final or trajectory, got "${modeRaw}"`);

  const compat: CompatFlags = parseCompat(flags.get("compat") ?? []);
  if (api === "openai-completions" && !("supportsStore" in compat)) compat.supportsStore = false;
  if (api === "openai-completions" && !("supportsDeveloperRole" in compat)) compat.supportsDeveloperRole = false;

  return {
    baseUrl,
    apiKey,
    modelId,
    api,
    providerId: "neon-teacher",
    thinkingLevel: thinkingRaw,
    mode: modeRaw,
    tasksPath: get("tasks") ?? "tasks/seed-tasks.jsonl",
    outDir: get("out") ?? "out",
    concurrency: Math.max(1, num("concurrency", 2)),
    maxTurns: Math.max(1, num("max-turns", 12)),
    timeoutMin: num("timeout-min", 30),
    limit: num("limit", Number.MAX_SAFE_INTEGER),
    minThinkingChars: num("min-thinking-chars", 1),
    includeSystem: get("no-system") !== "true",
    systemOverride: get("system-override"),
    contextWindow: num("context-window", 131072),
    maxTokens: num("max-tokens", 32768),
    compat,
    verbose: get("verbose") === "true",
  };
}
