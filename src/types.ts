/**
 * neon-distill — shared types.
 */

/** One distillation task in tasks.jsonl. */
export interface DistillTask {
  id: string;
  /** User prompt sent to the teacher agent. */
  prompt: string;
  /** Optional per-task system prompt override. */
  system?: string;
  /** Optional fixture files materialized into the task's scratch dir. */
  files?: Record<string, string>;
  /** Optional per-task turn cap override. */
  maxTurns?: number;
  /** Optional per-task thinking level override. */
  thinkingLevel?: string;
}

/** Raw captured trajectory from the teacher (traces.jsonl). */
export interface RawTrace {
  id: string;
  ok: boolean;
  error?: string;
  truncated?: boolean;
  turns: number;
  systemPrompt: string;
  /** pi AgentMessage[] as JSON. */
  messages: unknown[];
  usage: {
    inputTokens: number;
    outputTokens: number;
    reasoningTokens: number;
    costUsd: number;
  };
  meta: {
    model: string;
    baseUrl: string;
    api: string;
    thinkingLevel: string;
    durationMs: number;
  };
}

/** OpenAI-style chat message used in SFT samples. */
export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  tool_calls?: Array<{
    type: "function";
    id: string;
    function: { name: string; arguments: string };
  }>;
  tool_call_id?: string;
  name?: string;
}

/** One fine-tuning sample (sft.jsonl). */
export interface SftSample {
  id: string;
  source: "neon-distill";
  mode: "final" | "trajectory";
  messages: ChatMessage[];
  meta: {
    task: string;
    turns: number;
    thinkingChars: number;
    truncated?: boolean;
  };
}
