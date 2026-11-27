/**
 * Capture: run one task through a fresh pi AgentSession and record the raw
 * message stream (thinking + tool calls + tool results) untouched.
 */
import { mkdtemp, mkdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Api, Model } from "@earendil-works/pi-ai";
import type { AssistantMessage, Message } from "@earendil-works/pi-ai";
import {
  createAgentSession,
  DefaultResourceLoader,
  ModelRuntime,
  SessionManager,
  SettingsManager,
} from "@earendil-works/pi-coding-agent";
import type { ThinkingLevel } from "@earendil-works/pi-agent-core";
import type { Config } from "./config.ts";
import { materializeTask } from "./tasks.ts";
import type { DistillTask, RawTrace } from "./types.ts";

const VALID_ROLES: Record<string, true> = { user: true, assistant: true, toolResult: true };

export interface CaptureResult {
  trace: RawTrace;
}

function summarizeUsage(messages: Message[]): RawTrace["usage"] {
  const usage = { inputTokens: 0, outputTokens: 0, reasoningTokens: 0, costUsd: 0 };
  for (const m of messages) {
    if (m.role !== "assistant") continue;
    const a = m as AssistantMessage;
    usage.inputTokens += a.usage?.input ?? 0;
    usage.outputTokens += a.usage?.output ?? 0;
    usage.reasoningTokens += a.usage?.reasoning ?? 0;
    usage.costUsd += a.usage?.cost?.total ?? 0;
  }
  return usage;
}

export async function captureTask(
  cfg: Config,
  runtime: ModelRuntime,
  model: Model<Api>,
  task: DistillTask,
): Promise<CaptureResult> {
  const started = Date.now();
  const { cwd: taskDir, cleanup: cleanupTaskDir } = await materializeTask(task);
  const agentDir = await mkdtemp(join(tmpdir(), "neon-agentdir-"));
  const maxTurns = task.maxTurns ?? cfg.maxTurns;

  try {
    const systemOverride = task.system ?? cfg.systemOverride;
    const loader = new DefaultResourceLoader({
      cwd: taskDir,
      agentDir,
      systemPromptOverride: systemOverride ? () => systemOverride : undefined,
    });
    await loader.reload();

    const settings = SettingsManager.inMemory({
      compaction: { enabled: false },
      retry: { enabled: false },
    } as never);

    const { session } = await createAgentSession({
      cwd: taskDir,
      agentDir,
      model,
      thinkingLevel: (task.thinkingLevel as ThinkingLevel | undefined) ?? (cfg.thinkingLevel as ThinkingLevel),
      modelRuntime: runtime,
      sessionManager: SessionManager.inMemory(),
      settingsManager: settings,
      resourceLoader: loader,
      tools: ["read", "bash", "edit", "write"],
    });

    let turns = 0;
    let hitTurnCap = false;
    let hitTimeout = false;
    session.subscribe((event) => {
      if (event.type !== "turn_end") return;
      turns++;
      if (turns >= maxTurns && session.isStreaming) {
        hitTurnCap = true;
        void session.abort();
      }
    });

    const timeoutMs = cfg.timeoutMin * 60_000;
    const timer = setTimeout(() => {
      if (session.isStreaming) {
        hitTimeout = true;
        void session.abort();
      }
    }, timeoutMs);

    let promptError: string | undefined;
    try {
      await session.prompt(task.prompt);
    } catch (e) {
      promptError = (e as Error).message;
    } finally {
      clearTimeout(timer);
    }

    const allMessages = session.messages as unknown[];
    const messages = allMessages.filter(
      (m): m is Message => typeof m === "object" && m !== null && VALID_ROLES[(m as Message).role as string] === true,
    );
    const systemPrompt = session.systemPrompt;
    const assistants = messages.filter((m) => m.role === "assistant") as AssistantMessage[];
    const last = assistants[assistants.length - 1];
    const errored = promptError !== undefined || last?.stopReason === "error" || last?.errorMessage !== undefined;
    const aborted = last?.stopReason === "aborted" || hitTurnCap || hitTimeout;
    const truncated = hitTurnCap || hitTimeout;

    const trace: RawTrace = {
      id: task.id,
      ok: !errored && messages.some((m) => m.role === "assistant"),
      error: promptError ?? last?.errorMessage,
      truncated: truncated || undefined,
      turns: assistants.length,
      systemPrompt,
      messages: JSON.parse(JSON.stringify(messages)),
      usage: summarizeUsage(messages),
      meta: {
        model: cfg.modelId,
        baseUrl: cfg.baseUrl,
        api: cfg.api,
        thinkingLevel: task.thinkingLevel ?? cfg.thinkingLevel,
        durationMs: Date.now() - started,
      },
    };
    if (aborted && !truncated) trace.ok = trace.ok && messages.length > 0;

    session.dispose();
    return { trace };
  } finally {
    await cleanupTaskDir();
    await rm(agentDir, { recursive: true, force: true });
  }
}
