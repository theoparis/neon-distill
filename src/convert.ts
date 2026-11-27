/**
 * Convert raw pi trajectories into SFT samples.
 *
 * final mode:      user prompt -> assistant thinking + final answer
 * trajectory mode: full multi-turn replay with tool calls + tool results
 *                  (assistant reasoning inlined as <think> blocks)
 *
 * The <think> wrapper matches Qwen3-style chat templates, where the model
 * emits its reasoning inside the assistant turn. If your student tokenizer
 * uses a different convention, set --wrap-thinking=none and wrap at train time.
 */
import type { AssistantMessage, ImageContent, Message, TextContent, ThinkingContent, ToolResultMessage, UserMessage } from "@earendil-works/pi-ai";
import type { ChatMessage, RawTrace, SftSample } from "./types.ts";

export type ThinkingWrap = "think" | "none";

type ContentBlock = AssistantMessage["content"][number];

function isTextBlock(b: TextContent | ImageContent | ContentBlock): b is TextContent {
  return b.type === "text";
}
function isThinkingBlock(b: ContentBlock): b is ThinkingContent {
  return b.type === "thinking";
}

function userText(m: UserMessage): string {
  if (typeof m.content === "string") return m.content;
  return m.content.filter(isTextBlock).map((b) => b.text).join("\n");
}

function assistantReasoning(a: AssistantMessage): string {
  return a.content
    .filter(isThinkingBlock)
    .map((b) => b.thinking)
    .filter((t) => t.length > 0)
    .join("\n\n");
}

function assistantText(a: AssistantMessage): string {
  return a.content.filter(isTextBlock).map((b) => b.text).filter((t) => t.length > 0).join("\n\n");
}

function wrapThinking(thinking: string, wrap: ThinkingWrap): string {
  if (wrap === "none") return thinking;
  return `<${wrap}>\n${thinking}\n</${wrap}>\n\n`;
}

/** final mode: first user prompt -> last assistant message. */
export function toFinalSample(trace: RawTrace, wrap: ThinkingWrap): SftSample | undefined {
  const messages = trace.messages as unknown as Message[];
  const user = messages.find((m) => m.role === "user") as UserMessage | undefined;
  const assistants = messages.filter((m) => m.role === "assistant") as AssistantMessage[];
  const last = assistants[assistants.length - 1];
  if (!user || !last) return undefined;

  const reasoning = assistants
    .map(assistantReasoning)
    .filter((t) => t.length > 0)
    .join("\n\n");
  const answer = assistantText(last);
  if (reasoning.length === 0 && answer.length === 0) return undefined;

  const out: ChatMessage[] = [];
  if (trace.systemPrompt.length > 0) {
    out.push({ role: "system", content: trace.systemPrompt });
  }
  out.push({ role: "user", content: userText(user) });
  out.push({
    role: "assistant",
    content: reasoning.length > 0 ? wrapThinking(reasoning, wrap) + answer : answer,
  });

  return {
    id: trace.id,
    source: "neon-distill",
    mode: "final",
    messages: out,
    meta: {
      task: trace.id,
      turns: trace.turns,
      thinkingChars: reasoning.length,
      truncated: trace.truncated,
    },
  };
}

/** trajectory mode: full replay including tool calls and tool results. */
export function toTrajectorySample(trace: RawTrace, wrap: ThinkingWrap): SftSample | undefined {
  const messages = trace.messages as unknown as Message[];
  const out: ChatMessage[] = [];
  if (trace.systemPrompt.length > 0) {
    out.push({ role: "system", content: trace.systemPrompt });
  }

  let thinkingChars = 0;
  for (const m of messages) {
    if (m.role === "user") {
      const text = userText(m as UserMessage);
      if (text.length > 0) out.push({ role: "user", content: text });
    } else if (m.role === "assistant") {
      const a = m as AssistantMessage;
      const reasoning = assistantReasoning(a);
      thinkingChars += reasoning.length;
      const answer = assistantText(a);
      const toolCalls = a.content
        .filter((b): b is ContentBlock & { type: "toolCall" } => b.type === "toolCall")
        .map((call) => ({
          type: "function" as const,
          id: call.id,
          function: { name: call.name, arguments: JSON.stringify(call.arguments) },
        }));

      const content = reasoning.length > 0 ? wrapThinking(reasoning, wrap) + answer : answer;
      out.push({
        role: "assistant",
        content,
        ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
      });
    } else if (m.role === "toolResult") {
      const t = m as ToolResultMessage;
      const text = t.content.filter(isTextBlock).map((b) => b.text).join("\n");
      const prefix = t.isError ? "[tool error] " : "";
      out.push({
        role: "tool",
        tool_call_id: t.toolCallId,
        name: t.toolName,
        content: prefix + text,
      });
    }
  }

  // Need at least one assistant turn with real content.
  if (!out.some((m) => m.role === "assistant")) return undefined;

  return {
    id: trace.id,
    source: "neon-distill",
    mode: "trajectory",
    messages: out,
    meta: {
      task: trace.id,
      turns: trace.turns,
      thinkingChars,
      truncated: trace.truncated,
    },
  };
}

export function convert(trace: RawTrace, mode: "final" | "trajectory", wrap: ThinkingWrap): SftSample | undefined {
  return mode === "final" ? toFinalSample(trace, wrap) : toTrajectorySample(trace, wrap);
}
