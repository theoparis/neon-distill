/**
 * Throwaway e2e check: mock OpenAI-compatible endpoint that scripts a teacher:
 * turn 1 -> thinking + tool_call(read), turn 2 -> thinking + final answer.
 */
const port = Number(process.argv[2] ?? 8971);

interface ChunkDelta {
  role?: string;
  content?: string;
  reasoning_content?: string;
  tool_calls?: Array<{
    index: number;
    id?: string;
    type?: string;
    function?: { name?: string; arguments?: string };
  }>;
  finish_reason?: string;
}

Bun.serve({
  port,
  async fetch(req) {
    const url = new URL(req.url);
    if (url.pathname !== "/v1/chat/completions") {
      return new Response("not found", { status: 404 });
    }
    const body: unknown = await req.json();
    let messages: unknown[] = [];
    let model = "?";
    if (body && typeof body === "object") {
      if ("messages" in body && Array.isArray(body.messages)) messages = body.messages;
      if ("model" in body && typeof body.model === "string") model = body.model;
    }
    const hasToolResult = messages.some(
      (m) => m !== null && typeof m === "object" && "role" in m && (m as { role: unknown }).role === "tool",
    );
    console.log(`[mock] request: model=${model} msgs=${messages.length} toolResult=${hasToolResult}`);

    const id = `chatcmpl-${Date.now()}`;
    const chunks: Array<{ delta: ChunkDelta }> = [];
    if (!hasToolResult) {
      chunks.push({ delta: { role: "assistant", reasoning_content: "Let me inspect the fixture file first." } });
      chunks.push({
        delta: {
          tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "read", arguments: "" } }],
        },
      });
      chunks.push({
        delta: {
          tool_calls: [{ index: 0, function: { arguments: JSON.stringify({ path: "parser.js" }) } }],
        },
      });
      chunks.push({ delta: {}, finish_reason: "tool_calls" });
    } else {
      chunks.push({ delta: { reasoning_content: "The slice drops the last element; fix is to not slice." } });
      chunks.push({ delta: { content: "Fixed: removed the off-by-one `slice` in `parseList`." } });
      chunks.push({ delta: {}, finish_reason: "stop" });
    }

    const stream = new ReadableStream({
      start(controller) {
        for (const c of chunks) {
          controller.enqueue(
            new TextEncoder().encode(
              `data: ${JSON.stringify({ id, object: "chat.completion.chunk", choices: [c] })}\n\n`,
            ),
          );
        }
        controller.enqueue(new TextEncoder().encode("data: [DONE]\n\n"));
        controller.close();
      },
    });
    return new Response(stream, { headers: { "Content-Type": "text/event-stream" } });
  },
});
console.log(`mock listening on :${port}`);
