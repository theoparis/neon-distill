/**
 * Throwaway e2e check: mock native Gemini endpoint (GenerateContent stream).
 * Verifies the google path replays thoughtSignature on functionCall parts.
 */
const port = Number(process.argv[2] ?? 8972);

interface Part {
  thought?: boolean;
  text?: string;
  functionCall?: { name: string; args?: Record<string, unknown>; id?: string };
  thoughtSignature?: string;
}

Bun.serve({
  port,
  async fetch(req) {
    const url = new URL(req.url);
    if (!url.pathname.includes(":streamGenerateContent")) {
      console.log(`[gmock] unhandled path: ${url.pathname}`);
      return new Response("not found", { status: 404 });
    }
    const body: unknown = await req.json();
    const contents =
      body !== null && typeof body === "object" && "contents" in body && Array.isArray(body.contents)
        ? (body.contents as unknown[])
        : [];
    const hasFunctionResponse = contents.some(
      (c) =>
        c !== null &&
        typeof c === "object" &&
        "parts" in c &&
        Array.isArray((c as { parts: unknown[] }).parts) &&
        (c as { parts: unknown[] }).parts.some((p) => p !== null && typeof p === "object" && "functionResponse" in p),
    );
    const model = url.pathname.match(/models\/([^:]+):/)?.[1] ?? "?";
    const fnCall = contents
      .flatMap((c) =>
        c !== null && typeof c === "object" && "parts" in c && Array.isArray((c as { parts: unknown[] }).parts)
          ? (c as { parts: unknown[] }).parts
          : [],
      )
      .find((p): p is { functionCall: { name: string }; thoughtSignature?: string } =>
        p !== null && typeof p === "object" && "functionCall" in p,
      );
    console.log(
      `[gmock] turn model=${model} contents=${contents.length} fnResponse=${hasFunctionResponse} ` +
        `replayedSignature=${fnCall && "thoughtSignature" in fnCall ? fnCall.thoughtSignature ?? "<undefined>" : "<absent>"}`,
    );
    if (hasFunctionResponse) {
      console.log("[gmock] turn-2 contents:", JSON.stringify(contents, null, 2).slice(0, 1500));
    }

    const parts: Part[] = hasFunctionResponse
      ? [
          { thought: true, text: "The bug is the extra slice; removing it." },
          { text: "Fixed: removed the off-by-one `slice` in `parseList`." },
        ]
      : [
          { thought: true, text: "Let me inspect the fixture file first." },
          { functionCall: { name: "read", args: { path: "parser.js" } }, thoughtSignature: "QUJDREVGRw==" },
        ];

    const chunks = [
      { candidates: [{ content: { role: "model", parts }, finishReason: "STOP" }] },
      { usageMetadata: { promptTokenCount: 100, candidatesTokenCount: 40, thoughtsTokenCount: 10 } },
    ];
    const stream = new ReadableStream({
      start(controller) {
        for (const c of chunks) {
          controller.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(c)}\n\n`));
        }
        controller.close();
      },
    });
    return new Response(stream, { headers: { "Content-Type": "text/event-stream" } });
  },
});
console.log(`gmock listening on :${port}`);
