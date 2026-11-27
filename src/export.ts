/**
 * Export: raw traces + converted SFT samples as JSONL, with resume support.
 */
import { appendFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import type { RawTrace, SftSample } from "./types.ts";

export interface OutPaths {
  dir: string;
  traces: string;
  sft: string;
  failures: string;
  done: string;
}

export async function openOutputs(outDir: string): Promise<OutPaths> {
  await mkdir(outDir, { recursive: true });
  return {
    dir: outDir,
    traces: join(outDir, "traces.jsonl"),
    sft: join(outDir, "sft.jsonl"),
    failures: join(outDir, "failures.jsonl"),
    done: join(outDir, "done.txt"),
  };
}

/** Task ids already completed in a previous run (resume). */
export async function loadDoneIds(paths: OutPaths): Promise<Set<string>> {
  const done = new Set<string>();
  try {
    const text = await readFile(paths.done, "utf8");
    for (const line of text.split("\n")) {
      const id = line.trim();
      if (id.length > 0) done.add(id);
    }
  } catch {
    // fresh run
  }
  return done;
}

export async function markDone(paths: OutPaths, id: string): Promise<void> {
  await appendFile(paths.done, `${id}\n`, "utf8");
}

export async function writeTrace(paths: OutPaths, trace: RawTrace): Promise<void> {
  await appendFile(paths.traces, `${JSON.stringify(trace)}\n`, "utf8");
  if (!trace.ok) {
    await appendFile(
      paths.failures,
      `${JSON.stringify({ id: trace.id, error: trace.error, turns: trace.turns })}\n`,
      "utf8",
    );
  }
}

export async function writeSample(paths: OutPaths, sample: SftSample): Promise<void> {
  await appendFile(paths.sft, `${JSON.stringify(sample)}\n`, "utf8");
}

export interface Stats {
  total: number;
  ok: number;
  failed: number;
  truncated: number;
  samples: number;
  thinkingSamples: number;
  inputTokens: number;
  outputTokens: number;
  reasoningTokens: number;
  costUsd: number;
}

export function newStats(): Stats {
  return {
    total: 0,
    ok: 0,
    failed: 0,
    truncated: 0,
    samples: 0,
    thinkingSamples: 0,
    inputTokens: 0,
    outputTokens: 0,
    reasoningTokens: 0,
    costUsd: 0,
  };
}

export function printStats(stats: Stats): void {
  console.log("");
  console.log("=== neon-distill summary ===");
  console.log(`tasks ok/failed : ${stats.ok}/${stats.failed} (truncated: ${stats.truncated})`);
  console.log(`sft samples     : ${stats.samples} (with thinking: ${stats.thinkingSamples})`);
  console.log(`tokens          : ${stats.inputTokens} in / ${stats.outputTokens} out (${stats.reasoningTokens} reasoning)`);
  console.log(`cost estimate   : $${stats.costUsd.toFixed(4)}`);
}
