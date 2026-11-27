/**
 * neon-distill CLI: distill teacher reasoning traces via the pi coding agent.
 */
import { createTeacher } from "./model.ts";
import type { Api, Model } from "@earendil-works/pi-ai";
import type { ModelRuntime } from "@earendil-works/pi-coding-agent";
import { convert, type ThinkingWrap } from "./convert.ts";
import { captureTask } from "./capture.ts";
import { newStats, openOutputs, loadDoneIds, markDone, printStats, writeSample, writeTrace, type OutPaths, type Stats } from "./export.ts";
import { loadTasks } from "./tasks.ts";
import { parseConfig, type Config } from "./config.ts";
import type { DistillTask, RawTrace, SftSample } from "./types.ts";

async function runTask(
  cfg: Config,
  runtime: ModelRuntime,
  model: Model<Api>,
  task: DistillTask,
  paths: OutPaths,
  stats: Stats,
): Promise<void> {
  let trace: RawTrace;
  try {
    ({ trace } = await captureTask(cfg, runtime, model, task));
  } catch (e) {
    trace = {
      id: task.id,
      ok: false,
      error: `capture crashed: ${(e as Error).message}`,
      turns: 0,
      systemPrompt: "",
      messages: [],
      usage: { inputTokens: 0, outputTokens: 0, reasoningTokens: 0, costUsd: 0 },
      meta: { model: cfg.modelId, baseUrl: cfg.baseUrl, api: cfg.api, thinkingLevel: cfg.thinkingLevel, durationMs: 0 },
    };
  }

  stats.total++;
  if (trace.ok) stats.ok++;
  else stats.failed++;
  if (trace.truncated) stats.truncated++;
  stats.inputTokens += trace.usage.inputTokens;
  stats.outputTokens += trace.usage.outputTokens;
  stats.reasoningTokens += trace.usage.reasoningTokens;
  stats.costUsd += trace.usage.costUsd;

  await writeTrace(paths, trace);

  const wrap: ThinkingWrap = "think";
  if (trace.ok) {
    const sample = convert(trace, cfg.mode, wrap);
    if (sample && sample.meta.thinkingChars >= cfg.minThinkingChars) {
      await writeSample(paths, sample);
      stats.samples++;
      if (sample.meta.thinkingChars > 0) stats.thinkingSamples++;
    }
  }

  await markDone(paths, task.id);
  console.log(
    `[${task.id}] ${trace.ok ? "ok" : "FAIL"} turns=${trace.turns} think=${trace.usage.reasoningTokens}tok ${trace.ok ? "" : `err=${trace.error ?? "?"}`}`,
  );
}

async function main(): Promise<void> {
  const cfg = parseConfig(process.argv.slice(2));
  const tasks = (await loadTasks(cfg.tasksPath)).slice(0, cfg.limit);
  const paths = await openOutputs(cfg.outDir);
  const done = await loadDoneIds(paths);
  const pending = tasks.filter((t) => !done.has(t.id));

  console.log(`neon-distill: ${pending.length}/${tasks.length} tasks to run (mode=${cfg.mode}, api=${cfg.api})`);
  console.log(`teacher: ${cfg.modelId} @ ${cfg.baseUrl} (thinking=${cfg.thinkingLevel})`);

  const teacher = await createTeacher(cfg);

  // Simple async pool with fixed concurrency.
  let cursor = 0;
  const stats = newStats();
  const worker = async (): Promise<void> => {
    for (;;) {
      const task = pending[cursor++];
      if (!task) return;
      await runTask(cfg, teacher.runtime, teacher.model, task, paths, stats);
    }
  };
  await Promise.all(Array.from({ length: Math.min(cfg.concurrency, pending.length) }, () => worker()));

  printStats(stats);
  console.log(`outputs: ${paths.dir}/sft.jsonl, traces.jsonl, failures.jsonl`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
