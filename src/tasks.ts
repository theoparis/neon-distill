/**
 * Task corpus loading + scratch-dir materialization.
 */
import { mkdtemp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { DistillTask } from "./types.ts";

export async function loadTasks(path: string): Promise<DistillTask[]> {
  const text = await readFile(path, "utf8");
  const tasks: DistillTask[] = [];
  let lineno = 0;
  for (const line of text.split("\n")) {
    lineno++;
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch (e) {
      throw new Error(`${path}:${lineno}: invalid JSON: ${(e as Error).message}`);
    }
    const t = parsed as DistillTask;
    if (!t.id || typeof t.id !== "string") throw new Error(`${path}:${lineno}: missing string "id"`);
    if (!t.prompt || typeof t.prompt !== "string") throw new Error(`${path}:${lineno}: missing string "prompt"`);
    if (t.files && (typeof t.files !== "object" || Array.isArray(t.files))) {
      throw new Error(`${path}:${lineno}: "files" must be an object of path -> content`);
    }
    tasks.push(t);
  }
  if (tasks.length === 0) throw new Error(`${path}: no tasks found`);
  return tasks;
}

/**
 * Materialize a task into an isolated scratch directory the agent works in.
 * Returns a cleanup function.
 */
export async function materializeTask(task: DistillTask): Promise<{ cwd: string; cleanup: () => Promise<void> }> {
  const baseDir = process.env.NEON_DISTILL_WORKDIR ?? tmpdir();
  await mkdir(baseDir, { recursive: true });
  const cwd = await mkdtemp(join(baseDir, `neon-${task.id}-`));
  if (task.files) {
    for (const [relPath, content] of Object.entries(task.files)) {
      if (relPath.includes("..") || relPath.startsWith("/")) {
        throw new Error(`task ${task.id}: fixture path must be relative, got "${relPath}"`);
      }
      const abs = join(cwd, relPath);
      await mkdir(abs.slice(0, abs.lastIndexOf("/")), { recursive: true });
      await writeFile(abs, content, "utf8");
    }
  }
  const cleanup = async () => {
    await rm(cwd, { recursive: true, force: true });
  };
  return { cwd, cleanup };
}
