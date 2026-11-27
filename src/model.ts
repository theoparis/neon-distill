/**
 * Teacher model wiring: registers a custom provider on a pi ModelRuntime
 * from a manually specified base URL + API key. No ~/.pi state is touched.
 */
import type { Api, Model } from "@earendil-works/pi-ai";
import { InMemoryCredentialStore } from "@earendil-works/pi-ai";
import { ModelRuntime } from "@earendil-works/pi-coding-agent";
import type { Config } from "./config.ts";

export interface TeacherRuntime {
  runtime: ModelRuntime;
  model: Model<Api>;
}

export async function createTeacher(cfg: Config): Promise<TeacherRuntime> {
  const credentials = new InMemoryCredentialStore();
  const runtime = await ModelRuntime.create({
    credentials,
    // No network model-catalog refresh, no models.json on disk.
    modelsPath: null,
    refreshOnCreate: false,
  });

  const cost = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
  runtime.registerProvider(cfg.providerId, {
    name: "neon-distill teacher",
    baseUrl: cfg.baseUrl,
    apiKey: cfg.apiKey,
    api: cfg.api,
    models: [
      {
        id: cfg.modelId,
        name: cfg.modelId,
        api: cfg.api,
        input: ["text"],
        cost,
        reasoning: cfg.thinkingLevel !== "off",
        contextWindow: cfg.contextWindow,
        maxTokens: cfg.maxTokens,
        ...(cfg.api === "openai-completions" ? { compat: cfg.compat } : {}),
      },
    ],
  });

  // Auth is already in the provider config; the runtime key makes it explicit
  // and survives any credential resolution path pi uses.
  await runtime.setRuntimeApiKey(cfg.providerId, cfg.apiKey);

  const model = runtime.getModel(cfg.providerId, cfg.modelId);
  if (!model) {
    throw new Error(`failed to register teacher model ${cfg.providerId}/${cfg.modelId}`);
  }
  return { runtime, model };
}
