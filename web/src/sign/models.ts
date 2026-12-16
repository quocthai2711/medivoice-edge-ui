// The sign-language model the app uses, and one shared cache of loaded ones.
// Since 16/12/2026 the app keeps only the simple set (Đơn giản): letters, numbers, family,
// greetings, everyday, hospital, feelings; one small model per sign language,
// models/sign/<pack>_basic.onnx. The full-vocabulary models were taken out of the app.
import { useSyncExternalStore } from "react";
import type { Lang } from "./lexicon.ts";
import { type ModelMeta, NeuralRecognizer } from "./neural.ts";

/** The model of a sign language ("vsl" -> "vsl_basic"). */
export const signModelId = (pack: string): string => `${pack}_basic`;

const listeners = new Set<() => void>();
const notify = () => listeners.forEach((f) => f());
const subscribe = (f: () => void) => {
  listeners.add(f);
  return () => {
    listeners.delete(f);
  };
};

// ------------------------------------------------------------------ loaded models
const cache = new Map<string, Promise<NeuralRecognizer | null>>();
let loadedIds: readonly string[] = [];

/** One recognizer per model and spoken language, created once and kept for the session. */
export function loadModel(id: string, lang: Lang): Promise<NeuralRecognizer | null> {
  const key = `${id}:${lang}`;
  let p = cache.get(key);
  if (!p) {
    p = NeuralRecognizer.load(id, lang).then(
      (m) => {
        if (!m) cache.delete(key);
        else if (!loadedIds.includes(id)) {
          loadedIds = [...loadedIds, id];
          notify();
        }
        return m;
      },
      (e: unknown) => {
        cache.delete(key);
        throw e;
      },
    );
    cache.set(key, p);
  }
  return p;
}

/** Ids of the models loaded so far (re-renders when one finishes loading). */
export function useLoadedModels(): readonly string[] {
  return useSyncExternalStore(subscribe, () => loadedIds);
}

/** A model's metadata (labels, test accuracy) without loading the model itself. */
export async function modelMeta(id: string): Promise<ModelMeta | null> {
  try {
    const r = await fetch(`/api/sign/assets/model/${id}.json`);
    return r.ok ? ((await r.json()) as ModelMeta) : null;
  } catch {
    return null;
  }
}
