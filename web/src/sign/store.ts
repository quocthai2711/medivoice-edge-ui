// Taught examples on the local server (src/web/sign_routes.py).

import { get, post } from "../api";
import { compactFrames } from "./text.ts";
import type { FrameObs, SignTemplate, TemplateKind } from "./types.ts";

export interface SignStatus {
  ok: boolean;
  missing: string[];
  pose: boolean;
  /** Sign languages with a trained model installed (models/sign/<pack>.onnx). */
  models?: string[];
  packs: Record<string, number>;
  fake: boolean;
  message: string;
}

export const signStatus = () => get<SignStatus>("/api/sign/status");

export async function loadTemplates(pack: string): Promise<SignTemplate[]> {
  const r = await get<{ templates: SignTemplate[] }>(`/api/sign/templates/${pack}`);
  return r.templates ?? [];
}

export async function saveTemplate(
  pack: string,
  t: { concept: string; kind: TemplateKind; dominant: "L" | "R"; source: SignTemplate["source"]; frames: FrameObs[] },
): Promise<string> {
  const body = { template: { ...t, signer: "", created: Date.now(), frames: compactFrames(t.frames) } };
  const r = await post<{ ids: string[] }>(`/api/sign/templates/${pack}`, body);
  return r.ids[0];
}

export async function deleteTemplate(pack: string, id: string): Promise<void> {
  const res = await fetch(`/api/sign/templates/${pack}/${id}`, { method: "DELETE" });
  if (!res.ok) throw new Error(`Không xoá được mẫu (${res.status})`);
}

export const clearTemplates = (pack: string, concept?: string) =>
  post<{ removed: number }>(`/api/sign/templates/${pack}/clear`, concept ? { concept } : {});

export const importTemplates = (pack: string, data: unknown, replace = false) =>
  post<{ added: number; skipped_invalid: number; count: number }>(`/api/sign/templates/${pack}/import`, {
    ...(typeof data === "object" && data && !Array.isArray(data) ? data : { templates: data }),
    replace,
  });

export const exportUrl = (pack: string) => `/api/sign/templates/${pack}/export`;
