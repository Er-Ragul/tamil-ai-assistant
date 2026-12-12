/**
 * Typed REST client for local Tamil Voice AI FastAPI backend.
 * All calls remain strictly local (proxied via Vite in dev or same-origin in production).
 */

import type { ModelsStatusResponse } from "../types/conversation";

export interface HealthResponse {
  status: string;
  app: string;
  ai_title?: string;
  user_response_wait_seconds?: number;
  tts_speaker_id?: number;
  tts_emotion_id?: number;
  tts_voice_speed?: number;
  tts_length_scale?: number;
  local_only: boolean;
  low_memory_mode: boolean;
  pipeline_stage: string;
  llama_cpp: {
    reachable: boolean;
    status: string;
    models: string[];
    model_available: boolean;
    expected_model: string;
    endpoint: string;
    error?: string;
  };
  memory: {
    process_rss_mb: number;
    process_vms_mb: number;
    system_total_mb: number;
    system_available_mb: number;
    system_used_percent: number;
    low_memory_mode: boolean;
  };
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch("/api/health");
  if (!res.ok) throw new Error(`Health check failed (HTTP ${res.status})`);
  return res.json();
}

export async function fetchModelsStatus(): Promise<ModelsStatusResponse> {
  const res = await fetch("/api/models/status");
  if (!res.ok) throw new Error(`Model status request failed (HTTP ${res.status})`);
  return res.json();
}

export async function loadBackendModel(modelId: string): Promise<ModelsStatusResponse> {
  const res = await fetch(`/api/models/${encodeURIComponent(modelId)}/load`, {
    method: "POST",
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    const msg = typeof err.detail === "string" ? err.detail : err.detail?.message || JSON.stringify(err.detail);
    throw new Error(msg);
  }
  return res.json();
}

export async function unloadBackendModel(modelId: string): Promise<ModelsStatusResponse> {
  const res = await fetch(`/api/models/${encodeURIComponent(modelId)}/unload`, {
    method: "POST",
  });
  if (!res.ok) throw new Error(`Failed to unload ${modelId}`);
  return res.json();
}

export async function unloadAllBackendModels(): Promise<ModelsStatusResponse> {
  const res = await fetch("/api/models/unload-all", { method: "POST" });
  if (!res.ok) throw new Error("Failed to unload models");
  return res.json();
}

export async function updateLowMemoryMode(enabled: boolean): Promise<void> {
  await fetch("/api/settings/low-memory", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled }),
  });
}

export interface PromptPreset {
  id: string;
  label: string;
  filename: string;
}

export interface PromptInfoResponse {
  content: string;
  file_path: string;
  updated_at: number;
  char_count: number;
  presets: PromptPreset[];
}

export async function fetchSystemPrompt(): Promise<PromptInfoResponse> {
  const res = await fetch("/api/prompt");
  if (!res.ok) throw new Error(`Failed to load prompt file (HTTP ${res.status})`);
  return res.json();
}

export async function saveSystemPrompt(content: string): Promise<PromptInfoResponse> {
  const res = await fetch("/api/prompt", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ content }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(err.detail || `Failed to save prompt (HTTP ${res.status})`);
  }
  return res.json();
}

export async function applySystemPromptPreset(presetId: string): Promise<PromptInfoResponse> {
  const res = await fetch(`/api/prompt/preset/${encodeURIComponent(presetId)}`, {
    method: "POST",
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(err.detail || `Failed to apply preset (HTTP ${res.status})`);
  }
  return res.json();
}

export async function synthesizeTtsBackend(
  text: string,
  signal?: AbortSignal,
  lengthScale?: number,
  speakerId?: number,
  emotionId?: number
): Promise<{ arrayBuffer: ArrayBuffer; generationMs: number; durationS: number }> {
  const payload: Record<string, unknown> = { text };
  if (lengthScale !== undefined) payload.length_scale = lengthScale;
  if (speakerId !== undefined) payload.speaker_id = speakerId;
  if (emotionId !== undefined) payload.emotion_id = emotionId;
  const res = await fetch("/api/tts/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(err.detail || `TTS generation failed (HTTP ${res.status})`);
  }
  const generationMs = Number(res.headers.get("X-TTS-Generation-Ms") || "0");
  const durationS = Number(res.headers.get("X-Audio-Duration-S") || "0");
  const arrayBuffer = await res.arrayBuffer();
  return { arrayBuffer, generationMs, durationS };
}
