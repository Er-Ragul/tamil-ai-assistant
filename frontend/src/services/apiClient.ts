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

/* =========================================================================
   State Ledger Authentication & states_config.json Persistence APIs
   ========================================================================= */

export interface StateEntry {
  description: string;
  intent: string;
  decision: string;
  priority: number;
  keywords: string[];
  negative_keywords?: string[];
  patterns?: string[];
  tool?: string | null;
  next_states?: string[];
  llm_context: string;
  templates: string[];
}

export interface DoctorEntry {
  name: string;
  department: string;
  available: boolean;
  available_timing: string;
  aliases: string[];
  specialty_keywords: string[];
}

export interface PersonaConfigEntry {
  display_name: string;
  mode: "state_machine" | "conversational_nlp";
  role_summary: string;
  hospital_timing?: string;
  use_llm_nlu_fallback: boolean;
  direct_tool_execution: boolean;
  states: Record<string, StateEntry>;
  doctors?: DoctorEntry[];
}

export interface StatesConfigDocument {
  version: string;
  default_persona: string;
  persona_aliases: Record<string, string>;
  personas: Record<string, PersonaConfigEntry>;
}

export interface LedgerConfigResponse {
  ok: boolean;
  config: StatesConfigDocument;
  active_persona: string;
  file_path: string;
  updated_at: number;
}

export interface LedgerSessionResponse {
  authenticated: boolean;
  configured: boolean;
  expires_at?: number;
  ttl_seconds?: number;
  reason?: string;
}

const LEDGER_TOKEN_STORAGE_KEY = "tamil_voice_ai_ledger_token";

export function getStoredLedgerToken(): string {
  try {
    return window.sessionStorage.getItem(LEDGER_TOKEN_STORAGE_KEY) || "";
  } catch {
    return "";
  }
}

export function setStoredLedgerToken(token: string): void {
  try {
    if (token) {
      window.sessionStorage.setItem(LEDGER_TOKEN_STORAGE_KEY, token);
    } else {
      window.sessionStorage.removeItem(LEDGER_TOKEN_STORAGE_KEY);
    }
  } catch {
    // ignore storage errors in restricted browsing contexts
  }
}

function ledgerHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { ...(extra || {}) };
  const token = getStoredLedgerToken();
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }
  return headers;
}

export async function ledgerCheckSession(): Promise<LedgerSessionResponse> {
  const res = await fetch("/api/ledger/session", {
    method: "GET",
    credentials: "same-origin",
    headers: ledgerHeaders(),
  });
  if (!res.ok) {
    return { authenticated: false, configured: true };
  }
  return res.json();
}

export async function ledgerLogin(password: string): Promise<{ ok: boolean; token: string; expires_at: number }> {
  const res = await fetch("/api/ledger/login", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ password }),
  });
  const data = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
  if (!res.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : "Authentication failed.");
  }
  if (data.token) {
    setStoredLedgerToken(data.token);
  }
  return data;
}

export async function ledgerLogout(): Promise<void> {
  setStoredLedgerToken("");
  await fetch("/api/ledger/logout", {
    method: "POST",
    credentials: "same-origin",
  }).catch(() => {});
}

export async function fetchLedgerConfig(): Promise<LedgerConfigResponse> {
  const res = await fetch("/api/ledger/config", {
    method: "GET",
    credentials: "same-origin",
    headers: ledgerHeaders(),
  });
  if (res.status === 401) {
    setStoredLedgerToken("");
    throw new Error("UNAUTHORIZED");
  }
  const data = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
  if (!res.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : `Failed to load config (HTTP ${res.status})`);
  }
  return data;
}

export async function saveLedgerConfig(config: StatesConfigDocument): Promise<LedgerConfigResponse> {
  const res = await fetch("/api/ledger/config", {
    method: "PUT",
    credentials: "same-origin",
    headers: ledgerHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ config }),
  });
  if (res.status === 401) {
    setStoredLedgerToken("");
    throw new Error("UNAUTHORIZED");
  }
  const data = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
  if (!res.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : `Failed to save config (HTTP ${res.status})`);
  }
  return data;
}

export interface AppointmentEndpointSpec {
  key: string;
  tool_name: string;
  label: string;
  description: string;
  default_path: string;
}

export interface LedgerEndpointsResponse {
  ok: boolean;
  endpoints: Record<string, string>;
  specs: AppointmentEndpointSpec[];
  env_file: string;
  updated_at: number;
}

export async function fetchLedgerEndpoints(): Promise<LedgerEndpointsResponse> {
  const res = await fetch("/api/ledger/endpoints", {
    method: "GET",
    credentials: "same-origin",
    headers: ledgerHeaders(),
  });
  if (res.status === 401) {
    setStoredLedgerToken("");
    throw new Error("UNAUTHORIZED");
  }
  const data = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
  if (!res.ok) {
    throw new Error(
      typeof data.detail === "string" ? data.detail : `Failed to load appointment endpoints (HTTP ${res.status})`
    );
  }
  return data;
}

export async function saveLedgerEndpoints(
  endpoints: Record<string, string>
): Promise<LedgerEndpointsResponse> {
  const res = await fetch("/api/ledger/endpoints", {
    method: "PUT",
    credentials: "same-origin",
    headers: ledgerHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ endpoints }),
  });
  if (res.status === 401) {
    setStoredLedgerToken("");
    throw new Error("UNAUTHORIZED");
  }
  const data = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
  if (!res.ok) {
    throw new Error(
      typeof data.detail === "string" ? data.detail : `Failed to save appointment endpoints (HTTP ${res.status})`
    );
  }
  return data;
}
