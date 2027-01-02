export type ConversationState =
  | "IDLE"
  | "STANDBY"
  | "LISTENING"
  | "PROCESSING_SPEECH"
  | "GENERATING_RESPONSE"
  | "SPEAKING"
  | "ERROR";

export type ModelStatusValue =
  | "not_downloaded"
  | "downloading"
  | "loading"
  | "ready"
  | "error";

export interface ModelStatusItem {
  id: string;
  display_name: string;
  role: string;
  repo_id: string;
  revision: string;
  license: string;
  runtime: string;
  status: ModelStatusValue;
  downloaded: boolean;
  loaded_in_memory: boolean;
  expected_size_mb: number;
  downloaded_size_mb: number;
  missing_files: string[];
  error: string | null;
  notes: string;
  extra: Record<string, unknown>;
}

export interface MemorySnapshot {
  process_rss_mb: number;
  process_vms_mb: number;
  system_total_mb: number;
  system_available_mb: number;
  system_used_percent: number;
  low_memory_mode: boolean;
}

export interface ModelsStatusResponse {
  models: Record<string, ModelStatusItem>;
  memory: MemorySnapshot;
}

export interface TimingMetrics {
  vadDetectionMs?: number;
  sttRecognitionMs?: number;
  llmFirstTokenMs?: number;
  llmCompletionMs?: number;
  ttsGenerationMs?: number;
  endToEndMs?: number;
  audioDurationS?: number;
  ttsBackend?: "browser-onnx" | "backend-onnx";
}

export interface SystemToolResultPayload {
  ok: boolean;
  tool: string;
  execution_mode: "autonomous_read_only" | string;
  requires_approval: boolean;
  requested_metrics?: string[];
  data?: {
    datetime?: {
      date: string;
      human_date: string;
      day_of_week: string;
      day_of_week_ta?: string;
      time_12h: string;
      time_24h: string;
      timezone: string;
    };
    cpu?: {
      usage_percent: number;
      cores_logical: number;
      cores_physical: number;
      load_avg_1m?: number | null;
    };
    ram?: {
      total_gb: number;
      used_gb: number;
      available_gb: number;
      usage_percent: number;
    };
    disk?: {
      path: string;
      total_gb: number;
      used_gb: number;
      free_gb: number;
      usage_percent: number;
    };
  };
  duration_ms?: number;
  error?: string | null;
}

export interface CommandApprovalPayload {
  approval_id: string;
  session_id?: string;
  command: string;
  action_summary: string;
  category: "system_command" | "directory_operation" | "package_installation" | string;
  working_dir?: string;
  execution_mode: "human_in_the_loop" | string;
  requires_approval: boolean;
  status: "pending" | "executed" | "failed" | "rejected" | "expired" | string;
  expires_in_seconds?: number;
  exit_code?: number | null;
  stdout?: string;
  stderr?: string;
}

export interface CommandExecutionResultPayload {
  ok: boolean;
  tool: string;
  execution_mode: "human_in_the_loop" | string;
  approval_id: string;
  command: string;
  action_summary: string;
  category: string;
  exit_code: number | null;
  stdout: string;
  stderr: string;
  timed_out?: boolean;
  duration_ms?: number;
  error?: string | null;
}

export interface N8nToolResultPayload {
  schema_version?: string;
  ok: boolean;
  request_id?: string;
  tool: string;
  display_name?: string;
  channel: string;
  action: string;
  status: string;
  summary?: string;
  count?: number;
  items?: Array<{
    id?: string;
    from?: string;
    sender?: string;
    to?: string;
    cc?: string;
    bcc?: string;
    subject?: string;
    title?: string;
    snippet?: string;
    text?: string;
    timestamp?: string;
    unread?: boolean;
  }>;
  data?: Record<string, unknown>;
  duration_ms?: number;
  execution_mode?: string;
  error?: string | null;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  timestamp: number;
  audioUrl?: string;
  metrics?: TimingMetrics;
  streaming?: boolean;
  clarification?: boolean;
  systemMetrics?: SystemToolResultPayload;
  commandApproval?: CommandApprovalPayload;
  commandResult?: CommandExecutionResultPayload;
  n8nResult?: N8nToolResultPayload;
}

export interface AppSettings {
  vadThreshold: number; // 0.2 - 0.9
  minSpeechDurationMs: number; // 150 - 800
  silenceDurationMs: number; // 400 - 2000
  noiseGateEnabled: boolean;
  highPassFilterEnabled: boolean;
  voicePlaybackEnabled: boolean;
  llmMaxTokens: number; // 64 - 384
  llmTemperature: number; // 0.1 - 1.2
  executionProvider: "wasm" | "webgpu";
  ttsExecutionMode: "browser-onnx" | "backend-onnx";
  ttsSpeakerId: number; // 0 = Female (default), 1 = Male (Ninada v5.1.2 24 kHz)
  ttsEmotionId: number; // 0 = Fast Real-Time Mobile iSTFTNet, 1 = Studio HiFi-GAN v1 (default)
  ttsLengthScale: number; // 0.80 - 1.45 (1.00 = normal speed)
  ttsVolumeBoost: number; // 1.0 - 3.0 (1.8 = 180% default WebRTC/WebAudio boost)
  lowMemoryMode: boolean;
  showDiagnostics: boolean;
}

export const DEFAULT_APP_SETTINGS: AppSettings = {
  vadThreshold: 0.5,
  minSpeechDurationMs: 250,
  silenceDurationMs: 750,
  noiseGateEnabled: true,
  highPassFilterEnabled: true,
  voicePlaybackEnabled: true,
  llmMaxTokens: 140,
  llmTemperature: 0.15,
  executionProvider: "wasm",
  ttsExecutionMode: "backend-onnx",
  ttsSpeakerId: 0, // 0 = Female (default), 1 = Male
  ttsEmotionId: 1, // 0 = Fast Mobile iSTFTNet, 1 = Studio HiFi-GAN v1 (rich & clear voice, default)
  ttsLengthScale: 1.176, // Derived from .env TTS_VOICE_SPEED (0.85 default -> 1.176)
  ttsVolumeBoost: 1.8,
  lowMemoryMode: false,
  showDiagnostics: false,
};
