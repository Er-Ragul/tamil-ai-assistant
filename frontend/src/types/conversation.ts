export type ConversationState =
  | "IDLE"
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

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  timestamp: number;
  audioUrl?: string;
  metrics?: TimingMetrics;
  streaming?: boolean;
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
  ttsEmotionId: number; // 4=CONV, 0=ALEXA, 8=HAPPY, 3=BOOK, 10=NEWS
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
  llmMaxTokens: 160,
  llmTemperature: 0.6,
  executionProvider: "wasm",
  ttsExecutionMode: "backend-onnx",
  ttsEmotionId: 4,
  lowMemoryMode: false,
  showDiagnostics: false,
};
