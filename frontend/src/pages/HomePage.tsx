import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  MessageSquare,
  Mic,
  MicOff,
  Send,
  SlidersHorizontal,
  Square,
  Trash2,
  X,
} from "lucide-react";
import "../holo.css";
import {
  HoloProjectionPanel,
  hasVisualProjection,
} from "../components/HoloProjectionPanel";
import { useVoiceAssistant } from "../hooks/useVoiceAssistant";
import type { ChatMessage, ConversationState } from "../types/conversation";

interface HomePageProps {
  onNavigate?: (path: string) => void;
}

type HoloCoreMode = "idle" | "standby" | "listening" | "thinking" | "speaking" | "error";

const WAVE_BAR_INDICES = Array.from({ length: 24 }, (_, i) => i);

function resolveCoreMode(
  state: ConversationState,
  isMicActive: boolean
): HoloCoreMode {
  if (state === "ERROR") return "error";
  if (state === "SPEAKING") return "speaking";
  if (state === "PROCESSING_SPEECH" || state === "GENERATING_RESPONSE") return "thinking";
  if (state === "STANDBY") return "standby";
  if (state === "LISTENING" || isMicActive) return "listening";
  return "idle";
}

function getCoreStateLabel(mode: HoloCoreMode, vadSpeaking: boolean): string {
  switch (mode) {
    case "standby":
      return vadSpeaking ? "HEARING // WAKE CHECK" : "STANDBY // HEY KASHIPU";
    case "listening":
      return vadSpeaking ? "VOICE DETECTED" : "SILERO VAD // LISTENING";
    case "thinking":
      return "THINKING";
    case "speaking":
      return "SPEAKING";
    case "error":
      return "ERROR RETRY";
    default:
      return "TAP TO SPEAK";
  }
}

function getStatusPillLabel(mode: HoloCoreMode, vadSpeaking: boolean): string {
  switch (mode) {
    case "standby":
      return "STANDBY";
    case "listening":
      return vadSpeaking ? "HEARING" : "LISTENING";
    case "thinking":
      return "THINKING";
    case "speaking":
      return "SPEAKING";
    case "error":
      return "ALERT";
    default:
      return "STANDBY";
  }
}

export const HomePage: React.FC<HomePageProps> = ({ onNavigate }) => {
  const {
    state,
    messages,
    isMicActive,
    vadProb,
    vadSpeaking,
    errorBanner,
    clearError,
    startListening,
    stopListening,
    stopSpeakingAndCancel,
    sendTextMessage,
    respondToCommandApproval,
    clearConversation,
  } = useVoiceAssistant();

  const [inputText, setInputText] = useState("");
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [dismissedProjId, setDismissedProjId] = useState<string | null>(null);
  const [pinnedProjId, setPinnedProjId] = useState<string | null>(null);
  const drawerEndRef = useRef<HTMLDivElement | null>(null);

  const coreMode = resolveCoreMode(state, isMicActive);
  const isBusy =
    state === "PROCESSING_SPEECH" ||
    state === "GENERATING_RESPONSE" ||
    state === "SPEAKING";

  // Find the latest message carrying visual screen data (emails, metrics, HITL approval, terminal output, or draft)
  const latestVisualMsg = useMemo<ChatMessage | null>(() => {
    for (let i = messages.length - 1; i >= 0; i--) {
      if (hasVisualProjection(messages[i])) {
        return messages[i];
      }
    }
    return null;
  }, [messages]);

  // Auto-surface any newly arriving visual message (and clear old dismiss/pin state)
  const lastVisualIdRef = useRef<string | null>(null);
  useEffect(() => {
    const nextId = latestVisualMsg?.id ?? null;
    if (nextId && nextId !== lastVisualIdRef.current) {
      lastVisualIdRef.current = nextId;
      setDismissedProjId(null);
      setPinnedProjId(null);
    } else if (!nextId) {
      lastVisualIdRef.current = null;
      setDismissedProjId(null);
      setPinnedProjId(null);
    }
  }, [latestVisualMsg?.id]);

  // Determine active projection card (pinned from transcript drawer OR latest un-dismissed visual message)
  const activeProjection = useMemo<ChatMessage | null>(() => {
    if (pinnedProjId) {
      const found = messages.find((m) => m.id === pinnedProjId);
      if (found && hasVisualProjection(found)) return found;
    }
    if (!latestVisualMsg) return null;
    if (dismissedProjId === latestVisualMsg.id) {
      // Never hide an active pending command approval until resolved or explicitly dismissed after update
      if (latestVisualMsg.commandApproval?.status === "pending") {
        return latestVisualMsg;
      }
      return null;
    }
    return latestVisualMsg;
  }, [messages, latestVisualMsg, dismissedProjId, pinnedProjId]);

  // Latest caption to show cleanly beneath the reactor core
  const latestMsg = messages.length > 0 ? messages[messages.length - 1] : null;
  const captionText = useMemo(() => {
    if (!latestMsg) return "";
    // If this exact message is already expanded as a full Draft/Email card, show a short clean caption
    if (activeProjection && activeProjection.id === latestMsg.id && latestMsg.n8nResult) {
      return latestMsg.text.split("\n")[0] || latestMsg.text;
    }
    if (latestMsg.text.length > 260) {
      return `${latestMsg.text.slice(0, 260).trim()}…`;
    }
    return latestMsg.text;
  }, [latestMsg, activeProjection]);

  useEffect(() => {
    if (drawerOpen) {
      drawerEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [drawerOpen, messages]);

  const handleToggleMic = () => {
    if (isMicActive) {
      void stopListening();
    } else {
      void startListening();
    }
  };

  const handleSendText = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = inputText.trim();
    if (!trimmed) return;
    setInputText("");
    void sendTextMessage(trimmed);
  };

  const handleOpenFeatures = () => {
    if (onNavigate) {
      onNavigate("/features");
    } else {
      window.location.href = "/features";
    }
  };

  const handleDismissProjection = () => {
    setPinnedProjId(null);
    if (latestVisualMsg) {
      setDismissedProjId(latestVisualMsg.id);
    }
  };

  return (
    <div
      className="holo-page"
      data-state={coreMode}
      data-vad={vadSpeaking ? "true" : "false"}
    >
      {/* Holographic Background Layers (from reference.html) */}
      <div className="holo-backdrop" aria-hidden="true">
        <div className="holo-grid" />
        <div className="holo-scanlines" />
        <div className="holo-vignette" />
      </div>

      <div className="holo-shell">
        {/* TOP COMPACT HUD HEADER */}
        <header className="holo-header holo-glass">
          <div className="holo-corner tl" />
          <div className="holo-corner tr" />
          <div className="holo-corner bl" />
          <div className="holo-corner br" />

          <div className="holo-brand">
            <div className="holo-emblem" aria-hidden="true">
              <span className="holo-emblem-ring" />
              <span className="holo-emblem-core" />
            </div>
            <div className="holo-brand-text">
              <h1 className="holo-title">
                HIRANYAKASHIPU
              </h1>
              <p className="holo-subtitle">LOCAL TAMIL VOICE AI • HOLOGRAPHIC INTERFACE</p>
            </div>
          </div>

          <div className="holo-header-actions">
            <div className="holo-status-pill holo-hide-xs" role="status" aria-live="polite">
              <span className="holo-pulse-dot" aria-hidden="true" />
              <span>{getStatusPillLabel(coreMode, vadSpeaking)}</span>
            </div>

            <button
              type="button"
              className="holo-btn"
              onClick={() => setDrawerOpen(true)}
              title="Open conversation transcript"
              aria-label="Open conversation transcript"
            >
              <MessageSquare size={14} aria-hidden="true" />
              <span className="holo-hide-xs">LOG</span>
              {messages.length > 0 && (
                <span className="holo-badge-count">{messages.length}</span>
              )}
            </button>

            <button
              type="button"
              className="holo-btn"
              onClick={handleOpenFeatures}
              title="Open Features & n8n Webhooks"
            >
              <SlidersHorizontal size={14} aria-hidden="true" />
              <span className="holo-hide-xs">FEATURES</span>
            </button>
          </div>
        </header>

        {/* ADAPTIVE CENTER STAGE: Light single core by default; animates open projection panel only when AI has screen info */}
        <main className={`holo-stage-grid ${activeProjection ? "has-projection" : ""}`}>
          <section className="holo-core-column">
            <div className="holo-reticle">
              <span className="holo-reticle-label tl">CORE // HIRANYA</span>
              <span className="holo-reticle-label tr">MODE // LOCAL</span>
              <span className="holo-reticle-label bl">VAD // SILERO</span>
              <span className="holo-reticle-label br">TTS // NINADA</span>

              {/* Clickable Multi-Layered Iron Man Hologram Core */}
              <button
                type="button"
                className="holo-core-trigger"
                onClick={handleToggleMic}
                aria-label={isMicActive ? "Stop voice microphone" : "Activate voice microphone"}
                title={isMicActive ? "Tap to stop listening" : "Tap to start speaking"}
              >
                <div className="holo-glow-aura" />
                <div className="holo-ring ring-outer" />
                <div className="holo-ring ring-ticks" />
                <div className="holo-ring ring-arc-1" />
                <div className="holo-ring ring-arc-2" />
                <div className="holo-ring ring-inner" />
                <div className="holo-ring ring-orbit">
                  <span className="holo-orbit-node n1" />
                  <span className="holo-orbit-node n2" />
                  <span className="holo-orbit-node n3" />
                </div>

                <div className="reactor-core">
                  <div className="reactor-iris" />
                  <div className="holo-core-label">
                    <span className="holo-core-state">
                      {getCoreStateLabel(coreMode, vadSpeaking)}
                    </span>
                  </div>
                </div>
              </button>

              {/* 24-Bar Holographic Waveform */}
              <div className="holo-waveform" aria-hidden="true">
                {WAVE_BAR_INDICES.map((idx) => {
                  const centerBias = 1 - Math.abs(idx - 11.5) / 13;
                  const liveBoost =
                    coreMode === "listening" && vadProb > 0.05
                      ? Math.round(8 + vadProb * 28 * centerBias)
                      : undefined;
                  return (
                    <span
                      key={idx}
                      className="holo-bar"
                      style={liveBoost ? { height: `${liveBoost}px`, animation: "none" } : undefined}
                    />
                  );
                })}
              </div>
            </div>

            {/* Minimal Live Subtitle Projection (light & animated) */}
            <div className="holo-caption-card holo-glass" aria-live="polite">
              <div className="holo-corner tl" />
              <div className="holo-corner tr" />
              <div className="holo-corner bl" />
              <div className="holo-corner br" />
              <div className="holo-caption-label">
                <span>
                  {coreMode === "standby"
                    ? "STANDBY — SAY \"HEY HIRANYAKASHIPU\" OR \"KASHIPU\" TO WAKE"
                    : latestMsg
                      ? latestMsg.role === "user"
                        ? "USER VOICE INPUT"
                        : "HOLOGRAPHIC VOICE PROJECTION"
                      : "VOICE STANDBY"}
                </span>
              </div>
              {captionText ? (
                <p key={latestMsg?.id} className="holo-caption-text">
                  {captionText}
                  {latestMsg?.streaming && <span className="holo-cursor">▍</span>}
                </p>
              ) : (
                <p className="holo-caption-hint">
                  வணக்கம்! பேச கோர் அல்லது மைக் பொத்தானை அழுத்தவும்.
                </p>
              )}
            </div>
          </section>

          {/* ON-DEMAND ANIMATED AI PROJECTION PANEL (only mounted when AI populates visual info!) */}
          {activeProjection && (
            <HoloProjectionPanel
              message={activeProjection}
              onDismiss={handleDismissProjection}
              onCommandApproval={(approvalId, decision) => {
                void respondToCommandApproval(approvalId, decision);
              }}
            />
          )}
        </main>

        {/* SLIM BOTTOM COMMAND & VOICE DOCK */}
        <footer className="holo-dock holo-glass">
          <div className="holo-corner tl" />
          <div className="holo-corner tr" />
          <div className="holo-corner bl" />
          <div className="holo-corner br" />

          {errorBanner && (
            <div className="holo-error-bar" role="alert">
              <span>{errorBanner}</span>
              <button
                type="button"
                className="holo-btn holo-btn-ghost"
                onClick={clearError}
                aria-label="Dismiss error"
              >
                <X size={13} />
              </button>
            </div>
          )}

          <form className="holo-console-row" onSubmit={handleSendText}>
            <input
              type="text"
              className="holo-input"
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              placeholder="தமிழில் அல்லது ஆங்கிலத்தில் கேளுங்கள்..."
              aria-label="Type a message or command"
            />
            <button
              type="submit"
              className="holo-btn holo-btn-primary"
              disabled={!inputText.trim()}
            >
              <Send size={14} aria-hidden="true" />
              <span>SEND</span>
            </button>
            <button
              type="button"
              className={`holo-btn ${isMicActive ? "holo-btn-active" : "holo-btn-primary"}`}
              onClick={handleToggleMic}
            >
              {isMicActive ? <MicOff size={14} aria-hidden="true" /> : <Mic size={14} aria-hidden="true" />}
              <span>{isMicActive ? "STOP MIC" : "MIC"}</span>
            </button>
            {isBusy && (
              <button
                type="button"
                className="holo-btn holo-btn-danger"
                onClick={stopSpeakingAndCancel}
                title="Interrupt AI response"
              >
                <Square size={13} aria-hidden="true" />
                <span>STOP</span>
              </button>
            )}
          </form>
        </footer>
      </div>

      {/* ON-DEMAND SLIDE-OVER TRANSCRIPT DRAWER (hidden by default so screen stays ultra-light) */}
      {drawerOpen && (
        <>
          <div
            className="holo-drawer-scrim"
            onClick={() => setDrawerOpen(false)}
            aria-hidden="true"
          />
          <aside
            className="holo-drawer holo-glass"
            role="dialog"
            aria-label="Conversation transcript"
          >
            <div className="holo-corner tl" />
            <div className="holo-corner tr" />
            <div className="holo-corner bl" />
            <div className="holo-corner br" />

            <div className="holo-panel-head">
              <div className="holo-panel-title-wrap">
                <span className="holo-panel-code">LOG</span>
                <h2 className="holo-panel-title">TRANSCRIPT</h2>
              </div>
              <div className="holo-panel-head-right">
                {messages.length > 0 && (
                  <button
                    type="button"
                    className="holo-btn holo-btn-danger"
                    onClick={() => {
                      clearConversation();
                      setDismissedProjId(null);
                      setPinnedProjId(null);
                    }}
                    title="Clear conversation"
                  >
                    <Trash2 size={13} />
                    <span>CLEAR</span>
                  </button>
                )}
                <button
                  type="button"
                  className="holo-btn holo-btn-ghost"
                  onClick={() => setDrawerOpen(false)}
                  aria-label="Close transcript"
                >
                  <X size={15} />
                </button>
              </div>
            </div>

            {messages.length === 0 ? (
              <div className="holo-drawer-empty">
                <span>இன்னும் உரையாடல் எதுவும் இல்லை.</span>
                <span style={{ fontSize: "0.78rem", opacity: 0.7 }}>
                  Start speaking or type a message below.
                </span>
              </div>
            ) : (
              <div className="holo-drawer-feed">
                {messages.map((msg) => {
                  const canProject = hasVisualProjection(msg);
                  return (
                    <div key={msg.id} className={`holo-msg-block ${msg.role}`}>
                      <div className="holo-msg-meta">
                        <span>{msg.role === "user" ? "USER" : "HIRANYAKASHIPU"}</span>
                        <span>
                          {new Date(msg.timestamp).toLocaleTimeString([], {
                            hour: "2-digit",
                            minute: "2-digit",
                          })}
                        </span>
                      </div>
                      <p className="holo-msg-text">{msg.text}</p>
                      {canProject && (
                        <div style={{ marginTop: 8 }}>
                          <button
                            type="button"
                            className="holo-btn"
                            onClick={() => {
                              setPinnedProjId(msg.id);
                              setDismissedProjId(null);
                              setDrawerOpen(false);
                            }}
                          >
                            SHOW ON HUD
                          </button>
                        </div>
                      )}
                    </div>
                  );
                })}
                <div ref={drawerEndRef} />
              </div>
            )}
          </aside>
        </>
      )}
    </div>
  );
};
