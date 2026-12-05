import React from "react";
import { Mic, MicOff, Square, Loader2, Volume2, AlertTriangle } from "lucide-react";
import type { ConversationState } from "../types/conversation";

interface MicOrbProps {
  state: ConversationState;
  isMicActive: boolean;
  vadProb: number;
  vadSpeaking: boolean;
  onToggleMic: () => void;
  onStopSpeaking: () => void;
}

const STATE_LABELS: Record<ConversationState, { ta: string; en: string }> = {
  IDLE: { ta: "பேச மைக் பொத்தானை அழுத்தவும்", en: "Tap microphone to speak Tamil" },
  LISTENING: { ta: "கேட்டுக் கொண்டிருக்கிறேன்...", en: "Listening (Silero VAD active)" },
  PROCESSING_SPEECH: { ta: "தமிழ் பேச்சை உரையாக மாற்றுகிறேன்...", en: "Transcribing speech (Parakeet-Tamil-Kili INT8)" },
  GENERATING_RESPONSE: { ta: "பதில் உருவாக்குகிறேன்...", en: "Thinking locally (Gemma 4 E2B)" },
  SPEAKING: { ta: "பேசுகிறேன்... குறுக்கிட அழுத்தவும்", en: "Speaking Tamil / Tanglish (Ninada 24 kHz)" },
  ERROR: { ta: "பிழை ஏற்பட்டது — மீண்டும் முயற்சிக்கவும்", en: "Error — tap to retry" },
};

export const MicOrb: React.FC<MicOrbProps> = ({
  state,
  isMicActive,
  vadProb,
  vadSpeaking,
  onToggleMic,
  onStopSpeaking,
}) => {
  const label = STATE_LABELS[state];
  const isBusy = state === "PROCESSING_SPEECH" || state === "GENERATING_RESPONSE";
  const isSpeaking = state === "SPEAKING";

  const handlePrimaryClick = () => {
    if (isSpeaking) {
      onStopSpeaking();
      return;
    }
    onToggleMic();
  };

  return (
    <div className="mic-orb-wrapper">
      <div className={`mic-orb-rings state-${state.toLowerCase()} ${vadSpeaking ? "speech-detected" : ""}`}>
        <button
          type="button"
          className={`mic-orb-btn state-${state.toLowerCase()}`}
          onClick={handlePrimaryClick}
          aria-label={isSpeaking ? "Stop speaking" : isMicActive ? "Stop listening" : "Start listening"}
        >
          {isBusy ? (
            <Loader2 className="orb-icon spin" size={38} />
          ) : isSpeaking ? (
            <Volume2 className="orb-icon pulse-icon" size={38} />
          ) : state === "ERROR" ? (
            <AlertTriangle className="orb-icon" size={38} />
          ) : isMicActive ? (
            <Mic className="orb-icon" size={38} />
          ) : (
            <MicOff className="orb-icon" size={36} />
          )}
        </button>
      </div>

      <div className="mic-status-text">
        <span className={`state-pill state-${state.toLowerCase()}`}>{state}</span>
        <p className="status-ta">{label.ta}</p>
        <p className="status-en">{label.en}</p>
      </div>

      {isMicActive && (
        <div className="vad-meter" title="Silero VAD speech probability">
          <span className="vad-meter-label">VAD</span>
          <div className="vad-meter-track">
            <div
              className={`vad-meter-fill ${vadSpeaking ? "active" : ""}`}
              style={{ width: `${Math.min(100, Math.round(vadProb * 100))}%` }}
            />
          </div>
          <span className="vad-meter-val">{Math.round(vadProb * 100)}%</span>
        </div>
      )}

      {(isSpeaking || isBusy) && (
        <button type="button" className="stop-speaking-btn" onClick={onStopSpeaking}>
          <Square size={15} />
          <span>{isSpeaking ? "நிறுத்து (Stop Speaking)" : "ரத்து செய் (Cancel)"}</span>
        </button>
      )}
    </div>
  );
};
