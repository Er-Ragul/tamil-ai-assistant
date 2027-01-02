import React from "react";
import { Mic, MicOff, Loader2, Volume2 } from "lucide-react";
import type { ConversationState } from "../types/conversation";

interface MicOrbProps {
  state: ConversationState;
  isMicActive: boolean;
  vadSpeaking: boolean;
  onToggleMic: () => void;
}

const STATE_HINT: Record<ConversationState, string> = {
  IDLE: "பேச மைக் அழுத்தவும் · Tap mic to start call",
  STANDBY: "Standby — பேச Hey Hiranyakashipu இல்ல Kashipu சொல்லுங்க",
  LISTENING: "கேட்டுட்டு இருக்கேங்க...",
  PROCESSING_SPEECH: "கேட்டதை புரிஞ்சுக்கிறேன்...",
  GENERATING_RESPONSE: "பதில் தயாராகுது...",
  SPEAKING: "பேசிட்டு இருக்கேங்க...",
  ERROR: "மறுபடியும் try பண்ணுங்க · Tap to retry",
};

export const MicOrb: React.FC<MicOrbProps> = ({
  state,
  isMicActive,
  vadSpeaking,
  onToggleMic,
}) => {
  const isBusy = state === "PROCESSING_SPEECH" || state === "GENERATING_RESPONSE";
  const isSpeaking = state === "SPEAKING";

  return (
    <div className="mic-orb-wrapper">
      <div className={`mic-orb-rings state-${state.toLowerCase()} ${vadSpeaking ? "speech-detected" : ""}`}>
        <button
          type="button"
          className={`mic-orb-btn state-${state.toLowerCase()} ${isMicActive ? "mic-on" : "mic-off"}`}
          onClick={onToggleMic}
          aria-label={isMicActive ? "End call and mute microphone" : "Start call and unmute microphone"}
          aria-pressed={isMicActive}
        >
          {isBusy ? (
            <Loader2 className="orb-icon spin" size={32} />
          ) : isSpeaking ? (
            <Volume2 className="orb-icon pulse-icon" size={32} />
          ) : isMicActive ? (
            <Mic className="orb-icon" size={32} />
          ) : (
            <MicOff className="orb-icon" size={30} />
          )}
        </button>
      </div>
      <p className="mic-hint">{STATE_HINT[state]}</p>
    </div>
  );
};
