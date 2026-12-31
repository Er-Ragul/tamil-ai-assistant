import React, { useEffect, useRef } from "react";
import { User, Bot } from "lucide-react";
import type { ChatMessage } from "../types/conversation";

interface TranscriptViewProps {
  messages: ChatMessage[];
  callEnded?: boolean;
}

export const TranscriptView: React.FC<TranscriptViewProps> = ({ messages, callEnded = false }) => {
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, callEnded]);

  if (messages.length === 0) {
    return (
      <div className="transcript-empty">
        <div className="empty-badge" aria-hidden="true">
          <Bot size={24} />
        </div>
        <p className="empty-ta">வணக்கம்! பேச மைக் பொத்தானை அழுத்தவும்.</p>
        <p className="empty-en">Tap the microphone below to start a call.</p>
      </div>
    );
  }

  return (
    <div className="transcript-list" role="log" aria-live="polite">
      {messages.map((msg) => (
        <div key={msg.id} className={`msg-row ${msg.role}`}>
          <div className="msg-avatar" aria-hidden="true">
            {msg.role === "user" ? <User size={16} /> : <Bot size={16} />}
          </div>
          <div className="msg-bubble">
            <div className="msg-text">
              {msg.text}
              {msg.streaming && <span className="typing-cursor">▍</span>}
            </div>
            <div className="msg-footer">
              <span className="msg-time">
                {new Date(msg.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
              </span>
            </div>
          </div>
        </div>
      ))}
      {callEnded && (
        <div className="call-ended-divider" role="status">
          <span>Call ended · Tap mic for a new call</span>
        </div>
      )}
      <div ref={endRef} />
    </div>
  );
};
