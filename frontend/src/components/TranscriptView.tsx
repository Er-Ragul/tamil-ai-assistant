import React, { useEffect, useRef } from "react";
import { User, Bot, Cpu, ShieldAlert, Check, X, Terminal, Webhook } from "lucide-react";
import type { ChatMessage } from "../types/conversation";

interface TranscriptViewProps {
  messages: ChatMessage[];
  callEnded?: boolean;
  onCommandApproval?: (approvalId: string, decision: "approve" | "reject") => void;
}

const CATEGORY_LABELS: Record<string, string> = {
  directory_operation: "Directory Operation",
  package_installation: "Package Installation",
  system_command: "System Command",
};

export const TranscriptView: React.FC<TranscriptViewProps> = ({
  messages,
  callEnded = false,
  onCommandApproval,
}) => {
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

            {msg.systemMetrics?.data && (
              <div className="ops-card ops-card-metrics" aria-label="Autonomous read-only system metrics">
                <div className="ops-card-head">
                  <Cpu size={14} aria-hidden="true" />
                  <span>Autonomous Read-Only · System Metrics</span>
                </div>
                <div className="ops-metrics-grid">
                  {msg.systemMetrics.data.datetime && (
                    <div className="ops-metric-chip">
                      <span className="ops-metric-label">Date &amp; Time</span>
                      <span className="ops-metric-val">
                        {msg.systemMetrics.data.datetime.human_date} · {msg.systemMetrics.data.datetime.time_12h}
                      </span>
                    </div>
                  )}
                  {msg.systemMetrics.data.cpu && (
                    <div className="ops-metric-chip">
                      <span className="ops-metric-label">CPU</span>
                      <span className="ops-metric-val">
                        {msg.systemMetrics.data.cpu.usage_percent}% ({msg.systemMetrics.data.cpu.cores_logical} cores)
                      </span>
                    </div>
                  )}
                  {msg.systemMetrics.data.ram && (
                    <div className="ops-metric-chip">
                      <span className="ops-metric-label">RAM</span>
                      <span className="ops-metric-val">
                        {msg.systemMetrics.data.ram.used_gb} / {msg.systemMetrics.data.ram.total_gb} GB (
                        {msg.systemMetrics.data.ram.usage_percent}%)
                      </span>
                    </div>
                  )}
                  {msg.systemMetrics.data.disk && (
                    <div className="ops-metric-chip">
                      <span className="ops-metric-label">Disk ({msg.systemMetrics.data.disk.path})</span>
                      <span className="ops-metric-val">
                        {msg.systemMetrics.data.disk.free_gb} GB free / {msg.systemMetrics.data.disk.total_gb} GB
                      </span>
                    </div>
                  )}
                </div>
              </div>
            )}

            {msg.commandApproval && (
              <div
                className={`ops-card ops-card-approval ops-status-${msg.commandApproval.status}`}
                aria-label="Human-in-the-loop command approval"
              >
                <div className="ops-card-head">
                  <ShieldAlert size={14} aria-hidden="true" />
                  <span>
                    Human-in-the-Loop · {CATEGORY_LABELS[msg.commandApproval.category] || "System Command"}
                  </span>
                  <span className={`ops-status-badge status-${msg.commandApproval.status}`}>
                    {msg.commandApproval.status === "pending"
                      ? "Approval Required"
                      : msg.commandApproval.status === "executed"
                        ? "Executed"
                        : msg.commandApproval.status === "rejected"
                          ? "Cancelled"
                          : msg.commandApproval.status}
                  </span>
                </div>
                <p className="ops-action-summary">{msg.commandApproval.action_summary}</p>
                <pre className="ops-cmd-code">
                  <code>$ {msg.commandApproval.command}</code>
                </pre>
                {msg.commandApproval.status === "pending" && onCommandApproval && (
                  <div className="ops-approval-actions">
                    <button
                      type="button"
                      className="ops-btn ops-btn-approve"
                      onClick={() => onCommandApproval(msg.commandApproval!.approval_id, "approve")}
                    >
                      <Check size={14} aria-hidden="true" />
                      <span>Approve &amp; Run</span>
                    </button>
                    <button
                      type="button"
                      className="ops-btn ops-btn-reject"
                      onClick={() => onCommandApproval(msg.commandApproval!.approval_id, "reject")}
                    >
                      <X size={14} aria-hidden="true" />
                      <span>Cancel</span>
                    </button>
                  </div>
                )}
              </div>
            )}

            {msg.commandResult && (
              <div className="ops-card ops-card-result" aria-label="Command execution output">
                <div className="ops-card-head">
                  <Terminal size={14} aria-hidden="true" />
                  <span>
                    Execution Output · exit {msg.commandResult.exit_code ?? "?"}
                  </span>
                </div>
                <pre className="ops-cmd-code">
                  <code>
                    $ {msg.commandResult.command}
                    {msg.commandResult.stdout ? `\n${msg.commandResult.stdout}` : ""}
                    {msg.commandResult.stderr ? `\n[stderr] ${msg.commandResult.stderr}` : ""}
                  </code>
                </pre>
              </div>
            )}

            {msg.n8nResult && (
              <div className="ops-card ops-card-metrics" aria-label="n8n webhook automation result">
                <div className="ops-card-head">
                  <Webhook size={14} aria-hidden="true" />
                  <span>
                    n8n · {msg.n8nResult.display_name || msg.n8nResult.tool} ({msg.n8nResult.channel}/
                    {msg.n8nResult.action})
                  </span>
                  <span
                    className={`ops-status-badge ${msg.n8nResult.ok ? "status-executed" : "status-failed"}`}
                  >
                    {msg.n8nResult.ok ? `${msg.n8nResult.count ?? 0} items` : msg.n8nResult.status}
                  </span>
                </div>
                {msg.n8nResult.items && msg.n8nResult.items.length > 0 ? (
                  <div style={{ display: "grid", gap: 6 }}>
                    {msg.n8nResult.items.slice(0, 5).map((item, i) => (
                      <div key={item.id || i} className="ops-metric-chip">
                        <span className="ops-metric-label">
                          {item.from || item.sender || `Item ${i + 1}`}
                        </span>
                        <span className="ops-metric-val">
                          {item.subject || item.title || item.text || "(No subject)"}
                        </span>
                        {item.snippet && (
                          <span style={{ fontSize: 11.5, color: "var(--on-surface-variant)" }}>
                            {item.snippet}
                          </span>
                        )}
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="ops-action-summary" style={{ marginBottom: 0 }}>
                    {msg.n8nResult.summary || msg.n8nResult.error || "Completed."}
                  </p>
                )}
              </div>
            )}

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
