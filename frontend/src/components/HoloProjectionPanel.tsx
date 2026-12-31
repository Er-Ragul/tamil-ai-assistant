import React, { useState } from "react";
import {
  Check,
  Copy,
  Cpu,
  FileText,
  Mail,
  ShieldAlert,
  Terminal,
  Webhook,
  X,
} from "lucide-react";
import type { ChatMessage } from "../types/conversation";

interface HoloProjectionPanelProps {
  message: ChatMessage;
  onDismiss: () => void;
  onCommandApproval: (approvalId: string, decision: "approve" | "reject") => void;
}

const CATEGORY_LABELS: Record<string, string> = {
  directory_operation: "Directory Operation",
  package_installation: "Package Installation",
  system_command: "System Command",
};

/** Clean email sender display string like `Google Play <noreply@google.com>` -> `Google Play`. */
function formatSender(raw?: string): string {
  if (!raw) return "Unknown Sender";
  const cleaned = raw.replace(/<[^>]+>/g, "").replace(/["']/g, "").trim();
  return cleaned || raw;
}

/** Detect whether an assistant text reply is a structured draft (email / leave letter) worth showing on screen. */
export function isDraftMessage(msg: ChatMessage): boolean {
  if (msg.role !== "assistant" || msg.streaming) return false;
  if (msg.n8nResult || msg.systemMetrics || msg.commandApproval || msg.commandResult) return false;
  const t = (msg.text || "").trim();
  if (t.length < 90) return false;
  return /\bsubject\s*:|dear\s+|லீவ்\s*லெட்டர்|விண்ணப்பம்|draft\s*:/i.test(t);
}

/** Return true if a ChatMessage contains visual information the AI should project onto the HUD screen. */
export function hasVisualProjection(msg: ChatMessage): boolean {
  return Boolean(
    msg.n8nResult ||
      msg.systemMetrics?.data ||
      msg.commandApproval ||
      msg.commandResult ||
      isDraftMessage(msg)
  );
}

export const HoloProjectionPanel: React.FC<HoloProjectionPanelProps> = ({
  message,
  onDismiss,
  onCommandApproval,
}) => {
  const [copied, setCopied] = useState(false);

  const handleCopy = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard API unavailable over insecure context
    }
  };

  // 1. Human-in-the-Loop Command / n8n Write Approval Card (highest priority)
  if (message.commandApproval) {
    const appr = message.commandApproval;
    const isPending = appr.status === "pending";
    const badgeClass =
      appr.status === "executed"
        ? "status-ok"
        : appr.status === "rejected" || appr.status === "failed"
          ? "status-err"
          : "status-warn";
    const statusLabel =
      appr.status === "pending"
        ? "APPROVAL REQUIRED"
        : appr.status === "executed"
          ? "EXECUTED"
          : appr.status === "rejected"
            ? "CANCELLED"
            : appr.status.toUpperCase();

    return (
      <section
        key={`proj-${message.id}`}
        className="holo-projection holo-glass"
        aria-label="Command Approval Projection"
      >
        <div className="holo-corner tl" />
        <div className="holo-corner tr" />
        <div className="holo-corner bl" />
        <div className="holo-corner br" />

        <div className="holo-panel-head">
          <div className="holo-panel-title-wrap">
            <span className="holo-panel-code">HITL</span>
            <h2 className="holo-panel-title">
              {CATEGORY_LABELS[appr.category] || "ACTION APPROVAL"}
            </h2>
          </div>
          <div className="holo-panel-head-right">
            <span className={`holo-pill-badge ${badgeClass}`}>{statusLabel}</span>
            <button
              type="button"
              className="holo-btn holo-btn-ghost"
              onClick={onDismiss}
              title="Close projection"
              aria-label="Close projection"
            >
              <X size={14} />
            </button>
          </div>
        </div>

        <div className="holo-projection-body">
          <div className="holo-item-card" style={{ "--stagger": 0 } as React.CSSProperties}>
            <div className="holo-item-top">
              <span className="holo-item-sender">
                <ShieldAlert size={13} style={{ verticalAlign: "-2px", marginRight: 6 }} />
                PROPOSED OPERATION
              </span>
            </div>
            <div className="holo-item-subject">{appr.action_summary}</div>
            <pre className="holo-code-box">
              <code>$ {appr.command}</code>
            </pre>
            {isPending && (
              <div className="holo-approval-actions">
                <button
                  type="button"
                  className="holo-btn holo-btn-approve"
                  onClick={() => onCommandApproval(appr.approval_id, "approve")}
                >
                  <Check size={14} />
                  <span>APPROVE &amp; RUN</span>
                </button>
                <button
                  type="button"
                  className="holo-btn holo-btn-danger"
                  onClick={() => onCommandApproval(appr.approval_id, "reject")}
                >
                  <X size={14} />
                  <span>CANCEL</span>
                </button>
              </div>
            )}
          </div>
        </div>
      </section>
    );
  }

  // 2. Command Execution Output Card
  if (message.commandResult) {
    const res = message.commandResult;
    const ok = res.ok && (res.exit_code === 0 || res.exit_code === null);
    return (
      <section
        key={`proj-${message.id}`}
        className="holo-projection holo-glass"
        aria-label="Command Output Projection"
      >
        <div className="holo-corner tl" />
        <div className="holo-corner tr" />
        <div className="holo-corner bl" />
        <div className="holo-corner br" />

        <div className="holo-panel-head">
          <div className="holo-panel-title-wrap">
            <span className="holo-panel-code">TERM</span>
            <h2 className="holo-panel-title">EXECUTION OUTPUT</h2>
          </div>
          <div className="holo-panel-head-right">
            <span className={`holo-pill-badge ${ok ? "status-ok" : "status-err"}`}>
              EXIT {res.exit_code ?? "?"}
            </span>
            <button
              type="button"
              className="holo-btn holo-btn-ghost"
              onClick={onDismiss}
              title="Close projection"
              aria-label="Close projection"
            >
              <X size={14} />
            </button>
          </div>
        </div>

        <div className="holo-projection-body">
          <div className="holo-item-card" style={{ "--stagger": 0 } as React.CSSProperties}>
            <div className="holo-item-sender">
              <Terminal size={13} style={{ verticalAlign: "-2px", marginRight: 6 }} />
              {res.action_summary}
            </div>
            <pre className="holo-code-box">
              <code>
                $ {res.command}
                {res.stdout ? `\n${res.stdout}` : ""}
                {res.stderr ? `\n[stderr] ${res.stderr}` : ""}
              </code>
            </pre>
          </div>
        </div>
      </section>
    );
  }

  // 3. Email / n8n Webhook Automation Projection Card
  if (message.n8nResult) {
    const n8n = message.n8nResult;
    const isEmail = n8n.channel?.toLowerCase() === "email";
    const isEmailSend = isEmail && n8n.action?.toLowerCase() === "send";
    const items = n8n.items || [];
    const sendData = (n8n.data || {}) as Record<string, string | undefined>;
    return (
      <section
        key={`proj-${message.id}`}
        className="holo-projection holo-glass"
        aria-label="Automation Result Projection"
      >
        <div className="holo-corner tl" />
        <div className="holo-corner tr" />
        <div className="holo-corner bl" />
        <div className="holo-corner br" />

        <div className="holo-panel-head">
          <div className="holo-panel-title-wrap">
            <span className="holo-panel-code">{isEmail ? "MAIL" : "N8N"}</span>
            <h2 className="holo-panel-title">
              {isEmailSend
                ? "EMAIL DISPATCHED"
                : isEmail
                  ? "INBOX PROJECTION"
                  : n8n.display_name || n8n.tool}
            </h2>
          </div>
          <div className="holo-panel-head-right">
            <span className={`holo-pill-badge ${n8n.ok ? "status-ok" : "status-err"}`}>
              {isEmailSend
                ? n8n.ok
                  ? "SENT"
                  : "FAILED"
                : n8n.ok
                  ? `${n8n.count ?? items.length} ITEMS`
                  : n8n.status || "ERROR"}
            </span>
            <button
              type="button"
              className="holo-btn holo-btn-ghost"
              onClick={onDismiss}
              title="Close projection"
              aria-label="Close projection"
            >
              <X size={14} />
            </button>
          </div>
        </div>

        <div className="holo-projection-body">
          {isEmailSend ? (
            <div className="holo-item-card" style={{ "--stagger": 0 } as React.CSSProperties}>
              <div className="holo-item-top">
                <span className="holo-item-sender">
                  <Mail size={12} style={{ verticalAlign: "-2px", marginRight: 6 }} />
                  TO: {sendData.to || items[0]?.to || "Recipient"}
                </span>
              </div>
              {(sendData.cc || sendData.bcc) && (
                <div className="holo-item-snippet" style={{ marginBottom: 4 }}>
                  {sendData.cc ? `CC: ${sendData.cc}` : ""}
                  {sendData.cc && sendData.bcc ? "  •  " : ""}
                  {sendData.bcc ? `BCC: ${sendData.bcc}` : ""}
                </div>
              )}
              <div className="holo-item-subject">
                {sendData.subject || items[0]?.subject || n8n.summary || "Email sent"}
              </div>
              {items[0]?.snippet && (
                <div className="holo-item-snippet">{items[0].snippet}</div>
              )}
              {!n8n.ok && n8n.error && (
                <div className="holo-item-snippet">{n8n.error}</div>
              )}
            </div>
          ) : items.length > 0 ? (
            items.slice(0, 6).map((item, idx) => (
              <div
                key={item.id || idx}
                className="holo-item-card"
                style={{ "--stagger": idx } as React.CSSProperties}
              >
                <div className="holo-item-top">
                  <span className="holo-item-sender">
                    {isEmail ? (
                      <Mail size={12} style={{ verticalAlign: "-2px", marginRight: 6 }} />
                    ) : (
                      <Webhook size={12} style={{ verticalAlign: "-2px", marginRight: 6 }} />
                    )}
                    {formatSender(item.from || item.sender)}
                  </span>
                  {item.timestamp && (
                    <span className="holo-item-time">
                      {new Date(item.timestamp).toLocaleTimeString([], {
                        hour: "2-digit",
                        minute: "2-digit",
                      })}
                    </span>
                  )}
                </div>
                <div className="holo-item-subject">
                  {item.subject || item.title || item.text || "(No subject)"}
                </div>
                {item.snippet && (
                  <div className="holo-item-snippet">
                    {item.snippet.replace(/[\u034f\u200b-\u200f\ufeff]+/g, "").trim()}
                  </div>
                )}
              </div>
            ))
          ) : (
            <div className="holo-item-card" style={{ "--stagger": 0 } as React.CSSProperties}>
              <div className="holo-item-subject">
                {n8n.summary || n8n.error || "No items returned."}
              </div>
            </div>
          )}
        </div>
      </section>
    );
  }

  // 4. Autonomous Read-Only System Metrics Telemetry Projection
  if (message.systemMetrics?.data) {
    const d = message.systemMetrics.data;
    let staggerIdx = 0;
    return (
      <section
        key={`proj-${message.id}`}
        className="holo-projection holo-glass"
        aria-label="System Metrics Projection"
      >
        <div className="holo-corner tl" />
        <div className="holo-corner tr" />
        <div className="holo-corner bl" />
        <div className="holo-corner br" />

        <div className="holo-panel-head">
          <div className="holo-panel-title-wrap">
            <span className="holo-panel-code">SYS</span>
            <h2 className="holo-panel-title">LIVE TELEMETRY</h2>
          </div>
          <div className="holo-panel-head-right">
            <span className="holo-pill-badge status-ok">LOCAL</span>
            <button
              type="button"
              className="holo-btn holo-btn-ghost"
              onClick={onDismiss}
              title="Close projection"
              aria-label="Close projection"
            >
              <X size={14} />
            </button>
          </div>
        </div>

        <div className="holo-projection-body">
          {d.datetime && (
            <div
              className="holo-item-card"
              style={{ "--stagger": staggerIdx++ } as React.CSSProperties}
            >
              <div className="holo-item-top">
                <span className="holo-item-sender">LOCAL CLOCK</span>
                <span className="holo-item-time">{d.datetime.timezone}</span>
              </div>
              <div className="holo-metric-big">{d.datetime.time_12h}</div>
              <div className="holo-item-snippet">
                {d.datetime.human_date} · {d.datetime.day_of_week_ta || d.datetime.day_of_week}
              </div>
            </div>
          )}

          {d.cpu && (
            <div
              className="holo-item-card"
              style={{ "--stagger": staggerIdx++ } as React.CSSProperties}
            >
              <div className="holo-item-top">
                <span className="holo-item-sender">
                  <Cpu size={12} style={{ verticalAlign: "-2px", marginRight: 6 }} />
                  CPU UTILIZATION
                </span>
                <span className="holo-item-time">{d.cpu.cores_logical} CORES</span>
              </div>
              <div className="holo-metric-big">{d.cpu.usage_percent}%</div>
              <div className="holo-metric-track">
                <div
                  className="holo-metric-fill"
                  style={{ width: `${Math.min(100, Math.max(2, d.cpu.usage_percent))}%` }}
                />
              </div>
            </div>
          )}

          {d.ram && (
            <div
              className="holo-item-card"
              style={{ "--stagger": staggerIdx++ } as React.CSSProperties}
            >
              <div className="holo-item-top">
                <span className="holo-item-sender">MEMORY (RAM)</span>
                <span className="holo-item-time">{d.ram.usage_percent}% USED</span>
              </div>
              <div className="holo-metric-big">
                {d.ram.used_gb} / {d.ram.total_gb} GB
              </div>
              <div className="holo-metric-track">
                <div
                  className="holo-metric-fill"
                  style={{ width: `${Math.min(100, Math.max(2, d.ram.usage_percent))}%` }}
                />
              </div>
              <div className="holo-item-snippet">{d.ram.available_gb} GB available</div>
            </div>
          )}

          {d.disk && (
            <div
              className="holo-item-card"
              style={{ "--stagger": staggerIdx++ } as React.CSSProperties}
            >
              <div className="holo-item-top">
                <span className="holo-item-sender">STORAGE ({d.disk.path})</span>
                <span className="holo-item-time">{d.disk.usage_percent}% USED</span>
              </div>
              <div className="holo-metric-big">
                {d.disk.free_gb} GB FREE
              </div>
              <div className="holo-metric-track">
                <div
                  className="holo-metric-fill"
                  style={{ width: `${Math.min(100, Math.max(2, d.disk.usage_percent))}%` }}
                />
              </div>
              <div className="holo-item-snippet">
                {d.disk.used_gb} GB used of {d.disk.total_gb} GB
              </div>
            </div>
          )}
        </div>
      </section>
    );
  }

  // 5. Email / Leave Letter Draft Projection Card (with one-click Copy!)
  return (
    <section
      key={`proj-${message.id}`}
      className="holo-projection holo-glass"
      aria-label="Draft Projection"
    >
      <div className="holo-corner tl" />
      <div className="holo-corner tr" />
      <div className="holo-corner bl" />
      <div className="holo-corner br" />

      <div className="holo-panel-head">
        <div className="holo-panel-title-wrap">
          <span className="holo-panel-code">DRAFT</span>
          <h2 className="holo-panel-title">
            <FileText size={14} style={{ verticalAlign: "-2px", marginRight: 6 }} />
            GENERATED DRAFT
          </h2>
        </div>
        <div className="holo-panel-head-right">
          <button
            type="button"
            className="holo-btn holo-btn-primary"
            onClick={() => void handleCopy(message.text)}
          >
            {copied ? <Check size={13} /> : <Copy size={13} />}
            <span>{copied ? "COPIED" : "COPY"}</span>
          </button>
          <button
            type="button"
            className="holo-btn holo-btn-ghost"
            onClick={onDismiss}
            title="Close projection"
            aria-label="Close projection"
          >
            <X size={14} />
          </button>
        </div>
      </div>

      <div className="holo-projection-body">
        <div className="holo-draft-box">{message.text}</div>
      </div>
    </section>
  );
};
