/**
 * CallControlCard (Vanilla JavaScript)
 *
 * Displays live Cellular SIM call state, AI audio bridge state, manual Answer/Hangup/Test controls,
 * and a quick text prompt tester over the live cellular bridge.
 */

import React, { useState } from "react";
import { StyleSheet, Text, TextInput, TouchableOpacity, View } from "react-native";
import { COLORS } from "../styles/theme";

export function CallControlCard({
  callState,
  callerNumber,
  bridgeStatus,
  bridgeConnected,
  onAnswerCall,
  onHangupCall,
  onTestVoiceBridge,
  onSendTestText,
}) {
  const [testInput, setTestInput] = useState("");

  const handleSend = () => {
    const trimmed = testInput.trim();
    if (!trimmed) return;
    onSendTestText(trimmed);
    setTestInput("");
  };

  return (
    <View style={styles.card}>
      <View style={styles.headerRow}>
        <Text style={styles.sectionTitle}>4. Live Call & AI Bridge</Text>
        <View
          style={[
            styles.pill,
            bridgeConnected ? styles.pillLive : styles.pillIdle,
          ]}
        >
          <Text style={styles.pillText}>{callState || "IDLE"}</Text>
        </View>
      </View>

      <Text style={styles.infoLine}>
        Caller: <Text style={styles.infoBold}>{callerNumber || "No active SIM call"}</Text>
      </Text>
      <Text style={styles.infoLine}>
        Bridge: <Text style={styles.infoBold}>{bridgeStatus || "Standby"}</Text>
      </Text>

      <View style={styles.actionRow}>
        {callState === "RINGING" ? (
          <TouchableOpacity style={[styles.btn, styles.btnGreen]} onPress={onAnswerCall}>
            <Text style={styles.btnText}>Answer & Bridge</Text>
          </TouchableOpacity>
        ) : null}

        <TouchableOpacity
          style={[styles.btn, bridgeConnected ? styles.btnRed : styles.btnBlue]}
          onPress={bridgeConnected ? onHangupCall : onTestVoiceBridge}
        >
          <Text style={styles.btnText}>
            {bridgeConnected ? "Hang Up / Stop Bridge" : "Test AI Voice Bridge"}
          </Text>
        </TouchableOpacity>
      </View>

      {bridgeConnected ? (
        <View style={styles.testRow}>
          <TextInput
            style={styles.testInput}
            value={testInput}
            onChangeText={setTestInput}
            placeholder="Send Tamil / Tanglish test phrase..."
            placeholderTextColor="#64748B"
          />
          <TouchableOpacity style={styles.sendBtn} onPress={handleSend}>
            <Text style={styles.btnText}>Send</Text>
          </TouchableOpacity>
        </View>
      ) : null}
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: COLORS.card,
    borderRadius: 14,
    borderWidth: 1,
    borderColor: COLORS.cardBorder,
    padding: 16,
    marginBottom: 14,
  },
  headerRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: 8,
  },
  sectionTitle: {
    color: COLORS.textPrimary,
    fontSize: 16,
    fontWeight: "700",
  },
  pill: {
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 999,
  },
  pillLive: {
    backgroundColor: "rgba(34, 197, 94, 0.25)",
  },
  pillIdle: {
    backgroundColor: COLORS.surface,
  },
  pillText: {
    color: COLORS.textPrimary,
    fontSize: 11.5,
    fontWeight: "700",
  },
  infoLine: {
    color: COLORS.textSecondary,
    fontSize: 13,
    marginBottom: 4,
  },
  infoBold: {
    color: COLORS.textPrimary,
    fontWeight: "600",
  },
  actionRow: {
    flexDirection: "row",
    gap: 8,
    marginTop: 10,
  },
  btn: {
    flex: 1,
    borderRadius: 9,
    paddingVertical: 11,
    alignItems: "center",
  },
  btnGreen: {
    backgroundColor: COLORS.success,
  },
  btnRed: {
    backgroundColor: COLORS.danger,
  },
  btnBlue: {
    backgroundColor: COLORS.accent,
  },
  btnText: {
    color: COLORS.white,
    fontWeight: "700",
    fontSize: 13,
  },
  testRow: {
    flexDirection: "row",
    gap: 8,
    marginTop: 10,
  },
  testInput: {
    flex: 1,
    backgroundColor: COLORS.surface,
    borderColor: COLORS.cardBorder,
    borderWidth: 1,
    borderRadius: 9,
    color: COLORS.textPrimary,
    paddingHorizontal: 10,
    paddingVertical: 8,
    fontSize: 13,
  },
  sendBtn: {
    backgroundColor: "#2563EB",
    borderRadius: 9,
    paddingHorizontal: 14,
    justifyContent: "center",
  },
});
