/**
 * TranscriptLog (Vanilla JavaScript)
 *
 * Shows real-time caller speech, AI Tamil/Tanglish replies, and SIP trunk events.
 */

import React from "react";
import { StyleSheet, Text, TouchableOpacity, View } from "react-native";
import { COLORS } from "../styles/theme";

export function TranscriptLog({ entries, onClear }) {
  return (
    <View style={styles.card}>
      <View style={styles.header}>
        <Text style={styles.sectionTitle}>5. Live Call & SIP Log</Text>
        {entries.length > 0 ? (
          <TouchableOpacity onPress={onClear}>
            <Text style={styles.clearText}>Clear</Text>
          </TouchableOpacity>
        ) : null}
      </View>

      {entries.length === 0 ? (
        <Text style={styles.empty}>
          No call activity yet. Enable call handling above or tap "Test AI Voice Bridge".
        </Text>
      ) : (
        entries.map((item) => (
          <View
            key={item.id}
            style={[
              styles.entry,
              item.role === "assistant"
                ? styles.entryAi
                : item.role === "caller"
                  ? styles.entryCaller
                  : styles.entrySystem,
            ]}
          >
            <Text style={styles.entryRole}>
              {item.role === "assistant" ? "AI" : item.role === "caller" ? "Caller" : "SIP / Bridge"} •{" "}
              {item.time}
            </Text>
            <Text style={styles.entryText}>{item.text}</Text>
          </View>
        ))
      )}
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
    marginBottom: 24,
  },
  header: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: 10,
  },
  sectionTitle: {
    color: COLORS.textPrimary,
    fontSize: 16,
    fontWeight: "700",
  },
  clearText: {
    color: COLORS.accent,
    fontSize: 12.5,
    fontWeight: "600",
  },
  empty: {
    color: COLORS.textSecondary,
    fontSize: 12.5,
  },
  entry: {
    borderRadius: 10,
    padding: 10,
    marginBottom: 8,
  },
  entryAi: {
    backgroundColor: "rgba(56, 189, 248, 0.12)",
    borderLeftWidth: 3,
    borderLeftColor: COLORS.accent,
  },
  entryCaller: {
    backgroundColor: "rgba(34, 197, 94, 0.12)",
    borderLeftWidth: 3,
    borderLeftColor: COLORS.success,
  },
  entrySystem: {
    backgroundColor: COLORS.surface,
    borderLeftWidth: 3,
    borderLeftColor: COLORS.purple,
  },
  entryRole: {
    color: COLORS.textSecondary,
    fontSize: 11,
    fontWeight: "700",
    marginBottom: 2,
  },
  entryText: {
    color: COLORS.textPrimary,
    fontSize: 13.5,
    lineHeight: 19,
  },
});
