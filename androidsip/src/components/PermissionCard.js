/**
 * PermissionCard (Vanilla JavaScript)
 *
 * Gives the user an explicit opt-in toggle to allow the app to answer and handle
 * incoming cellular SIM calls, plus one-tap Android permission & dialer role requests.
 */

import React from "react";
import { StyleSheet, Switch, Text, TouchableOpacity, View } from "react-native";
import { COLORS } from "../styles/theme";

const PERMISSION_LABELS = [
  { key: "READ_PHONE_STATE", label: "Phone State" },
  { key: "ANSWER_PHONE_CALLS", label: "Answer Calls" },
  { key: "READ_CALL_LOG", label: "Caller ID" },
  { key: "RECORD_AUDIO", label: "Microphone" },
  { key: "CALL_PHONE", label: "Call Control" },
];

export function PermissionCard({
  handleCallsAllowed,
  permissions,
  onToggleHandleCalls,
  onRequestPermissions,
  onRequestDialerRole,
}) {
  return (
    <View style={styles.card}>
      <Text style={styles.sectionTitle}>1. Call Handling Permission</Text>
      <Text style={styles.subtitle}>
        Choose whether this app is allowed to automatically attend incoming SIM cellular calls and
        bridge them to the Tamil Voice AI assistant.
      </Text>

      <View style={styles.toggleRow}>
        <View style={styles.toggleTextWrap}>
          <Text style={styles.toggleLabel}>Allow App to Handle Incoming Calls</Text>
          <Text style={styles.toggleHint}>
            {handleCallsAllowed
              ? "Enabled: Incoming SIM calls will be answered and routed to AI."
              : "Disabled: Incoming SIM calls ring normally on your phone."}
          </Text>
        </View>
        <Switch
          value={handleCallsAllowed}
          onValueChange={onToggleHandleCalls}
          trackColor={{ false: "#334155", true: "#0EA5E9" }}
          thumbColor={handleCallsAllowed ? "#E0F2FE" : "#CBD5E1"}
        />
      </View>

      <View style={styles.badgeGrid}>
        {PERMISSION_LABELS.map((item) => {
          const granted = Boolean(permissions && permissions[item.key]);
          return (
            <View
              key={item.key}
              style={[styles.badge, granted ? styles.badgeOk : styles.badgePending]}
            >
              <Text style={[styles.badgeText, granted ? styles.badgeTextOk : styles.badgeTextPending]}>
                {granted ? "✓ " : "• "}
                {item.label}
              </Text>
            </View>
          );
        })}
      </View>

      <View style={styles.buttonRow}>
        <TouchableOpacity style={styles.primaryBtn} onPress={onRequestPermissions}>
          <Text style={styles.primaryBtnText}>Grant Android Permissions</Text>
        </TouchableOpacity>
        <TouchableOpacity style={styles.secondaryBtn} onPress={onRequestDialerRole}>
          <Text style={styles.secondaryBtnText}>InCall Dialer Role</Text>
        </TouchableOpacity>
      </View>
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
  sectionTitle: {
    color: COLORS.textPrimary,
    fontSize: 16,
    fontWeight: "700",
    marginBottom: 4,
  },
  subtitle: {
    color: COLORS.textSecondary,
    fontSize: 12.5,
    lineHeight: 18,
    marginBottom: 12,
  },
  toggleRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    backgroundColor: COLORS.surface,
    borderRadius: 10,
    padding: 12,
    marginBottom: 12,
  },
  toggleTextWrap: {
    flex: 1,
    paddingRight: 10,
  },
  toggleLabel: {
    color: COLORS.textPrimary,
    fontSize: 14,
    fontWeight: "600",
  },
  toggleHint: {
    color: COLORS.textSecondary,
    fontSize: 11.5,
    marginTop: 2,
  },
  badgeGrid: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 6,
    marginBottom: 12,
  },
  badge: {
    paddingHorizontal: 9,
    paddingVertical: 4,
    borderRadius: 999,
    borderWidth: 1,
  },
  badgeOk: {
    backgroundColor: "rgba(34, 197, 94, 0.14)",
    borderColor: "rgba(34, 197, 94, 0.45)",
  },
  badgePending: {
    backgroundColor: "rgba(245, 158, 11, 0.12)",
    borderColor: "rgba(245, 158, 11, 0.35)",
  },
  badgeText: {
    fontSize: 11.5,
    fontWeight: "600",
  },
  badgeTextOk: {
    color: "#86EFAC",
  },
  badgeTextPending: {
    color: "#FCD34D",
  },
  buttonRow: {
    flexDirection: "row",
    gap: 8,
  },
  primaryBtn: {
    flex: 1,
    backgroundColor: COLORS.accent,
    borderRadius: 9,
    paddingVertical: 10,
    alignItems: "center",
  },
  primaryBtnText: {
    color: "#082F49",
    fontWeight: "700",
    fontSize: 13,
  },
  secondaryBtn: {
    backgroundColor: COLORS.surface,
    borderColor: COLORS.cardBorder,
    borderWidth: 1,
    borderRadius: 9,
    paddingVertical: 10,
    paddingHorizontal: 12,
    alignItems: "center",
  },
  secondaryBtnText: {
    color: COLORS.textPrimary,
    fontWeight: "600",
    fontSize: 12.5,
  },
});
