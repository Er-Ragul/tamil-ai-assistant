/**
 * BackendConfigCard (Vanilla JavaScript)
 *
 * Configures the Tamil Voice AI backend URL and verifies live `.env` `ENABLE_CELLULAR_CALLS`,
 * active persona, and active LLM model.
 */

import React from "react";
import { StyleSheet, Text, TextInput, TouchableOpacity, View } from "react-native";
import { COLORS } from "../styles/theme";

export function BackendConfigCard({
  backendUrl,
  onChangeBackendUrl,
  serverStatus,
  checkingServer,
  onCheckServer,
}) {
  const cellularEnabled = serverStatus && serverStatus.enabled === true;

  return (
    <View style={styles.card}>
      <Text style={styles.sectionTitle}>2. Tamil Voice AI Server</Text>
      <Text style={styles.subtitle}>
        Enter your LAN server address (e.g. http://192.168.1.7:8000 or https://192.168.1.7:8443).
      </Text>

      <TextInput
        style={styles.input}
        value={backendUrl}
        onChangeText={onChangeBackendUrl}
        placeholder="http://192.168.1.7:8000"
        placeholderTextColor="#64748B"
        autoCapitalize="none"
        autoCorrect={false}
      />

      <TouchableOpacity
        style={[styles.btn, checkingServer && styles.btnDisabled]}
        onPress={onCheckServer}
        disabled={checkingServer}
      >
        <Text style={styles.btnText}>
          {checkingServer ? "Checking AI Server..." : "Save & Check Cellular Feature"}
        </Text>
      </TouchableOpacity>

      {serverStatus ? (
        <View style={styles.statusBox}>
          <View style={styles.row}>
            <Text style={styles.metaLabel}>.env ENABLE_CELLULAR_CALLS</Text>
            <Text style={[styles.metaVal, { color: cellularEnabled ? COLORS.success : COLORS.danger }]}>
              {cellularEnabled ? "TRUE (Ready)" : "FALSE (Disabled)"}
            </Text>
          </View>
          <View style={styles.row}>
            <Text style={styles.metaLabel}>Active Persona</Text>
            <Text style={styles.metaVal}>{serverStatus.active_persona || "—"}</Text>
          </View>
          <View style={styles.row}>
            <Text style={styles.metaLabel}>Active LLM Model</Text>
            <Text style={styles.metaVal}>{serverStatus.llm_model || "—"}</Text>
          </View>
          <View style={styles.row}>
            <Text style={styles.metaLabel}>AI Title</Text>
            <Text style={styles.metaVal}>{serverStatus.ai_title || "—"}</Text>
          </View>
          <View style={styles.row}>
            <Text style={styles.metaLabel}>Audio Bridge Mode</Text>
            <Text style={styles.metaVal}>{serverStatus.audio_bridge || "app_ws"}</Text>
          </View>
          {serverStatus.bluetooth && serverStatus.bluetooth.adapter ? (
            <View style={styles.row}>
              <Text style={styles.metaLabel}>PC Bluetooth HFP</Text>
              <Text
                style={[
                  styles.metaVal,
                  {
                    color: serverStatus.bluetooth.ready_for_calls
                      ? COLORS.success
                      : serverStatus.bluetooth.adapter.powered
                        ? COLORS.warning
                        : COLORS.danger,
                  },
                ]}
              >
                {serverStatus.bluetooth.ready_for_calls
                  ? `Connected (${serverStatus.bluetooth.adapter.alias || "BT"})`
                  : serverStatus.bluetooth.adapter.powered
                    ? `Pair "${serverStatus.bluetooth.adapter.alias || "TamilVoiceAI-BT"}"`
                    : "Adapter Off"}
              </Text>
            </View>
          ) : null}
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
  sectionTitle: {
    color: COLORS.textPrimary,
    fontSize: 16,
    fontWeight: "700",
    marginBottom: 4,
  },
  subtitle: {
    color: COLORS.textSecondary,
    fontSize: 12.5,
    marginBottom: 10,
  },
  input: {
    backgroundColor: COLORS.surface,
    borderColor: COLORS.cardBorder,
    borderWidth: 1,
    borderRadius: 9,
    color: COLORS.textPrimary,
    paddingHorizontal: 12,
    paddingVertical: 10,
    fontSize: 14,
    marginBottom: 10,
  },
  btn: {
    backgroundColor: "#2563EB",
    borderRadius: 9,
    paddingVertical: 10,
    alignItems: "center",
  },
  btnDisabled: {
    opacity: 0.6,
  },
  btnText: {
    color: COLORS.white,
    fontWeight: "700",
    fontSize: 13.5,
  },
  statusBox: {
    marginTop: 12,
    backgroundColor: COLORS.surface,
    borderRadius: 10,
    padding: 10,
    gap: 6,
  },
  row: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
  },
  metaLabel: {
    color: COLORS.textSecondary,
    fontSize: 12,
  },
  metaVal: {
    color: COLORS.textPrimary,
    fontSize: 12.5,
    fontWeight: "600",
  },
});
