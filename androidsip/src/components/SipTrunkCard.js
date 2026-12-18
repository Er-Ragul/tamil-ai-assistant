/**
 * SipTrunkCard (Vanilla JavaScript)
 *
 * Controls the embedded RFC 3261 SIP Trunk UDP/RTP gateway and cellular speakerphone acoustic bridge.
 */

import React from "react";
import { StyleSheet, Switch, Text, TextInput, TouchableOpacity, View } from "react-native";
import { COLORS } from "../styles/theme";

export function SipTrunkCard({
  sipPort,
  onChangeSipPort,
  sipRunning,
  sipEndpoint,
  useBluetoothHfp,
  onToggleBluetoothHfp,
  useSpeakerphone,
  onToggleSpeakerphone,
  onToggleSipTrunk,
}) {
  return (
    <View style={styles.card}>
      <Text style={styles.sectionTitle}>3. SIP Trunk & Audio Routing</Text>
      <Text style={styles.subtitle}>
        Run this Android phone as a SIP Trunk (UDP + G.711 PCMU RTP) or Cellular SIM-to-AI gateway.
      </Text>

      <View style={styles.row}>
        <View style={{ flex: 1, marginRight: 10 }}>
          <Text style={styles.fieldLabel}>SIP Trunk UDP Port</Text>
          <TextInput
            style={styles.input}
            value={String(sipPort)}
            onChangeText={onChangeSipPort}
            keyboardType="numeric"
            placeholder="5060"
            placeholderTextColor="#64748B"
            editable={!sipRunning}
          />
        </View>
        <TouchableOpacity
          style={[styles.sipBtn, sipRunning ? styles.sipBtnStop : styles.sipBtnStart]}
          onPress={onToggleSipTrunk}
        >
          <Text style={styles.sipBtnText}>{sipRunning ? "Stop SIP Trunk" : "Start SIP Trunk"}</Text>
        </TouchableOpacity>
      </View>

      {sipEndpoint ? (
        <Text style={styles.endpointText}>SIP URI: sip:ai@{sipEndpoint}</Text>
      ) : null}

      <View style={styles.switchRow}>
        <View style={{ flex: 1, paddingRight: 10 }}>
          <Text style={styles.switchLabel}>Bluetooth HFP Digital Bridge (Recommended)</Text>
          <Text style={styles.switchHint}>
            Routes SIM call RX/TX digitally over Bluetooth to PC (TamilVoiceAI-BT) — clearest caller audio.
          </Text>
        </View>
        <Switch
          value={useBluetoothHfp}
          onValueChange={onToggleBluetoothHfp}
          trackColor={{ false: "#334155", true: "#38BDF8" }}
          thumbColor="#F8FAFC"
        />
      </View>

      <View style={styles.switchRow}>
        <View style={{ flex: 1, paddingRight: 10 }}>
          <Text style={styles.switchLabel}>Speakerphone Acoustic Fallback</Text>
          <Text style={styles.switchHint}>
            Used only when Bluetooth HFP is OFF or phone is not paired.
          </Text>
        </View>
        <Switch
          value={useSpeakerphone}
          onValueChange={onToggleSpeakerphone}
          trackColor={{ false: "#334155", true: "#22C55E" }}
          thumbColor="#F8FAFC"
        />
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
    marginBottom: 12,
  },
  row: {
    flexDirection: "row",
    alignItems: "flex-end",
  },
  fieldLabel: {
    color: COLORS.textSecondary,
    fontSize: 11.5,
    marginBottom: 4,
  },
  input: {
    backgroundColor: COLORS.surface,
    borderColor: COLORS.cardBorder,
    borderWidth: 1,
    borderRadius: 9,
    color: COLORS.textPrimary,
    paddingHorizontal: 12,
    paddingVertical: 9,
    fontSize: 14,
  },
  sipBtn: {
    borderRadius: 9,
    paddingVertical: 11,
    paddingHorizontal: 14,
    alignItems: "center",
  },
  sipBtnStart: {
    backgroundColor: COLORS.purple,
  },
  sipBtnStop: {
    backgroundColor: COLORS.danger,
  },
  sipBtnText: {
    color: COLORS.white,
    fontWeight: "700",
    fontSize: 13,
  },
  endpointText: {
    marginTop: 8,
    color: "#C4B5FD",
    fontSize: 12.5,
    fontWeight: "600",
  },
  switchRow: {
    marginTop: 12,
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: COLORS.surface,
    borderRadius: 10,
    padding: 12,
  },
  switchLabel: {
    color: COLORS.textPrimary,
    fontSize: 13.5,
    fontWeight: "600",
  },
  switchHint: {
    color: COLORS.textSecondary,
    fontSize: 11.5,
    marginTop: 2,
  },
});
