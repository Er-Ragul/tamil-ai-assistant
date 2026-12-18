/**
 * CellularWebRtcConnector (Vanilla JavaScript)
 *
 * Bridges the Expo React Native UI with:
 *   1. Native Android Kotlin `CellularSipBridge` module (Telecom InCallService,
 *      PHONE_STATE BroadcastReceiver, AudioRecord/AudioTrack bridge, OkHttp full-duplex
 *      AI connector, and RFC 3261 SIP/RTP Trunk Engine).
 *   2. Tamil Voice AI Backend endpoints:
 *      - GET  /api/cellular/status       (reads live ENABLE_CELLULAR_CALLS from .env)
 *      - POST /api/cellular/offer        (WebRTC SDP Offer/Answer for cellular transport)
 *      - GET  /api/webrtc/ice-config     (STUN/TURN / local LAN ICE configuration)
 *      - WS   /ws/cellular               (full-duplex PCM16 audio + call control bridge)
 */

import { NativeEventEmitter, NativeModules, PermissionsAndroid, Platform } from "react-native";

const NativeBridge = NativeModules.CellularSipBridge || null;

const ANDROID_RUNTIME_PERMISSIONS = [
  PermissionsAndroid.PERMISSIONS.READ_PHONE_STATE,
  PermissionsAndroid.PERMISSIONS.READ_CALL_LOG,
  PermissionsAndroid.PERMISSIONS.RECORD_AUDIO,
  PermissionsAndroid.PERMISSIONS.CALL_PHONE,
];

if (Platform.OS === "android" && Platform.Version >= 26 && PermissionsAndroid.PERMISSIONS.ANSWER_PHONE_CALLS) {
  ANDROID_RUNTIME_PERMISSIONS.push(PermissionsAndroid.PERMISSIONS.ANSWER_PHONE_CALLS);
}
if (Platform.OS === "android" && Platform.Version >= 31 && PermissionsAndroid.PERMISSIONS.BLUETOOTH_CONNECT) {
  ANDROID_RUNTIME_PERMISSIONS.push(PermissionsAndroid.PERMISSIONS.BLUETOOTH_CONNECT);
}
if (Platform.OS === "android" && Platform.Version >= 33 && PermissionsAndroid.PERMISSIONS.POST_NOTIFICATIONS) {
  ANDROID_RUNTIME_PERMISSIONS.push(PermissionsAndroid.PERMISSIONS.POST_NOTIFICATIONS);
}

export class CellularWebRtcConnector {
  constructor() {
    this.emitter = NativeBridge ? new NativeEventEmitter(NativeBridge) : null;
    this.subscriptions = [];
    this.backendUrl = "https://192.168.1.7:8443";
    this.listeners = {
      callState: new Set(),
      bridgeStatus: new Set(),
      transcript: new Set(),
      assistantReply: new Set(),
      sipTrunk: new Set(),
      audioLevel: new Set(),
    };
    this._bindNativeEvents();
  }

  isNativeModuleAvailable() {
    return Boolean(NativeBridge);
  }

  _bindNativeEvents() {
    if (!this.emitter) {
      return;
    }
    this.subscriptions.push(
      this.emitter.addListener("onCallStateChanged", (payload) => {
        this.listeners.callState.forEach((cb) => cb(payload));
      }),
      this.emitter.addListener("onBridgeStatusChanged", (payload) => {
        this.listeners.bridgeStatus.forEach((cb) => cb(payload));
      }),
      this.emitter.addListener("onTranscript", (payload) => {
        this.listeners.transcript.forEach((cb) => cb(payload));
      }),
      this.emitter.addListener("onAssistantReply", (payload) => {
        this.listeners.assistantReply.forEach((cb) => cb(payload));
      }),
      this.emitter.addListener("onSipTrunkEvent", (payload) => {
        this.listeners.sipTrunk.forEach((cb) => cb(payload));
      }),
      this.emitter.addListener("onAudioLevel", (payload) => {
        this.listeners.audioLevel.forEach((cb) => cb(payload));
      })
    );
  }

  subscribe(eventKey, callback) {
    if (!this.listeners[eventKey]) {
      return () => {};
    }
    this.listeners[eventKey].add(callback);
    return () => {
      this.listeners[eventKey].delete(callback);
    };
  }

  destroy() {
    this.subscriptions.forEach((sub) => {
      if (sub && typeof sub.remove === "function") {
        sub.remove();
      }
    });
    this.subscriptions = [];
  }

  async getPermissionStatus() {
    if (NativeBridge) {
      return await NativeBridge.getPermissionStatus();
    }
    if (Platform.OS === "android") {
      const results = {};
      let allGranted = true;
      for (const perm of ANDROID_RUNTIME_PERMISSIONS) {
        const granted = await PermissionsAndroid.check(perm);
        const key = perm.split(".").pop();
        results[key] = granted;
        if (!granted) allGranted = false;
      }
      return { ...results, allGranted, handleCallsAllowed: false };
    }
    return { allGranted: false, handleCallsAllowed: false, webFallback: true };
  }

  async requestAndroidCallPermissions() {
    if (Platform.OS !== "android") {
      return { allGranted: false, note: "Android runtime permissions apply on Android devices only." };
    }
    const grantedMap = await PermissionsAndroid.requestMultiple(ANDROID_RUNTIME_PERMISSIONS);
    const allGranted = Object.values(grantedMap).every(
      (res) => res === PermissionsAndroid.RESULTS.GRANTED
    );
    if (NativeBridge) {
      return await NativeBridge.getPermissionStatus();
    }
    return { allGranted, raw: grantedMap };
  }

  async requestDialerRole() {
    if (!NativeBridge) {
      return false;
    }
    return await NativeBridge.requestDialerRole();
  }

  async setHandleCallsAllowed(allowed) {
    if (!NativeBridge) {
      return Boolean(allowed);
    }
    return await NativeBridge.setHandleCallsAllowed(Boolean(allowed));
  }

  async configureBackend({
    backendUrl,
    useSpeakerphoneBridge = true,
    useBluetoothHfpBridge = true,
    autoAnswerDelayMs = 1500,
  }) {
    this.backendUrl = String(backendUrl || "").trim().replace(/\/+$/, "");
    if (NativeBridge) {
      await NativeBridge.configureBackend(
        this.backendUrl,
        Boolean(useSpeakerphoneBridge),
        Number(autoAnswerDelayMs) || 1500
      );
      if (typeof NativeBridge.setBluetoothHfpBridge === "function") {
        await NativeBridge.setBluetoothHfpBridge(Boolean(useBluetoothHfpBridge));
      }
    }
    return true;
  }

  /**
   * Check whether the Tamil Voice AI backend has `ENABLE_CELLULAR_CALLS=true` in `.env`
   * and inspect active persona, LLM model, and WebRTC/WS endpoints.
   */
  async checkBackendCellularStatus(urlOverride) {
    const targetUrl = String(urlOverride || this.backendUrl).trim().replace(/\/+$/, "");
    if (NativeBridge && typeof NativeBridge.checkBackendCellularStatus === "function") {
      const rawJson = await NativeBridge.checkBackendCellularStatus(targetUrl);
      return JSON.parse(rawJson);
    }
    const resp = await fetch(`${targetUrl}/api/cellular/status`, {
      method: "GET",
      headers: { Accept: "application/json" },
    });
    if (!resp.ok) {
      throw new Error(`Backend returned HTTP ${resp.status}`);
    }
    return await resp.json();
  }

  /**
   * Fetch WebRTC ICE configuration from the Tamil Voice AI backend (`/api/webrtc/ice-config`).
   */
  async fetchWebRtcIceConfig(urlOverride) {
    const targetUrl = String(urlOverride || this.backendUrl).trim().replace(/\/+$/, "");
    const resp = await fetch(`${targetUrl}/api/webrtc/ice-config`);
    if (!resp.ok) {
      throw new Error(`ICE config returned HTTP ${resp.status}`);
    }
    return await resp.json();
  }

  /**
   * Negotiate an optional WebRTC SDP offer with `POST /api/cellular/offer`.
   */
  async negotiateCellularWebRtcOffer({ sdp, callerNumber = "SIM Caller", callId = null }) {
    const resp = await fetch(`${this.backendUrl}/api/cellular/offer`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sdp,
        type: "offer",
        caller_number: callerNumber,
        call_id: callId,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || `WebRTC cellular offer failed (HTTP ${resp.status})`);
    }
    return data;
  }

  async connectAiBridge(callerLabel = "Manual Bridge Test") {
    if (!NativeBridge) {
      throw new Error(
        "Native CellularSipBridge module not loaded. Build this app with `npx expo prebuild --platform android` and `npx expo run:android`."
      );
    }
    return await NativeBridge.connectAiBridge(callerLabel);
  }

  async disconnectAiBridge() {
    if (!NativeBridge) return true;
    return await NativeBridge.disconnectAiBridge();
  }

  async answerIncomingCall() {
    if (!NativeBridge) return false;
    return await NativeBridge.answerIncomingCall();
  }

  async hangupCall() {
    if (!NativeBridge) return false;
    return await NativeBridge.hangupCall();
  }

  async sendTextToAi(text) {
    if (!NativeBridge) return false;
    return await NativeBridge.sendTextToAi(String(text || ""));
  }

  async startSipTrunk(port = 5060) {
    if (!NativeBridge) {
      throw new Error("Native CellularSipBridge module is required to open UDP SIP Trunk port.");
    }
    return await NativeBridge.startSipTrunk(Number(port) || 5060);
  }

  async stopSipTrunk() {
    if (!NativeBridge) return true;
    return await NativeBridge.stopSipTrunk();
  }

  async getBridgeStatus() {
    if (!NativeBridge) {
      return {
        callState: "IDLE",
        callerNumber: "",
        handleCallsAllowed: false,
        bridgeConnected: false,
        sipTrunkRunning: false,
        backendUrl: this.backendUrl,
      };
    }
    return await NativeBridge.getBridgeStatus();
  }
}

export const cellularConnector = new CellularWebRtcConnector();
