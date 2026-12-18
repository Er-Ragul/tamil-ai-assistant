# `androidsip` — Android Cellular SIM & SIP Trunk Gateway for Tamil Voice AI

Expo React Native (**100% vanilla JavaScript UI**) application with custom **Kotlin native Android modules** (`expo prebuild`) that attends incoming cellular SIM calls and acts as a local **RFC 3261 SIP Trunk (UDP + RTP G.711 µ-law)** bridged to the Tamil Voice AI backend (`/ws/cellular` & `/api/cellular/offer`).

## Architecture
1. **Android Cellular SIM Call Handling (`CellularCallService.kt` + `IncomingCallReceiver.kt`)**
   - Strictly obeys the user's **"Allow App to Handle Incoming Calls"** UI permission switch.
   - Checks backend `ENABLE_CELLULAR_CALLS` via `GET /api/cellular/status` before auto-answering.
   - Answers incoming calls via Android `InCallService` or `TelecomManager.acceptRingingCall()` and hangs up cleanly when the caller disconnects or AI sends `hangup_call`.
2. **Full-Duplex Audio & AI Bridge (`CellularAudioBridge.kt` + `AiWebRtcConnector.kt`)**
   - Captures 16 kHz mono PCM16 audio (`AudioRecord` with `AcousticEchoCanceler` + `NoiseSuppressor` + configurable Speakerphone Acoustic Bridge for stock unrooted Android devices) and streams to `/ws/cellular`.
   - Plays 24 kHz Ninada Tamil/Tanglish AI voice (`PCM2` binary framing) directly through `AudioTrack` with half-duplex ducking to prevent echo loops.
   - Also supports WebRTC SDP negotiation via `POST /api/cellular/offer` and self-signed LAN HTTPS (`https://<LAN_IP>:8443`).
3. **Embedded SIP Trunk Engine (`SipTrunkEngine.kt`)**
   - Listens on UDP port `5060` (configurable), handles `OPTIONS`, `REGISTER`, `INVITE` (`200 OK` SDP `PCMU/8000`), `ACK`, and `BYE`, and bridges G.711 µ-law RTP bidirectionally with Tamil Voice AI.

## Backend Toggle (`.env`)
In the root `.env` file:
```env
ENABLE_CELLULAR_CALLS=true
CELLULAR_SIP_PORT=5060
CELLULAR_AUDIO_SAMPLE_RATE=16000
```
- Set `ENABLE_CELLULAR_CALLS=true` to support **both** cellular/SIP calls and existing web browser calls concurrently.
- Set `ENABLE_CELLULAR_CALLS=false` to disable cellular/SIP endpoints while web calls continue working normally.

## Build & Run (Expo Prebuild -> Android)
```bash
cd androidsip
npm install
npx expo prebuild --platform android --clean
npx expo run:android
```
> Note: Because SIM call answering and native Kotlin audio/SIP modules require native Android APIs, run this app as a development/release Android build (`expo prebuild` + `expo run:android`), not inside Expo Go.
