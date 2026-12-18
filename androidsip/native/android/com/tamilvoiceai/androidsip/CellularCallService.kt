package com.tamilvoiceai.androidsip

import android.annotation.SuppressLint
import android.content.Context
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.OutcomeReceiver
import android.telecom.Call
import android.telecom.CallAudioState
import android.telecom.CallEndpoint
import android.telecom.CallEndpointException
import android.telecom.InCallService
import android.telecom.TelecomManager
import android.telecom.VideoProfile
import android.util.Log
import org.json.JSONObject

/**
 * Shared coordinator bridging Android Telecom (`InCallService` + `IncomingCallReceiver`),
 * `CellularAudioBridge`, `AiWebRtcConnector`, `SipTrunkEngine`, and React Native JS events.
 */
object CellularBridgeCoordinator {
    private const val TAG = "CellularBridgeCoord"

    @Volatile
    var handleCallsAllowed: Boolean = false

    @Volatile
    var backendUrl: String = "https://192.168.1.7:8443"

    @Volatile
    var autoAnswerDelayMs: Long = 1500L

    @Volatile
    var useSpeakerphoneBridge: Boolean = true

    @Volatile
    var useBluetoothHfpBridge: Boolean = true

    @Volatile
    var currentCallState: String = "IDLE"

    @Volatile
    var currentCallerNumber: String = ""

    @Volatile
    var activeBridgeIsCellular: Boolean = false

    @Volatile
    private var lastRingHandledAtMs: Long = 0L

    @Volatile
    var activeInCall: Call? = null

    @Volatile
    var activeInCallService: CellularCallService? = null

    private var audioBridge: CellularAudioBridge? = null
    private var aiConnector: AiWebRtcConnector? = null
    private var sipTrunk: SipTrunkEngine? = null
    private val mainHandler = Handler(Looper.getMainLooper())

    @Volatile
    var eventEmitter: ((eventName: String, params: Map<String, Any?>) -> Unit)? = null

    fun emit(eventName: String, params: Map<String, Any?>) {
        eventEmitter?.invoke(eventName, params)
    }

    fun requestTelecomSpeakerRoute() {
        val svc = activeInCallService ?: return
        mainHandler.post {
            svc.switchToSpeakerphone()
        }
    }

    fun requestTelecomBluetoothRoute(context: Context? = null) {
        activeInCallService?.let { svc ->
            mainHandler.post { svc.switchToBluetooth() }
        }
        if (context != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            try {
                val am = context.getSystemService(Context.AUDIO_SERVICE) as android.media.AudioManager
                val btDev = am.availableCommunicationDevices.firstOrNull {
                    it.type == android.media.AudioDeviceInfo.TYPE_BLUETOOTH_SCO
                }
                if (btDev != null) {
                    val ok = am.setCommunicationDevice(btDev)
                    Log.i(TAG, "AudioManager.setCommunicationDevice(BLUETOOTH_SCO) -> $ok")
                }
            } catch (e: Exception) {
                Log.w(TAG, "Bluetooth SCO route warning: ${e.message}")
            }
        }
    }

    fun onIncomingCellularRing(context: Context, callerNumber: String, callObj: Call? = null) {
        val now = System.currentTimeMillis()
        val cleanNum = callerNumber.ifBlank { "Unknown" }
        if (callObj != null) {
            activeInCall = callObj
        }
        if (cleanNum != "Unknown" && cleanNum != "SIM Caller") {
            currentCallerNumber = cleanNum
        } else if (currentCallerNumber.isBlank()) {
            currentCallerNumber = cleanNum
        }
        // Deduplicate duplicate RINGING broadcasts sent ~10ms apart by Android Telephony
        if (currentCallState == "RINGING" && (now - lastRingHandledAtMs) < 3000L) {
            return
        }
        lastRingHandledAtMs = now
        currentCallState = "RINGING"
        emit("onCallStateChanged", mapOf(
            "state" to "RINGING",
            "callerNumber" to currentCallerNumber,
            "handleCallsAllowed" to handleCallsAllowed
        ))

        if (!handleCallsAllowed) {
            Log.i(TAG, "Incoming call from $currentCallerNumber ignored (user has not enabled call handling)")
            emit("onBridgeStatusChanged", mapOf(
                "status" to "CONSENT_DISABLED",
                "message" to "Incoming call detected, but 'Allow App to Handle Calls' is OFF."
            ))
            return
        }

        // Verify backend ENABLE_CELLULAR_CALLS before answering the SIM call!
        Thread {
            val enabledOnServer = try {
                val probe = AiWebRtcConnector({}, {}, { _, _ -> }, {}, {})
                val st = probe.fetchCellularStatus(backendUrl)
                st.optBoolean("enabled", false)
            } catch (e: Exception) {
                Log.w(TAG, "Could not verify backend cellular status: ${e.message}")
                false
            }

            if (!enabledOnServer) {
                emit("onBridgeStatusChanged", mapOf(
                    "status" to "SERVER_CELLULAR_DISABLED",
                    "message" to "Backend ENABLE_CELLULAR_CALLS is false (or unreachable); not auto-answering SIM call."
                ))
                return@Thread
            }

            mainHandler.postDelayed({
                if (currentCallState == "RINGING" && handleCallsAllowed) {
                    answerIncomingCall(context)
                }
            }, autoAnswerDelayMs.coerceIn(0L, 10000L))
        }.start()
    }

    @SuppressLint("MissingPermission")
    fun answerIncomingCall(context: Context): Boolean {
        try {
            val call = activeInCall
            if (call != null) {
                call.answer(VideoProfile.STATE_AUDIO_ONLY)
                Log.i(TAG, "Answered incoming SIM call via InCallService")
            } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                val tm = context.getSystemService(Context.TELECOM_SERVICE) as TelecomManager
                @Suppress("DEPRECATION")
                tm.acceptRingingCall()
                Log.i(TAG, "Answered incoming SIM call via TelecomManager.acceptRingingCall()")
            }
            // Wait 600ms for Telecom to finish entering MODE_IN_CALL before starting audio bridge
            mainHandler.postDelayed({
                if (currentCallState != "IDLE" && !(isBridgeConnected() && activeBridgeIsCellular)) {
                    onCellularCallAnswered(context.applicationContext, currentCallerNumber.ifBlank { "Cellular Caller" })
                }
            }, 600L)
            return true
        } catch (e: Exception) {
            Log.e(TAG, "Failed to answer incoming SIM call: ${e.message}")
            emit("onBridgeStatusChanged", mapOf(
                "status" to "ANSWER_ERROR",
                "message" to (e.message ?: "Failed to answer incoming call")
            ))
            return false
        }
    }

    fun onCellularCallAnswered(context: Context, callerNumber: String) {
        currentCallState = "ACTIVE"
        currentCallerNumber = callerNumber.ifBlank { "Cellular Caller" }
        emit("onCallStateChanged", mapOf(
            "state" to "ACTIVE",
            "callerNumber" to currentCallerNumber,
            "handleCallsAllowed" to handleCallsAllowed
        ))
        if (useBluetoothHfpBridge) {
            requestTelecomBluetoothRoute(context)
        } else if (useSpeakerphoneBridge) {
            requestTelecomSpeakerRoute()
        }
        // Always replace any stale manual test session with a fresh cellular call bridge!
        if (!(isBridgeConnected() && activeBridgeIsCellular)) {
            startAiBridge(context, currentCallerNumber, isCellularCall = true)
        }
    }

    fun onCellularCallEnded() {
        currentCallState = "IDLE"
        activeInCall = null
        stopAiBridge("cellular_call_ended")
        emit("onCallStateChanged", mapOf(
            "state" to "IDLE",
            "callerNumber" to "",
            "handleCallsAllowed" to handleCallsAllowed
        ))
    }

    @SuppressLint("MissingPermission")
    fun hangupCall(context: Context): Boolean {
        stopAiBridge("hangup_requested")
        return try {
            val call = activeInCall
            if (call != null) {
                call.disconnect()
                activeInCall = null
            } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                val tm = context.getSystemService(Context.TELECOM_SERVICE) as TelecomManager
                @Suppress("DEPRECATION")
                tm.endCall()
            }
            currentCallState = "IDLE"
            emit("onCallStateChanged", mapOf("state" to "IDLE", "callerNumber" to ""))
            true
        } catch (e: Exception) {
            Log.w(TAG, "Hangup error: ${e.message}")
            false
        }
    }

    fun startAiBridge(
        context: Context,
        callerNumber: String = "Manual Bridge Test",
        isCellularCall: Boolean = false
    ) {
        stopAiBridge("restarting")
        activeBridgeIsCellular = isCellularCall

        val wantBluetoothHfp = isCellularCall && useBluetoothHfpBridge
        val bridge = CellularAudioBridge(
            context = context.applicationContext,
            onCapturedPcmFrame = { frame -> aiConnector?.sendPcm16Frame(frame) },
            onAudioLevel = { rms -> emit("onAudioLevel", mapOf("rms" to rms)) }
        ).apply {
            this.useSpeakerphoneBridge = this@CellularBridgeCoordinator.useSpeakerphoneBridge
        }
        audioBridge = bridge

        val connector = AiWebRtcConnector(
            onConnected = { callId ->
                // In Bluetooth HFP mode, audio flows digitally over PC PipeWire HFP SCO;
                // only start local phone AudioRecord/AudioTrack when using app_ws mode!
                if (!wantBluetoothHfp) {
                    bridge.start()
                }
                emit("onBridgeStatusChanged", mapOf(
                    "status" to "CONNECTED",
                    "callId" to callId,
                    "message" to if (wantBluetoothHfp) {
                        "Connected to Tamil Voice AI ($callId) — routing via Bluetooth HFP"
                    } else {
                        "Connected to Tamil Voice AI ($callId)"
                    }
                ))
            },
            onDisconnected = { reason ->
                bridge.stop()
                emit("onBridgeStatusChanged", mapOf(
                    "status" to "DISCONNECTED",
                    "message" to reason
                ))
            },
            onAiPcmAudio = { pcm, sr ->
                // If backend fell back to PCM2 over WS (e.g. phone not paired via BT), auto-start local playback
                bridge.start()
                bridge.playPcm16(pcm, sr)
            },
            onJsonEvent = { json -> handleBackendJson(json, bridge) },
            onHangupRequested = { reason ->
                Log.i(TAG, "AI requested call hangup: $reason")
                mainHandler.post { hangupCall(context.applicationContext) }
            }
        )
        aiConnector = connector
        connector.connect(
            baseUrl = backendUrl,
            callerNumber = callerNumber,
            inputSampleRate = CellularAudioBridge.CAPTURE_SAMPLE_RATE,
            outputSampleRate = 24000,
            autoGreet = true,
            audioMode = if (wantBluetoothHfp) "bluetooth_hfp" else "app_ws"
        )
    }

    private fun handleBackendJson(json: JSONObject, bridge: CellularAudioBridge) {
        when (json.optString("type")) {
            "bluetooth_hfp_ready" -> {
                bridge.stop()
                emit("onBridgeStatusChanged", mapOf(
                    "status" to "BLUETOOTH_HFP_ACTIVE",
                    "message" to "Bluetooth HFP active (RX=${json.optString("source")}, TX=${json.optString("sink")})"
                ))
            }
            "state" -> {
                val st = json.optString("state")
                emit("onBridgeStatusChanged", mapOf("status" to st, "message" to "AI state: $st"))
            }
            "cancelled" -> {
                bridge.interruptPlayback()
            }
            "transcript" -> {
                emit("onTranscript", mapOf(
                    "role" to "caller",
                    "text" to json.optString("text"),
                    "callId" to json.optString("call_id")
                ))
            }
            "llm_done" -> {
                emit("onAssistantReply", mapOf(
                    "role" to "assistant",
                    "text" to json.optString("text"),
                    "persona" to json.optString("persona"),
                    "callId" to json.optString("call_id")
                ))
            }
            "error" -> {
                emit("onBridgeStatusChanged", mapOf(
                    "status" to "ERROR",
                    "message" to json.optString("message", "Backend error")
                ))
            }
        }
    }

    fun sendTextToAi(text: String) {
        aiConnector?.sendTextMessage(text)
    }

    fun stopAiBridge(reason: String = "manual_stop") {
        activeBridgeIsCellular = false
        audioBridge?.stop()
        audioBridge = null
        aiConnector?.disconnect(reason)
        aiConnector = null
    }

    fun startSipTrunk(port: Int): String {
        stopSipTrunk()
        val engine = SipTrunkEngine { ev, detail ->
            emit("onSipTrunkEvent", mapOf("event" to ev, "detail" to detail))
        }
        sipTrunk = engine
        engine.start(port, backendUrl)
        return "${engine.getLocalIpAddress()}:$port"
    }

    fun stopSipTrunk() {
        sipTrunk?.stop()
        sipTrunk = null
    }

    fun isSipTrunkRunning(): Boolean = sipTrunk?.isRunning() == true

    fun isBridgeConnected(): Boolean = aiConnector?.isConnected() == true
}

/**
 * Android Telecom InCallService: receives incoming cellular SIM calls when the app
 * holds Dialer / InCall role, switches Telecom call audio cleanly to SPEAKER (API 23–36),
 * and delegates call handling to CellularBridgeCoordinator.
 */
class CellularCallService : InCallService() {
    companion object {
        private const val TAG = "CellularCallService"
    }

    @Volatile
    private var speakerEndpoint: CallEndpoint? = null

    @Volatile
    private var bluetoothEndpoint: CallEndpoint? = null

    private val callCallback = object : Call.Callback() {
        override fun onStateChanged(call: Call, state: Int) {
            Log.i(TAG, "InCallService call state changed -> $state")
            when (state) {
                Call.STATE_ACTIVE -> {
                    if (CellularBridgeCoordinator.useBluetoothHfpBridge) {
                        switchToBluetooth()
                    } else if (CellularBridgeCoordinator.useSpeakerphoneBridge) {
                        switchToSpeakerphone()
                    }
                    val num = call.details?.handle?.schemeSpecificPart ?: "SIM Caller"
                    CellularBridgeCoordinator.onCellularCallAnswered(applicationContext, num)
                }
                Call.STATE_DISCONNECTED -> {
                    call.unregisterCallback(this)
                    CellularBridgeCoordinator.onCellularCallEnded()
                }
            }
        }
    }

    override fun onCreate() {
        super.onCreate()
        CellularBridgeCoordinator.activeInCallService = this
    }

    override fun onDestroy() {
        if (CellularBridgeCoordinator.activeInCallService === this) {
            CellularBridgeCoordinator.activeInCallService = null
        }
        super.onDestroy()
    }

    override fun onAvailableCallEndpointsChanged(availableEndpoints: List<CallEndpoint>) {
        super.onAvailableCallEndpointsChanged(availableEndpoints)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            speakerEndpoint = availableEndpoints.firstOrNull {
                it.endpointType == CallEndpoint.TYPE_SPEAKER
            }
            bluetoothEndpoint = availableEndpoints.firstOrNull {
                it.endpointType == CallEndpoint.TYPE_BLUETOOTH
            }
            if (CellularBridgeCoordinator.currentCallState == "ACTIVE") {
                if (CellularBridgeCoordinator.useBluetoothHfpBridge && bluetoothEndpoint != null) {
                    switchToBluetooth()
                } else if (CellularBridgeCoordinator.useSpeakerphoneBridge && speakerEndpoint != null) {
                    switchToSpeakerphone()
                }
            }
        }
    }

    fun switchToBluetooth() {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                val ep = bluetoothEndpoint
                if (ep != null) {
                    requestCallEndpointChange(
                        ep,
                        mainExecutor,
                        object : OutcomeReceiver<Void, CallEndpointException> {
                            override fun onResult(result: Void?) {
                                Log.i(TAG, "Telecom CallEndpoint switched to BLUETOOTH")
                            }

                            override fun onError(error: CallEndpointException) {
                                Log.w(TAG, "Telecom CallEndpoint BT switch failed: ${error.message}")
                            }
                        }
                    )
                    return
                }
            }
            @Suppress("DEPRECATION")
            setAudioRoute(CallAudioState.ROUTE_BLUETOOTH)
            Log.i(TAG, "InCallService setAudioRoute(ROUTE_BLUETOOTH) called")
        } catch (e: Exception) {
            Log.w(TAG, "switchToBluetooth warning: ${e.message}")
        }
    }

    fun switchToSpeakerphone() {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                val ep = speakerEndpoint
                if (ep != null) {
                    requestCallEndpointChange(
                        ep,
                        mainExecutor,
                        object : OutcomeReceiver<Void, CallEndpointException> {
                            override fun onResult(result: Void?) {
                                Log.i(TAG, "Telecom CallEndpoint switched to SPEAKER")
                            }

                            override fun onError(error: CallEndpointException) {
                                Log.w(TAG, "Telecom CallEndpoint switch failed: ${error.message}")
                            }
                        }
                    )
                    return
                }
            }
            @Suppress("DEPRECATION")
            setAudioRoute(CallAudioState.ROUTE_SPEAKER)
            Log.i(TAG, "InCallService setAudioRoute(ROUTE_SPEAKER) called")
        } catch (e: Exception) {
            Log.w(TAG, "switchToSpeakerphone warning: ${e.message}")
        }
    }

    override fun onCallAdded(call: Call) {
        super.onCallAdded(call)
        CellularBridgeCoordinator.activeInCallService = this
        call.registerCallback(callCallback)
        val num = call.details?.handle?.schemeSpecificPart ?: "SIM Caller"
        val callState = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) call.details.state else @Suppress("DEPRECATION") call.state
        Log.i(TAG, "onCallAdded from $num (state=$callState)")
        if (callState == Call.STATE_RINGING) {
            CellularBridgeCoordinator.onIncomingCellularRing(applicationContext, num, call)
        }
    }

    override fun onCallRemoved(call: Call) {
        super.onCallRemoved(call)
        call.unregisterCallback(callCallback)
        CellularBridgeCoordinator.onCellularCallEnded()
    }
}
