package com.tamilvoiceai.androidsip

import android.annotation.SuppressLint
import android.util.Log
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import okio.ByteString.Companion.toByteString
import org.json.JSONObject
import java.net.URLEncoder
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.SecureRandom
import java.security.cert.X509Certificate
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import javax.net.ssl.SSLContext
import javax.net.ssl.TrustManager
import javax.net.ssl.X509TrustManager

/**
 * Full-duplex Android connector linking Cellular SIM / SIP Trunk audio to the
 * Tamil Voice AI backend (`/ws/cellular` + `/api/cellular/offer` WebRTC signaling).
 *
 * Supports both HTTP LAN (`http://192.168.x.x:8000`) and local self-signed LAN HTTPS
 * (`https://192.168.x.x:8443`).
 */
class AiWebRtcConnector(
    private val onConnected: (callId: String) -> Unit,
    private val onDisconnected: (reason: String) -> Unit,
    private val onAiPcmAudio: (pcmBytes: ByteArray, sampleRate: Int) -> Unit,
    private val onJsonEvent: (JSONObject) -> Unit,
    private val onHangupRequested: (reason: String) -> Unit
) {
    companion object {
        private const val TAG = "AiWebRtcConnector"
    }

    private val connected = AtomicBoolean(false)
    private var webSocket: WebSocket? = null
    private var activeCallId: String = ""

    private val httpClient: OkHttpClient = buildLanFriendlyOkHttpClient()

    @SuppressLint("CustomX509TrustManager", "TrustAllX509TrustManager")
    private fun buildLanFriendlyOkHttpClient(): OkHttpClient {
        // Allows connecting to Tamil Voice AI's local self-signed LAN HTTPS cert (scripts/start_linux.sh lan)
        val trustAllCerts = arrayOf<TrustManager>(object : X509TrustManager {
            override fun checkClientTrusted(chain: Array<X509Certificate>, authType: String) = Unit
            override fun checkServerTrusted(chain: Array<X509Certificate>, authType: String) = Unit
            override fun getAcceptedIssuers(): Array<X509Certificate> = emptyArray()
        })
        val sslContext = SSLContext.getInstance("TLS").apply {
            init(null, trustAllCerts, SecureRandom())
        }
        return OkHttpClient.Builder()
            .sslSocketFactory(sslContext.socketFactory, trustAllCerts[0] as X509TrustManager)
            .hostnameVerifier { _, _ -> true }
            .connectTimeout(8, TimeUnit.SECONDS)
            .readTimeout(0, TimeUnit.MILLISECONDS)
            .pingInterval(20, TimeUnit.SECONDS)
            .build()
    }

    fun isConnected(): Boolean = connected.get()

    fun getCallId(): String = activeCallId

    /** Query `GET /api/cellular/status` to check `ENABLE_CELLULAR_CALLS` and active persona/model. */
    fun fetchCellularStatus(baseUrl: String): JSONObject {
        val clean = baseUrl.trim().trimEnd('/')
        val req = Request.Builder().url("$clean/api/cellular/status").get().build()
        httpClient.newCall(req).execute().use { resp ->
            val body = resp.body?.string() ?: "{}"
            if (!resp.isSuccessful) {
                throw IllegalStateException("HTTP ${resp.code}: $body")
            }
            return JSONObject(body)
        }
    }

    /** Negotiate a WebRTC SDP offer against `POST /api/cellular/offer` when using WebRTC transport. */
    fun postCellularWebRtcOffer(baseUrl: String, sdpOffer: String, callerNumber: String): JSONObject {
        val clean = baseUrl.trim().trimEnd('/')
        val payload = JSONObject().apply {
            put("sdp", sdpOffer)
            put("type", "offer")
            put("caller_number", callerNumber)
        }
        val req = Request.Builder()
            .url("$clean/api/cellular/offer")
            .post(payload.toString().toRequestBody("application/json".toMediaType()))
            .build()
        httpClient.newCall(req).execute().use { resp ->
            val body = resp.body?.string() ?: "{}"
            if (!resp.isSuccessful) {
                throw IllegalStateException("HTTP ${resp.code}: $body")
            }
            return JSONObject(body)
        }
    }

    /** Open the real-time full-duplex `/ws/cellular` bridge session. */
    fun connect(
        baseUrl: String,
        callerNumber: String = "Unknown",
        inputSampleRate: Int = 16000,
        outputSampleRate: Int = 24000,
        autoGreet: Boolean = true,
        audioMode: String = "bluetooth_hfp"
    ) {
        disconnect("reconnecting")

        val wsBase = baseUrl.trim().trimEnd('/')
            .replaceFirst("https://", "wss://", ignoreCase = true)
            .replaceFirst("http://", "ws://", ignoreCase = true)

        val encodedCaller = URLEncoder.encode(callerNumber, "UTF-8")
        val wsUrl = "$wsBase/ws/cellular?caller=$encodedCaller&in_sr=$inputSampleRate&out_sr=$outputSampleRate"
        Log.i(TAG, "Connecting to Tamil Voice AI cellular bridge: $wsUrl (audioMode=$audioMode)")

        val req = Request.Builder().url(wsUrl).build()
        webSocket = httpClient.newWebSocket(req, object : WebSocketListener() {
            override fun onOpen(webSocket: WebSocket, response: Response) {
                connected.set(true)
                Log.i(TAG, "Cellular WS bridge opened")
                val answered = JSONObject().apply {
                    put("type", "call_answered")
                    put("caller_number", callerNumber)
                    put("input_sample_rate", inputSampleRate)
                    put("output_sample_rate", outputSampleRate)
                    put("audio_mode", audioMode)
                    put("auto_greet", autoGreet)
                    put("voice_playback", true)
                }
                webSocket.send(answered.toString())
            }

            override fun onMessage(ws: WebSocket, text: String) {
                try {
                    val json = JSONObject(text)
                    val mtype = json.optString("type")
                    if (mtype == "session_ready") {
                        activeCallId = json.optString("call_id", "")
                        onConnected(activeCallId)
                    } else if (mtype == "hangup_call") {
                        onHangupRequested(json.optString("reason", "session_complete"))
                    }
                    onJsonEvent(json)
                } catch (e: Exception) {
                    Log.w(TAG, "Malformed JSON from backend: ${e.message}")
                }
            }

            override fun onMessage(ws: WebSocket, bytes: ByteString) {
                val arr = bytes.toByteArray()
                // Decode `PCM2` framing: 4-byte magic "PCM2" + 4-byte LE uint32 sample_rate + PCM16 samples
                if (arr.size > 8 &&
                    arr[0] == 'P'.code.toByte() &&
                    arr[1] == 'C'.code.toByte() &&
                    arr[2] == 'M'.code.toByte() &&
                    arr[3] == '2'.code.toByte()
                ) {
                    val sampleRate = ByteBuffer.wrap(arr, 4, 4).order(ByteOrder.LITTLE_ENDIAN).int
                    val pcm = arr.copyOfRange(8, arr.size)
                    onAiPcmAudio(pcm, if (sampleRate in 8000..48000) sampleRate else 24000)
                }
            }

            override fun onClosing(ws: WebSocket, code: Int, reason: String) {
                connected.set(false)
                ws.close(1000, null)
                onDisconnected("closed($code): $reason")
            }

            override fun onFailure(ws: WebSocket, t: Throwable, response: Response?) {
                connected.set(false)
                Log.w(TAG, "Cellular WS bridge failure: ${t.message}")
                onDisconnected("error: ${t.message ?: "connection_failed"}")
            }
        })
    }

    fun sendPcm16Frame(pcmBytes: ByteArray) {
        if (!connected.get()) return
        webSocket?.send(pcmBytes.toByteString(0, pcmBytes.size))
    }

    fun sendJson(payload: JSONObject) {
        if (!connected.get()) return
        webSocket?.send(payload.toString())
    }

    fun sendTextMessage(text: String) {
        sendJson(JSONObject().apply {
            put("type", "text_message")
            put("text", text)
            put("voice_playback", true)
        })
    }

    fun sendSilencePrompt(silenceCount: Int) {
        sendJson(JSONObject().apply {
            put("type", "user_silence")
            put("silence_count", silenceCount)
            put("voice_playback", true)
        })
    }

    fun disconnect(reason: String = "client_disconnect") {
        val wasConnected = connected.getAndSet(false)
        try {
            if (wasConnected) {
                webSocket?.send(JSONObject().apply { put("type", "call_ended") }.toString())
            }
            webSocket?.close(1000, reason)
        } catch (_: Exception) {
        }
        webSocket = null
        activeCallId = ""
        if (wasConnected) {
            onDisconnected(reason)
        }
    }
}
