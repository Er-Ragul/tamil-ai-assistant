package com.tamilvoiceai.androidsip

import android.util.Log
import org.json.JSONObject
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.Inet4Address
import java.net.InetAddress
import java.net.NetworkInterface
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs

/**
 * Pure-Kotlin RFC 3261 SIP Trunk UAS + RTP G.711 u-law (PCMU / 8 kHz) Engine.
 *
 * Allows the Android device to act directly as a local SIP Trunk gateway:
 * - Accepts incoming SIP INVITE (e.g. from Asterisk, FreeSWITCH, GSM/SIM trunk, or SIP softphone)
 * - Negotiates RTP PCMU (payload type 0, 8000 Hz)
 * - Bridges bidirectional RTP audio <-> Tamil Voice AI `/ws/cellular` (8 kHz -> 16 kHz STT, 8 kHz TTS -> RTP)
 * - Cleanly terminates SIP dialog on BYE or AI `hangup_call`
 */
class SipTrunkEngine(
    private val onEvent: (eventName: String, detail: String) -> Unit
) {
    companion object {
        private const val TAG = "SipTrunkEngine"
        private const val RTP_PAYLOAD_PCMU = 0
        private const val RTP_SAMPLES_PER_PACKET = 160 // 20 ms @ 8 kHz
    }

    private val running = AtomicBoolean(false)
    private var sipSocket: DatagramSocket? = null
    private var rtpSocket: DatagramSocket? = null
    private var sipThread: Thread? = null
    private var rtpRecvThread: Thread? = null
    private var aiConnector: AiWebRtcConnector? = null

    @Volatile
    private var sipPort: Int = 5060

    @Volatile
    private var rtpLocalPort: Int = 10000

    @Volatile
    private var backendUrl: String = "http://192.168.1.7:8000"

    @Volatile
    private var activeSipCallId: String? = null

    @Volatile
    private var remoteRtpAddress: InetAddress? = null

    @Volatile
    private var remoteRtpPort: Int = 0

    @Volatile
    private var remoteSipAddress: InetAddress? = null

    @Volatile
    private var remoteSipPort: Int = 5060

    private var rtpSeq: Int = 1
    private var rtpTimestamp: Long = 0
    private val rtpSsrc: Int = (System.currentTimeMillis() and 0x7FFFFFFFL).toInt()
    private val outboundUlawBuffer = java.io.ByteArrayOutputStream()
    private val outboundLock = Any()

    fun isRunning(): Boolean = running.get()

    fun getLocalIpAddress(): String {
        try {
            val interfaces = NetworkInterface.getNetworkInterfaces()
            while (interfaces.hasMoreElements()) {
                val intf = interfaces.nextElement()
                if (!intf.isUp || intf.isLoopback) continue
                val addrs = intf.inetAddresses
                while (addrs.hasMoreElements()) {
                    val addr = addrs.nextElement()
                    if (addr is Inet4Address && !addr.isLoopbackAddress) {
                        return addr.hostAddress ?: "127.0.0.1"
                    }
                }
            }
        } catch (_: Exception) {
        }
        return "127.0.0.1"
    }

    fun start(listenPort: Int, aiBackendUrl: String) {
        if (!running.compareAndSet(false, true)) return
        sipPort = listenPort
        backendUrl = aiBackendUrl

        try {
            sipSocket = DatagramSocket(sipPort).apply { reuseAddress = true }
            rtpSocket = DatagramSocket(0).apply { reuseAddress = true }
            rtpLocalPort = rtpSocket!!.localPort
        } catch (e: Exception) {
            running.set(false)
            onEvent("sip_error", "Failed to bind SIP UDP port $sipPort: ${e.message}")
            return
        }

        val localIp = getLocalIpAddress()
        onEvent("sip_listening", "SIP Trunk listening on udp://$localIp:$sipPort (RTP:$rtpLocalPort)")

        sipThread = Thread({ listenSipLoop(localIp) }, "SipTrunkUDP").apply { start() }
        rtpRecvThread = Thread({ listenRtpLoop() }, "SipRtpRecv").apply { start() }
    }

    fun stop() {
        if (!running.compareAndSet(true, false)) return
        endActiveSipCall("trunk_stopped")
        try { sipSocket?.close() } catch (_: Exception) {}
        try { rtpSocket?.close() } catch (_: Exception) {}
        sipSocket = null
        rtpSocket = null
        sipThread?.interrupt()
        rtpRecvThread?.interrupt()
        sipThread = null
        rtpRecvThread = null
        onEvent("sip_stopped", "SIP Trunk stopped")
    }

    private fun listenSipLoop(localIp: String) {
        val buf = ByteArray(4096)
        while (running.get()) {
            try {
                val pkt = DatagramPacket(buf, buf.size)
                sipSocket?.receive(pkt) ?: break
                val msg = String(pkt.data, 0, pkt.length, Charsets.UTF_8)
                handleSipMessage(msg, pkt.address, pkt.port, localIp)
            } catch (e: Exception) {
                if (running.get()) {
                    Log.w(TAG, "SIP receive error: ${e.message}")
                }
            }
        }
    }

    private fun handleSipMessage(msg: String, srcAddr: InetAddress, srcPort: Int, localIp: String) {
        val lines = msg.split("\r\n", "\n")
        val startLine = lines.firstOrNull()?.trim() ?: return

        val headers = mutableMapOf<String, String>()
        for (line in lines.drop(1)) {
            if (line.isBlank()) break
            val idx = line.indexOf(':')
            if (idx > 0) {
                val key = line.substring(0, idx).trim().lowercase()
                val value = line.substring(idx + 1).trim()
                if (!headers.containsKey(key)) headers[key] = value
            }
        }

        val via = headers["via"] ?: ""
        val from = headers["from"] ?: ""
        val to = headers["to"] ?: ""
        val callId = headers["call-id"] ?: ""
        val cseq = headers["cseq"] ?: ""

        when {
            startLine.startsWith("OPTIONS ", ignoreCase = true) -> {
                sendSipResponse(srcAddr, srcPort, "200 OK", via, from, "$to;tag=tvai01", callId, cseq, null)
            }
            startLine.startsWith("REGISTER ", ignoreCase = true) -> {
                sendSipResponse(srcAddr, srcPort, "200 OK", via, from, "$to;tag=tvai01", callId, cseq, null)
                onEvent("sip_register", "SIP peer registered from ${srcAddr.hostAddress}:$srcPort")
            }
            startLine.startsWith("INVITE ", ignoreCase = true) -> {
                sendSipResponse(srcAddr, srcPort, "100 Trying", via, from, to, callId, cseq, null)
                val (rIp, rPort) = parseSdpMediaEndpoint(msg, srcAddr.hostAddress ?: "127.0.0.1")
                remoteRtpAddress = InetAddress.getByName(rIp)
                remoteRtpPort = rPort
                remoteSipAddress = srcAddr
                remoteSipPort = srcPort
                activeSipCallId = callId

                val sdp = buildString {
                    append("v=0\r\n")
                    append("o=tamilvoiceai 1001 1001 IN IP4 $localIp\r\n")
                    append("s=TamilVoiceAI-SIP-Trunk\r\n")
                    append("c=IN IP4 $localIp\r\n")
                    append("t=0 0\r\n")
                    append("m=audio $rtpLocalPort RTP/AVP 0\r\n")
                    append("a=rtpmap:0 PCMU/8000\r\n")
                    append("a=sendrecv\r\n")
                }
                sendSipResponse(
                    srcAddr,
                    srcPort,
                    "200 OK",
                    via,
                    from,
                    "$to;tag=tvai99",
                    callId,
                    cseq,
                    sdp,
                    contact = "<sip:ai@$localIp:$sipPort>"
                )
                onEvent("sip_invite_answered", "Answered SIP INVITE from $from (RTP -> $rIp:$rPort)")
                startAiBridgeForSipCall(from)
            }
            startLine.startsWith("ACK ", ignoreCase = true) -> {
                onEvent("sip_ack", "SIP call audio active ($callId)")
            }
            startLine.startsWith("BYE ", ignoreCase = true) || startLine.startsWith("CANCEL ", ignoreCase = true) -> {
                sendSipResponse(srcAddr, srcPort, "200 OK", via, from, "$to;tag=tvai99", callId, cseq, null)
                endActiveSipCall("remote_bye")
                onEvent("sip_bye", "SIP call ended by remote party")
            }
        }
    }

    private fun startAiBridgeForSipCall(callerLabel: String) {
        aiConnector?.disconnect("new_sip_call")
        aiConnector = AiWebRtcConnector(
            onConnected = { cid -> onEvent("sip_ai_connected", "Bridged SIP trunk to AI session $cid") },
            onDisconnected = { reason -> onEvent("sip_ai_disconnected", reason) },
            onAiPcmAudio = { pcmBytes, _ -> sendPcm8kAsRtp(pcmBytes) },
            onJsonEvent = { json ->
                if (json.optString("type") == "transcript") {
                    onEvent("sip_transcript", json.optString("text"))
                } else if (json.optString("type") == "llm_done") {
                    onEvent("sip_reply", json.optString("text"))
                }
            },
            onHangupRequested = { reason ->
                endActiveSipCall(reason)
            }
        ).also {
            // Request 8 kHz input & 8 kHz output from backend so RTP PCMU needs zero heavy resampling!
            it.connect(
                baseUrl = backendUrl,
                callerNumber = callerLabel,
                inputSampleRate = 8000,
                outputSampleRate = 8000,
                autoGreet = true
            )
        }
    }

    private fun endActiveSipCall(reason: String) {
        activeSipCallId = null
        remoteRtpAddress = null
        remoteRtpPort = 0
        aiConnector?.disconnect(reason)
        aiConnector = null
    }

    private fun listenRtpLoop() {
        val buf = ByteArray(2048)
        while (running.get()) {
            try {
                val pkt = DatagramPacket(buf, buf.size)
                rtpSocket?.receive(pkt) ?: break
                if (pkt.length <= 12 || activeSipCallId == null) continue
                // Skip 12-byte RTP header; decode G.711 u-law payload to PCM16 8 kHz for AI backend
                val payloadLen = pkt.length - 12
                val pcm16 = ByteArray(payloadLen * 2)
                val bb = ByteBuffer.wrap(pcm16).order(ByteOrder.LITTLE_ENDIAN)
                for (i in 0 until payloadLen) {
                    bb.putShort(ulawToLinear(pkt.data[12 + i]))
                }
                aiConnector?.sendPcm16Frame(pcm16)
            } catch (_: Exception) {
            }
        }
    }

    private fun sendPcm8kAsRtp(pcm8k: ByteArray) {
        val dstAddr = remoteRtpAddress ?: return
        val dstPort = remoteRtpPort
        if (dstPort <= 0 || rtpSocket == null) return

        val sampleCount = pcm8k.size / 2
        val bb = ByteBuffer.wrap(pcm8k).order(ByteOrder.LITTLE_ENDIAN)
        synchronized(outboundLock) {
            for (i in 0 until sampleCount) {
                outboundUlawBuffer.write(linearToUlaw(bb.short).toInt() and 0xFF)
            }
            val allBytes = outboundUlawBuffer.toByteArray()
            outboundUlawBuffer.reset()

            var offset = 0
            while (offset + RTP_SAMPLES_PER_PACKET <= allBytes.size) {
                val rtpPkt = ByteArray(12 + RTP_SAMPLES_PER_PACKET)
                rtpPkt[0] = 0x80.toByte() // V=2
                rtpPkt[1] = (RTP_PAYLOAD_PCMU and 0x7F).toByte()
                rtpPkt[2] = ((rtpSeq shr 8) and 0xFF).toByte()
                rtpPkt[3] = (rtpSeq and 0xFF).toByte()
                rtpPkt[4] = ((rtpTimestamp shr 24) and 0xFF).toByte()
                rtpPkt[5] = ((rtpTimestamp shr 16) and 0xFF).toByte()
                rtpPkt[6] = ((rtpTimestamp shr 8) and 0xFF).toByte()
                rtpPkt[7] = (rtpTimestamp and 0xFF).toByte()
                rtpPkt[8] = ((rtpSsrc shr 24) and 0xFF).toByte()
                rtpPkt[9] = ((rtpSsrc shr 16) and 0xFF).toByte()
                rtpPkt[10] = ((rtpSsrc shr 8) and 0xFF).toByte()
                rtpPkt[11] = (rtpSsrc and 0xFF).toByte()
                System.arraycopy(allBytes, offset, rtpPkt, 12, RTP_SAMPLES_PER_PACKET)

                try {
                    rtpSocket?.send(DatagramPacket(rtpPkt, rtpPkt.size, dstAddr, dstPort))
                } catch (_: Exception) {
                }

                rtpSeq = (rtpSeq + 1) and 0xFFFF
                rtpTimestamp += RTP_SAMPLES_PER_PACKET
                offset += RTP_SAMPLES_PER_PACKET
                try { Thread.sleep(18) } catch (_: InterruptedException) { break }
            }
            if (offset < allBytes.size) {
                outboundUlawBuffer.write(allBytes, offset, allBytes.size - offset)
            }
        }
    }

    private fun parseSdpMediaEndpoint(sipMsg: String, fallbackIp: String): Pair<String, Int> {
        var ip = fallbackIp
        var port = 0
        for (line in sipMsg.split("\r\n", "\n")) {
            val trimmed = line.trim()
            if (trimmed.startsWith("c=IN IP4 ")) {
                ip = trimmed.removePrefix("c=IN IP4 ").trim().split(" ").first()
            } else if (trimmed.startsWith("m=audio ")) {
                val parts = trimmed.split(" ")
                if (parts.size >= 2) {
                    port = parts[1].toIntOrNull() ?: 0
                }
            }
        }
        return Pair(ip, port)
    }

    private fun sendSipResponse(
        addr: InetAddress,
        port: Int,
        status: String,
        via: String,
        from: String,
        to: String,
        callId: String,
        cseq: String,
        sdpBody: String?,
        contact: String? = null
    ) {
        val bodyBytes = sdpBody?.toByteArray(Charsets.UTF_8) ?: ByteArray(0)
        val resp = buildString {
            append("SIP/2.0 $status\r\n")
            if (via.isNotEmpty()) append("Via: $via\r\n")
            if (from.isNotEmpty()) append("From: $from\r\n")
            if (to.isNotEmpty()) append("To: $to\r\n")
            if (callId.isNotEmpty()) append("Call-ID: $callId\r\n")
            if (cseq.isNotEmpty()) append("CSeq: $cseq\r\n")
            if (!contact.isNullOrEmpty()) append("Contact: $contact\r\n")
            if (bodyBytes.isNotEmpty()) {
                append("Content-Type: application/sdp\r\n")
            }
            append("Content-Length: ${bodyBytes.size}\r\n\r\n")
            if (sdpBody != null) append(sdpBody)
        }
        val data = resp.toByteArray(Charsets.UTF_8)
        sipSocket?.send(DatagramPacket(data, data.size, addr, port))
    }

    // Standard ITU-T G.711 u-law <-> 16-bit Linear PCM codec
    private fun ulawToLinear(ulawByte: Byte): Short {
        val u = ulawByte.toInt().inv() and 0xFF
        val sign = u and 0x80
        val exponent = (u shr 4) and 0x07
        val mantissa = u and 0x0F
        var sample = ((mantissa shl 3) + 0x84) shl exponent
        sample -= 0x84
        return (if (sign != 0) -sample else sample).toShort()
    }

    private fun linearToUlaw(pcm: Short): Byte {
        val bias = 0x84
        val clip = 32635
        var sample = pcm.toInt()
        val sign = if (sample < 0) 0x80 else 0
        if (sample < 0) sample = -sample
        if (sample > clip) sample = clip
        sample += bias
        var exponent = 7
        var expMask = 0x4000
        while (exponent > 0 && (sample and expMask) == 0) {
            exponent--
            expMask = expMask shr 1
        }
        val mantissa = (sample shr (exponent + 3)) and 0x0F
        return (sign or (exponent shl 4) or mantissa).inv().toByte()
    }
}
