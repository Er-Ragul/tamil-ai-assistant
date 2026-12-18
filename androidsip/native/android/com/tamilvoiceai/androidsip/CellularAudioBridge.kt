package com.tamilvoiceai.androidsip

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import android.os.Build
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.sqrt

/**
 * Full-duplex Android audio bridge connecting incoming Cellular SIM call audio
 * to the Tamil Voice AI backend.
 *
 * Key Android 12–16 cellular routing fixes:
 * - Never overwrites Telecom's `MODE_IN_CALL` with `MODE_IN_COMMUNICATION` during an active SIM call
 *   (which otherwise causes Android's AudioDeviceBroker to snap the call back to the quiet earpiece).
 * - Routes AI playback via `USAGE_MEDIA` + `preferredDevice = TYPE_BUILTIN_SPEAKER` with soft-limited
 *   1.6x gain and raised speaker volume so the bottom loudspeaker couples strongly into the cellular
 *   uplink microphone (avoiding the modem's `VOICE_CALL` downlink AEC cancellation).
 * - Uses exact duration-tracked half-duplex ducking (`aiPlaybackEndsAtMs`) instead of flushing
 *   AudioTrack on `turn_complete`, preventing audio truncation AND preventing the AI from hearing itself.
 * - Disables hardware AEC on `AudioRecord` during speakerphone acoustic bridging so the mic actually
 *   captures the remote caller's voice from the speakerphone.
 */
class CellularAudioBridge(
    private val context: Context,
    private val onCapturedPcmFrame: (ByteArray) -> Unit,
    private val onAudioLevel: ((Double) -> Unit)? = null
) {
    companion object {
        private const val TAG = "CellularAudioBridge"
        const val CAPTURE_SAMPLE_RATE = 16000
        const val CAPTURE_FRAME_BYTES = 1024 // 512 samples = 32 ms @ 16 kHz (matches Silero VAD)
        private const val PLAYBACK_TAIL_GUARD_MS = 380L
        private const val SPEAKER_BRIDGE_GAIN = 1.65f
    }

    private val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
    private val running = AtomicBoolean(false)
    private val aiPlaybackEndsAtMs = AtomicLong(0L)

    private var audioRecord: AudioRecord? = null
    private var aec: AcousticEchoCanceler? = null
    private var noiseSuppressor: NoiseSuppressor? = null
    private var captureThread: Thread? = null

    private var audioTrack: AudioTrack? = null
    private var currentPlaybackRate = 24000
    private val trackLock = Any()

    @Volatile
    var useSpeakerphoneBridge: Boolean = true

    @Volatile
    var halfDuplexDucking: Boolean = true

    private var wasInCellularCall: Boolean = false
    private var prevAudioMode: Int = AudioManager.MODE_NORMAL
    private var prevSpeakerphoneOn: Boolean = false
    private var prevMusicVol: Int = -1
    private var prevVoiceVol: Int = -1

    private fun findBuiltinSpeakerOutput(): AudioDeviceInfo? {
        return try {
            val outputs = audioManager.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
            outputs.firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER }
        } catch (_: Exception) {
            null
        }
    }

    private fun routeSpeakerphoneForCall() {
        try {
            // Ensure cellular uplink mic is NOT muted
            audioManager.isMicrophoneMute = false

            if (useSpeakerphoneBridge) {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    val speakerComm = audioManager.availableCommunicationDevices
                        .firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER }
                    if (speakerComm != null) {
                        val ok = audioManager.setCommunicationDevice(speakerComm)
                        Log.i(TAG, "AudioManager.setCommunicationDevice(SPEAKER) -> $ok")
                    }
                }
                @Suppress("DEPRECATION")
                audioManager.isSpeakerphoneOn = true

                // Boost media & call speaker volumes so acoustic bridge works clearly in both directions
                val maxMusic = audioManager.getStreamMaxVolume(AudioManager.STREAM_MUSIC)
                prevMusicVol = audioManager.getStreamVolume(AudioManager.STREAM_MUSIC)
                val targetMusic = (maxMusic * 0.92).toInt().coerceAtLeast(1)
                if (prevMusicVol < targetMusic) {
                    audioManager.setStreamVolume(AudioManager.STREAM_MUSIC, targetMusic, 0)
                }

                val maxVoice = audioManager.getStreamMaxVolume(AudioManager.STREAM_VOICE_CALL)
                prevVoiceVol = audioManager.getStreamVolume(AudioManager.STREAM_VOICE_CALL)
                val targetVoice = (maxVoice * 0.92).toInt().coerceAtLeast(1)
                if (prevVoiceVol < targetVoice) {
                    audioManager.setStreamVolume(AudioManager.STREAM_VOICE_CALL, targetVoice, 0)
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "Speakerphone routing warning: ${e.message}")
        }
    }

    @SuppressLint("MissingPermission")
    fun start() {
        if (!running.compareAndSet(false, true)) return

        try {
            prevAudioMode = audioManager.mode
            @Suppress("DEPRECATION")
            prevSpeakerphoneOn = audioManager.isSpeakerphoneOn
            wasInCellularCall = (prevAudioMode == AudioManager.MODE_IN_CALL)

            // CRITICAL: Only set MODE_IN_COMMUNICATION during standalone test (NOT during active SIM call),
            // otherwise Android 12–16 Telecom resets the call audio route back to EARPIECE!
            if (!wasInCellularCall) {
                audioManager.mode = AudioManager.MODE_IN_COMMUNICATION
            }
            routeSpeakerphoneForCall()
            // Ask Telecom InCallService (if default dialer role is held) to force call audio to SPEAKER
            if (useSpeakerphoneBridge) {
                CellularBridgeCoordinator.requestTelecomSpeakerRoute()
            }
        } catch (e: Exception) {
            Log.w(TAG, "AudioManager init warning: ${e.message}")
        }

        val minBuf = AudioRecord.getMinBufferSize(
            CAPTURE_SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        ).coerceAtLeast(CAPTURE_FRAME_BYTES * 4)

        // During speakerphone acoustic bridging on a SIM call, prefer VOICE_RECOGNITION / MIC
        // (clean raw capture that does NOT echo-cancel the remote caller's voice from the speakerphone!).
        val sources = if (wasInCellularCall && useSpeakerphoneBridge) {
            intArrayOf(
                MediaRecorder.AudioSource.VOICE_RECOGNITION,
                MediaRecorder.AudioSource.MIC,
                MediaRecorder.AudioSource.VOICE_COMMUNICATION
            )
        } else {
            intArrayOf(
                MediaRecorder.AudioSource.VOICE_COMMUNICATION,
                MediaRecorder.AudioSource.VOICE_RECOGNITION,
                MediaRecorder.AudioSource.MIC
            )
        }

        var rec: AudioRecord? = null
        for (src in sources) {
            try {
                val candidate = AudioRecord(
                    src,
                    CAPTURE_SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    minBuf
                )
                if (candidate.state == AudioRecord.STATE_INITIALIZED) {
                    rec = candidate
                    Log.i(TAG, "Initialized AudioRecord with source=$src, inCall=$wasInCellularCall, buf=$minBuf")
                    break
                } else {
                    candidate.release()
                }
            } catch (e: Exception) {
                Log.w(TAG, "AudioRecord source=$src failed: ${e.message}")
            }
        }

        if (rec == null) {
            running.set(false)
            Log.e(TAG, "Unable to initialize any AudioRecord source")
            return
        }

        audioRecord = rec
        val sessionId = rec.audioSessionId
        try {
            // Only enable hardware AEC when NOT doing cellular speakerphone acoustic bridging
            // (hardware AEC cancels the remote caller's voice coming out of the speakerphone!).
            // Our duration-tracked half-duplex ducking prevents the AI from hearing its own TTS.
            if (!(wasInCellularCall && useSpeakerphoneBridge) && AcousticEchoCanceler.isAvailable()) {
                aec = AcousticEchoCanceler.create(sessionId)?.apply { enabled = true }
            }
            if (NoiseSuppressor.isAvailable()) {
                noiseSuppressor = NoiseSuppressor.create(sessionId)?.apply { enabled = true }
            }
        } catch (e: Exception) {
            Log.w(TAG, "AudioFX init warning: ${e.message}")
        }

        ensureAudioTrack(24000)

        rec.startRecording()
        captureThread = Thread({
            android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_URGENT_AUDIO)
            val frame = ByteArray(CAPTURE_FRAME_BYTES)
            var frameCounter = 0
            while (running.get()) {
                val read = try {
                    rec.read(frame, 0, frame.size)
                } catch (_: Exception) {
                    -1
                }
                if (read <= 0) continue

                // Half-duplex ducking while AI audio is actively playing out of speaker + tail guard
                if (halfDuplexDucking && System.currentTimeMillis() < aiPlaybackEndsAtMs.get()) {
                    continue
                }

                val payload = if (read == frame.size) frame.copyOf() else frame.copyOfRange(0, read)
                onCapturedPcmFrame(payload)

                frameCounter++
                if (frameCounter % 6 == 0 && onAudioLevel != null) {
                    onAudioLevel.invoke(computeRms(payload))
                }
            }
        }, "CellularAudioCapture").apply { start() }
    }

    private fun ensureAudioTrack(sampleRate: Int) {
        synchronized(trackLock) {
            if (audioTrack != null && currentPlaybackRate == sampleRate) return
            try {
                audioTrack?.stop()
                audioTrack?.release()
            } catch (_: Exception) {
            }

            currentPlaybackRate = sampleRate
            val minOut = AudioTrack.getMinBufferSize(
                sampleRate,
                AudioFormat.CHANNEL_OUT_MONO,
                AudioFormat.ENCODING_PCM_16BIT
            ).coerceAtLeast(sampleRate / 4 * 2)

            // CRITICAL: Use USAGE_MEDIA when speakerphone bridging during a SIM call so audio
            // plays loudly out of the bottom loudspeaker right next to the cellular mic instead
            // of being routed to the earpiece or stripped by the cellular modem's VOICE_CALL AEC!
            val usage = if (useSpeakerphoneBridge) {
                AudioAttributes.USAGE_MEDIA
            } else {
                AudioAttributes.USAGE_VOICE_COMMUNICATION
            }

            val attrs = AudioAttributes.Builder()
                .setUsage(usage)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build()

            val fmt = AudioFormat.Builder()
                .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                .setSampleRate(sampleRate)
                .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                .build()

            val track = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                AudioTrack.Builder()
                    .setAudioAttributes(attrs)
                    .setAudioFormat(fmt)
                    .setBufferSizeInBytes(minOut)
                    .setTransferMode(AudioTrack.MODE_STREAM)
                    .build()
            } else {
                @Suppress("DEPRECATION")
                AudioTrack(
                    attrs,
                    fmt,
                    minOut,
                    AudioTrack.MODE_STREAM,
                    AudioManager.AUDIO_SESSION_ID_GENERATE
                )
            }

            if (useSpeakerphoneBridge) {
                val speakerDev = findBuiltinSpeakerOutput()
                if (speakerDev != null) {
                    track.preferredDevice = speakerDev
                }
            }
            track.setVolume(AudioTrack.getMaxVolume())
            track.play()
            audioTrack = track
            Log.i(TAG, "AudioTrack ready @ ${sampleRate}Hz (usage=$usage, speakerBridge=$useSpeakerphoneBridge, buf=$minOut)")
        }
    }

    private fun applySoftBoost(pcmBytes: ByteArray, gain: Float): ByteArray {
        if (gain <= 1.01f) return pcmBytes
        val out = ByteArray(pcmBytes.size)
        val src = ByteBuffer.wrap(pcmBytes).order(ByteOrder.LITTLE_ENDIAN)
        val dst = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
        val samples = pcmBytes.size / 2
        for (i in 0 until samples) {
            val boosted = (src.short.toFloat() * gain).toInt().coerceIn(-32767, 32767)
            dst.putShort(boosted.toShort())
        }
        return out
    }

    fun playPcm16(pcmBytes: ByteArray, sampleRate: Int) {
        if (!running.get() || pcmBytes.isEmpty()) return
        synchronized(trackLock) {
            ensureAudioTrack(sampleRate)
            // Keep speakerphone active before playing AI reply into the call
            if (useSpeakerphoneBridge) {
                CellularBridgeCoordinator.requestTelecomSpeakerRoute()
            }
            val samplesCount = pcmBytes.size / 2
            val chunkDurMs = (samplesCount * 1000L) / sampleRate.coerceAtLeast(8000)
            val now = System.currentTimeMillis()
            val prevEnd = aiPlaybackEndsAtMs.get()
            val newEnd = maxOf(now, prevEnd) + chunkDurMs + PLAYBACK_TAIL_GUARD_MS
            aiPlaybackEndsAtMs.set(newEnd)

            val toWrite = if (useSpeakerphoneBridge) {
                applySoftBoost(pcmBytes, SPEAKER_BRIDGE_GAIN)
            } else {
                pcmBytes
            }
            try {
                audioTrack?.write(toWrite, 0, toWrite.size)
            } catch (e: Exception) {
                Log.w(TAG, "AudioTrack write error: ${e.message}")
            }
        }
    }

    /** Called ONLY on explicit cancel / barge-in — never on normal turn_complete! */
    fun interruptPlayback() {
        aiPlaybackEndsAtMs.set(0L)
        synchronized(trackLock) {
            try {
                audioTrack?.pause()
                audioTrack?.flush()
                audioTrack?.play()
            } catch (_: Exception) {
            }
        }
    }

    fun stop() {
        if (!running.compareAndSet(true, false)) return
        aiPlaybackEndsAtMs.set(0L)

        try {
            captureThread?.interrupt()
            captureThread?.join(500)
        } catch (_: Exception) {
        }
        captureThread = null

        try {
            aec?.release()
            noiseSuppressor?.release()
        } catch (_: Exception) {
        }
        aec = null
        noiseSuppressor = null

        try {
            audioRecord?.stop()
            audioRecord?.release()
        } catch (_: Exception) {
        }
        audioRecord = null

        synchronized(trackLock) {
            try {
                audioTrack?.pause()
                audioTrack?.flush()
                audioTrack?.stop()
                audioTrack?.release()
            } catch (_: Exception) {
            }
            audioTrack = null
        }

        try {
            if (prevMusicVol >= 0) {
                audioManager.setStreamVolume(AudioManager.STREAM_MUSIC, prevMusicVol, 0)
                prevMusicVol = -1
            }
            if (prevVoiceVol >= 0) {
                audioManager.setStreamVolume(AudioManager.STREAM_VOICE_CALL, prevVoiceVol, 0)
                prevVoiceVol = -1
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                audioManager.clearCommunicationDevice()
            }
            @Suppress("DEPRECATION")
            audioManager.isSpeakerphoneOn = prevSpeakerphoneOn
            if (!wasInCellularCall) {
                audioManager.mode = prevAudioMode
            }
        } catch (_: Exception) {
        }
        Log.i(TAG, "CellularAudioBridge stopped")
    }

    private fun computeRms(pcm16: ByteArray): Double {
        val count = pcm16.size / 2
        if (count == 0) return 0.0
        val bb = ByteBuffer.wrap(pcm16).order(ByteOrder.LITTLE_ENDIAN)
        var sumSq = 0.0
        for (i in 0 until count) {
            val s = bb.short.toDouble() / 32768.0
            sumSq += s * s
        }
        return sqrt(sumSq / count)
    }
}
