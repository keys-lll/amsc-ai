package com.example.driverhmi

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.sqrt

/**
 * 16kHz / 16-bit / 單聲道 PCM 錄音器（搭配能量 VAD 自動偵測停頓結束），
 * 錄完封裝成 WAV 送往 RK3588 NPU（SenseVoice RKNN）辨識，完全不依賴 Google 語音服務。
 */
class NpuAudioRecorder(
    private val sampleRate: Int = 16000,
    private val speechRmsThreshold: Double = 650.0,
    private val maxWaitForSpeechMs: Long = 6000L,
    private val silenceStopMs: Long = 1100L,
    private val maxTotalMs: Long = 12000L
) {
    private val stopRequested = AtomicBoolean(false)

    fun requestStop() {
        stopRequested.set(true)
    }

    /**
     * 阻塞錄音直到偵測到語音後靜音停頓、超過上限或被 requestStop() 提前停止。
     * 回傳 WAV 位元組；若完全沒收到聲音或無法啟動錄音則回傳 null。
     */
    @SuppressLint("MissingPermission")
    fun recordWavBlocking(): ByteArray? {
        stopRequested.set(false)
        val minBuf = AudioRecord.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )
        if (minBuf <= 0) return null
        val bufSize = maxOf(minBuf * 2, sampleRate / 5 * 2) // >= 200ms buffer
        val recorder = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            bufSize
        )
        if (recorder.state != AudioRecord.STATE_INITIALIZED) {
            recorder.release()
            return null
        }

        val pcmOut = ByteArrayOutputStream(sampleRate * 2 * 4)
        val shortBuf = ShortArray(sampleRate / 20) // 50ms chunks
        val byteBuf = ByteArray(shortBuf.size * 2)
        val startMs = System.currentTimeMillis()
        var speechDetected = false
        var lastSpeechMs = startMs

        try {
            recorder.startRecording()
            while (!stopRequested.get()) {
                val read = recorder.read(shortBuf, 0, shortBuf.size)
                if (read <= 0) break

                val rms = computeRms(shortBuf, read)
                val now = System.currentTimeMillis()
                if (rms >= speechRmsThreshold) {
                    speechDetected = true
                    lastSpeechMs = now
                }

                // Little-endian PCM16
                var bi = 0
                for (i in 0 until read) {
                    val v = shortBuf[i].toInt()
                    byteBuf[bi++] = (v and 0xFF).toByte()
                    byteBuf[bi++] = ((v ushr 8) and 0xFF).toByte()
                }
                pcmOut.write(byteBuf, 0, read * 2)

                val elapsed = now - startMs
                if (elapsed >= maxTotalMs) break
                if (!speechDetected && elapsed >= maxWaitForSpeechMs) break
                if (speechDetected && (now - lastSpeechMs) >= silenceStopMs) break
            }
        } finally {
            try {
                recorder.stop()
            } catch (_: Exception) {
            }
            recorder.release()
        }

        val pcm = pcmOut.toByteArray()
        if (pcm.size < sampleRate / 4 * 2) return null // < 0.25s too short
        if (!speechDetected && !stopRequested.get()) return null
        return pcm16ToWav(pcm, sampleRate)
    }
}

fun computeRms(samples: ShortArray, count: Int): Double {
    if (count <= 0) return 0.0
    var sumSq = 0.0
    for (i in 0 until count) {
        val v = samples[i].toDouble()
        sumSq += v * v
    }
    return sqrt(sumSq / count)
}

/** 幫 16-bit 單聲道 PCM 加上標準 44-byte RIFF/WAVE 標頭（純函式，方便 JUnit 驗證）。 */
fun pcm16ToWav(pcmData: ByteArray, sampleRate: Int = 16000, channels: Int = 1): ByteArray {
    val bitsPerSample = 16
    val byteRate = sampleRate * channels * bitsPerSample / 8
    val blockAlign = channels * bitsPerSample / 8
    val totalDataLen = pcmData.size + 36
    val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
    header.put("RIFF".toByteArray(Charsets.US_ASCII))
    header.putInt(totalDataLen)
    header.put("WAVE".toByteArray(Charsets.US_ASCII))
    header.put("fmt ".toByteArray(Charsets.US_ASCII))
    header.putInt(16) // PCM fmt chunk size
    header.putShort(1) // PCM format
    header.putShort(channels.toShort())
    header.putInt(sampleRate)
    header.putInt(byteRate)
    header.putShort(blockAlign.toShort())
    header.putShort(bitsPerSample.toShort())
    header.put("data".toByteArray(Charsets.US_ASCII))
    header.putInt(pcmData.size)

    val wav = ByteArray(44 + pcmData.size)
    System.arraycopy(header.array(), 0, wav, 0, 44)
    System.arraycopy(pcmData, 0, wav, 44, pcmData.size)
    return wav
}
