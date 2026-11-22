package com.example.driverhmi

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class NpuAudioRecorderTest {

    @Test
    fun pcm16ToWavProducesValid44ByteHeader() {
        val pcm = ByteArray(3200) // 100ms @ 16kHz mono 16-bit
        val wav = pcm16ToWav(pcm, sampleRate = 16000, channels = 1)
        assertEquals(44 + 3200, wav.size)
        assertEquals("RIFF", String(wav, 0, 4, Charsets.US_ASCII))
        assertEquals("WAVE", String(wav, 8, 4, Charsets.US_ASCII))
        val bb = ByteBuffer.wrap(wav).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals(3200 + 36, bb.getInt(4))
        assertEquals(16000, bb.getInt(24))
        assertEquals(3200, bb.getInt(40))
    }

    @Test
    fun computeRmsMeasuresSignalLevel() {
        assertEquals(0.0, computeRms(ShortArray(100), 100), 1e-6)
        val loud = ShortArray(100) { 1000 }
        assertEquals(1000.0, computeRms(loud, 100), 1e-6)
        assertTrue(computeRms(loud, 100) > 650.0)
    }
}
