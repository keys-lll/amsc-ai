package com.example.driverhmi

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ServerIpTest {

    @Test
    fun parsePlainIpAddsHttpAndDefaultPort() {
        assertEquals("http://192.168.1.50:5001/", parseBackendUrl("192.168.1.50"))
        assertEquals("http://192.168.1.50:5001/", parseBackendUrl("  192.168.1.50  "))
        assertEquals("http://rk3588.local:5001/", parseBackendUrl("rk3588.local"))
    }

    @Test
    fun parseIpWithCustomPortKeepsPort() {
        assertEquals("http://192.168.1.50:8080/", parseBackendUrl("192.168.1.50:8080"))
        assertEquals("http://10.0.2.2:5001/", parseBackendUrl("10.0.2.2:5001"))
    }

    @Test
    fun parseFullUrlNormalizesTrailingSlash() {
        assertEquals("http://192.168.1.50:5001/", parseBackendUrl("http://192.168.1.50:5001"))
        assertEquals("http://192.168.1.50:5001/", parseBackendUrl("http://192.168.1.50:5001/"))
        assertEquals("https://example.com/", parseBackendUrl("https://example.com"))
    }

    @Test
    fun parseInvalidInputsReturnNull() {
        assertNull(parseBackendUrl(""))
        assertNull(parseBackendUrl("   "))
        assertNull(parseBackendUrl("192.168.1.50 5001"))
        assertNull(parseBackendUrl("ftp://192.168.1.50:5001"))
        assertNull(parseBackendUrl("http://"))
        assertNull(parseBackendUrl("192.168.1.50:99999"))
    }

    @Test
    fun deriveCameraEndpointUsesSameHostOnPort5002() {
        assertEquals(
            "http://192.168.1.50:5002/camera/frame",
            deriveCameraEndpoint("http://192.168.1.50:5001/")
        )
        assertEquals(
            "http://10.0.2.2:5002/camera/frame",
            deriveCameraEndpoint("http://10.0.2.2:5001/")
        )
        assertNull(deriveCameraEndpoint("not-a-url"))
    }

    @Test
    fun formatBaseUrlShortStripsHttpAndTrailingSlash() {
        assertEquals("192.168.1.50:5001", formatBaseUrlShort("http://192.168.1.50:5001/"))
        assertEquals("https://example.com", formatBaseUrlShort("https://example.com/"))
    }
}
