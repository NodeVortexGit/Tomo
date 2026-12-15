package dev.tomo.phone

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import java.net.URLEncoder

class InternetLinkTest {
    private val link = "https://tube-brave-first-mai.trycloudflare.com/#k=AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8"

    @Test
    fun theLinkHoldsTheAddressAndTheKey() {
        val parsed = InternetLink.parse(link)!!
        assertEquals("https://tube-brave-first-mai.trycloudflare.com", parsed.address)
        assertEquals("wss://tube-brave-first-mai.trycloudflare.com/link", parsed.socket)
        assertEquals("tube-brave-first-mai.trycloudflare.com", parsed.host)
        assertArrayEquals(ByteArray(32) { it.toByte() }, parsed.key)
        assertEquals(link, parsed.text)
        assertEquals(parsed, InternetLink.parse(parsed.text))
    }

    @Test
    fun itsFoundWhereverItComesFrom() {
        val expected = InternetLink.parse(link)
        // From the page in a browser: tomo://link?l=… (encodeURIComponent of the page's address).
        assertEquals(expected, InternetLink.parse("tomo://link?l=" + URLEncoder.encode(link, "UTF-8")))
        // Tomo's whole line from the chat, pasted.
        assertEquals(expected, InternetLink.parse("Tomo from anywhere: $link\nScan the code with your phone."))
        assertEquals(expected, InternetLink.parse("($link)."))
        assertEquals(expected, InternetLink.parse(link.replace("https://TUBE".lowercase(), "https://TUBE")))
    }

    @Test
    fun whatIsntTomosLinkIsLeftOut() {
        assertNull(InternetLink.parse(null))
        assertNull(InternetLink.parse(""))
        assertNull(InternetLink.parse("https://tube-brave-first-mai.trycloudflare.com/"))
        assertNull(InternetLink.parse("https://tube-brave-first-mai.trycloudflare.com/#k=short"))
        assertNull(InternetLink.parse(link.replace("https://", "http://")))
        assertNull(InternetLink.parse("https://user@tube-brave-first-mai.trycloudflare.com/#k=AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8"))
        assertNull(InternetLink.parse("tomo://link?x=1"))
    }
}
