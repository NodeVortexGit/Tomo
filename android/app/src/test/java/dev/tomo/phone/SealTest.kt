package dev.tomo.phone

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Test
import java.security.GeneralSecurityException
import kotlin.random.Random

/** The seal as tomo/remote.py has it: the same numbers as tests/test_remote.py's, and the page's. */
class SealTest {
    private val key = ByteArray(32) { it.toByte() }
    private val clientNonce = ByteArray(16) { (0x20 + it).toByte() }
    private val serverNonce = ByteArray(16) { (0x30 + it).toByte() }
    private val hello = """{"type":"hello","device":"test","version":1}""".toByteArray()

    private fun hex(bytes: ByteArray) = bytes.joinToString("") { "%02x".format(it) }
    private fun bytes(hex: String) = ByteArray(hex.length / 2) { hex.substring(it * 2, it * 2 + 2).toInt(16).toByte() }

    @Test
    fun hkdfIsRfc5869() {
        val okm = Seal.hkdf(ByteArray(22) { 0x0b }, ByteArray(13) { it.toByte() }, ByteArray(10) { (0xf0 + it).toByte() }, 42)
        assertEquals("3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865", hex(okm))
    }

    @Test
    fun theKeysAndASealedMessageAreAsTomoHasThem() {
        val (toServer, toClient) = Seal.sessionKeys(key, clientNonce, serverNonce)
        assertEquals("5d825df4ef044c8b029a6c8308e55b5a05d39851febee39622a9136fd0840bb6", hex(toServer))
        assertEquals("72bf2645620d0ad55896e004a66b216ee4ed3901b3f49cd76588fd79e5f2c803", hex(toClient))
        val frames = Sealer(toServer).seal(hello)
        assertEquals(1, frames.size)
        assertEquals(
            "b1a745f4dfc417568bece357b22337a7d4f98a4dd770f1efe2f6988cd1a8bad03d20defe642c4d1c57222751fd16ddd5" +
                "3f26c7c3c38c12a1374b671f3f",
            hex(frames[0]),
        )
        // What Tomo seals second, to the phone.
        val opener = Opener(toClient)
        opener.open(Sealer(toClient).seal("""{"type":"line"}""".toByteArray())[0]) // its first
        val line = opener.open(
            bytes(
                "64b28ba486a117de756b0f53aa1a9d22e35427e772c0ae4e54e724eb359071ffacad1d4d9229a3b75b66a0d9b471" +
                    "00342fdafeeb08d5040e",
            ),
        )
        assertEquals("""{"type":"line","text":"Здравей"}""", String(line!!, Charsets.UTF_8))
    }

    @Test
    fun aLongMessageGoesInPiecesAndComesOutWhole() {
        val (toServer, _) = Seal.sessionKeys(key, clientNonce, serverNonce)
        val sealer = Sealer(toServer)
        val opener = Opener(toServer)
        for (size in listOf(Seal.CHUNK * 2 + 5, 0, Seal.CHUNK)) {
            val message = Random.nextBytes(size)
            val frames = sealer.seal(message)
            assertEquals(maxOf(1, (size + Seal.CHUNK - 1) / Seal.CHUNK), frames.size)
            val opened = frames.map { opener.open(it) }
            opened.dropLast(1).forEach { assertNull(it) }
            assertArrayEquals(message, opened.last())
        }
    }

    @Test
    fun aMessageSealedOtherwiseDoesntOpen() {
        val (toServer, toClient) = Seal.sessionKeys(key, clientNonce, serverNonce)
        val first = Sealer(toServer).seal(hello)[0]
        assertThrows(GeneralSecurityException::class.java) { Opener(toClient).open(first) } // the other way's key
        val opener = Opener(toServer)
        opener.open(first)
        assertThrows(GeneralSecurityException::class.java) { opener.open(first) } // the same again
        val changed = first.copyOf().also { it[3] = (it[3].toInt() xor 1).toByte() }
        assertThrows(GeneralSecurityException::class.java) { Opener(toServer).open(changed) }
        val long = Sealer(toServer).seal(ByteArray(11))[0]
        assertThrows(IllegalStateException::class.java) { Opener(toServer, limit = 10).open(long) }
    }

    @Test
    fun theNonceCountsBigEndian() {
        assertEquals("000000000000000000000000", hex(Seal.counted(0)))
        assertEquals("000000000000000000000102", hex(Seal.counted(258)))
    }
}
