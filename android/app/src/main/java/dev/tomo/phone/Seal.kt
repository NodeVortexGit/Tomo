package dev.tomo.phone

import java.io.ByteArrayOutputStream
import java.security.GeneralSecurityException
import javax.crypto.Cipher
import javax.crypto.Mac
import javax.crypto.spec.GCMParameterSpec
import javax.crypto.spec.SecretKeySpec

/**
 * The internet link's seal, as tomo/remote.py has it (see its notes): keys
 * for each direction from the link's key and both sides' nonces (HKDF-SHA256),
 * then AES-256-GCM, its nonce counting the messages each side has sealed.
 */
object Seal {
    const val KEY_BYTES = 32
    const val NONCE_BYTES = 16
    const val CHUNK = 64 * 1024 // bytes of a message in one WebSocket message
    private val INFO = "tomo link 1".toByteArray(Charsets.US_ASCII)

    /** HKDF-SHA256 (RFC 5869). */
    fun hkdf(key: ByteArray, salt: ByteArray, info: ByteArray, length: Int): ByteArray {
        val extract = Mac.getInstance("HmacSHA256")
        extract.init(SecretKeySpec(if (salt.isEmpty()) ByteArray(32) else salt, "HmacSHA256"))
        val prk = extract.doFinal(key)
        val expand = Mac.getInstance("HmacSHA256")
        expand.init(SecretKeySpec(prk, "HmacSHA256"))
        val out = ByteArrayOutputStream()
        var block = ByteArray(0)
        var counter = 1
        while (out.size() < length) {
            expand.update(block)
            expand.update(info)
            expand.update(counter.toByte())
            block = expand.doFinal()
            out.write(block)
            counter++
        }
        return out.toByteArray().copyOf(length)
    }

    /** The keys for what the phone sends, and for what Tomo sends. */
    fun sessionKeys(key: ByteArray, clientNonce: ByteArray, serverNonce: ByteArray): Pair<ByteArray, ByteArray> {
        val both = hkdf(key, clientNonce + serverNonce, INFO, 64)
        return both.copyOfRange(0, 32) to both.copyOfRange(32, 64)
    }

    /** The nonce of the n-th message: 12 bytes, n big-endian at the end. */
    fun counted(n: Long): ByteArray {
        val nonce = ByteArray(12)
        for (i in 0 until 8) nonce[11 - i] = (n ushr (8 * i)).toByte()
        return nonce
    }
}

/** Seals the messages going one way. */
class Sealer(key: ByteArray) {
    private val key = SecretKeySpec(key, "AES")
    private var count = 0L

    /** One message, in pieces of at most [Seal.CHUNK] bytes: each its own WebSocket message. */
    fun seal(message: ByteArray): List<ByteArray> {
        val frames = ArrayList<ByteArray>()
        var start = 0
        do {
            val end = minOf(message.size, start + Seal.CHUNK)
            val plain = ByteArray(1 + end - start)
            plain[0] = if (end < message.size) 1 else 0
            System.arraycopy(message, start, plain, 1, end - start)
            val cipher = Cipher.getInstance("AES/GCM/NoPadding")
            cipher.init(Cipher.ENCRYPT_MODE, key, GCMParameterSpec(128, Seal.counted(count++)))
            frames.add(cipher.doFinal(plain))
            start = end
        } while (start < message.size)
        return frames
    }
}

/** Opens the messages coming the other way, in the order they were sealed. */
class Opener(key: ByteArray, private val limit: Int = LIMIT) {
    private val key = SecretKeySpec(key, "AES")
    private var count = 0L
    private val parts = ByteArrayOutputStream()

    /**
     * The message this piece ends, or null (more is to come). Throws
     * [GeneralSecurityException] if it wasn't sealed with the key, in this
     * place; [IllegalStateException] if the message would be too long.
     */
    fun open(frame: ByteArray): ByteArray? {
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.DECRYPT_MODE, key, GCMParameterSpec(128, Seal.counted(count++)))
        val plain = cipher.doFinal(frame)
        if (plain.isEmpty() || (plain[0] != 0.toByte() && plain[0] != 1.toByte())) {
            throw GeneralSecurityException("not a piece of a message")
        }
        check(parts.size() + plain.size - 1 <= limit) { "a message over $limit bytes" }
        parts.write(plain, 1, plain.size - 1)
        if (plain[0] == 1.toByte()) return null
        return parts.toByteArray().also { parts.reset() }
    }

    private companion object {
        const val LIMIT = 24 * 1024 * 1024 // as Tomo's own (phone.py's LINE_LIMIT)
    }
}
