package dev.tomo.phone

import java.net.URI
import java.net.URISyntaxException
import java.net.URLDecoder
import java.util.Base64

/**
 * Tomo's internet link, as the computer hands it out (``/link`` in Tomo's
 * chat, tomo/remote.py): ``https://<words>.trycloudflare.com/#k=<key>`` — the
 * address of a Cloudflare quick tunnel to Tomo, and after ``#k=`` the key
 * that everything on it is sealed with ([Seal]). Or the same link inside
 * ``tomo://link?l=…``, as the page in a browser opens the app with it.
 */
class InternetLink private constructor(val address: String, val key: ByteArray) {
    /** Where the phone link is: wss://…/link. */
    val socket: String get() = "wss://" + address.removePrefix("https://") + "/link"

    /** The link again, as handed out. */
    val text: String get() = "$address/#k=" + Base64.getUrlEncoder().withoutPadding().encodeToString(key)

    /** The address without https://, to show. */
    val host: String get() = address.removePrefix("https://")

    override fun equals(other: Any?) = other is InternetLink && other.address == address && other.key.contentEquals(key)

    override fun hashCode() = address.hashCode() * 31 + key.contentHashCode()

    override fun toString() = "InternetLink($address)" // not the key

    companion object {
        private val FOUND = Regex("(?i)(tomo:\\S+|https://\\S+)")

        /**
         * The link in this text — on its own, inside tomo://link?l=…, or in
         * words around it (Tomo's whole line from the chat, pasted) — or null.
         */
        fun parse(text: String?): InternetLink? =
            FOUND.findAll(text.orEmpty()).firstNotNullOfOrNull { one(it.value.trimEnd('.', ',', ';', ':', '!', '?', ')', ']', '>', '"', '\'')) }

        private fun one(given: String): InternetLink? {
            if (given.startsWith("tomo:", ignoreCase = true)) {
                val query = given.substringAfter('?', "").substringBefore('#')
                val inner = query.split('&').firstOrNull { it.startsWith("l=") }?.removePrefix("l=") ?: return null
                return one(
                    try {
                        URLDecoder.decode(inner, "UTF-8")
                    } catch (e: IllegalArgumentException) {
                        return null
                    },
                )
            }
            val uri = try {
                URI(given.substringBefore('#'))
            } catch (e: URISyntaxException) {
                return null
            }
            if (!uri.scheme.equals("https", ignoreCase = true) || uri.host.isNullOrEmpty() || uri.rawUserInfo != null) {
                return null
            }
            val port = if (uri.port == -1 || uri.port == 443) "" else ":${uri.port}"
            val fragment = given.substringAfter('#', "")
            val encoded = fragment.split('&').firstOrNull { it.startsWith("k=") }?.removePrefix("k=") ?: return null
            val key = try {
                Base64.getUrlDecoder().decode(encoded.trimEnd('='))
            } catch (e: IllegalArgumentException) {
                return null
            }
            if (key.size != Seal.KEY_BYTES) return null
            return InternetLink("https://${uri.host.lowercase()}$port", key)
        }
    }
}
