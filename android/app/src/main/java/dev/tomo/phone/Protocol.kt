package dev.tomo.phone

import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject
import java.security.SecureRandom
import java.util.Base64
import java.util.UUID

/**
 * Tomo's protocol, as tomo/phone.py on the computer has it: a line of JSON
 * at a time, both ways — over Bluetooth (RFCOMM, the service with
 * [SERVICE_UUID]), or the internet link ([InternetConnection]).
 */
object Protocol {
    const val VERSION = 1
    val SERVICE_UUID: UUID = UUID.fromString("5d8a2a51-7f0e-4c27-9b1e-2a6f1d7c4e93")
    private val DEVICE_ID = Regex("[A-Za-z0-9_-]{43}")

    /**
     * This phone's own ID for Tomo: 32 random bytes, base64url — made once and
     * kept, so the computer knows the phone again once it has let it in
     * (tomo/devices.py). It's sent sealed, over the internet link.
     */
    fun newDeviceId(random: SecureRandom = SecureRandom()): String =
        Base64.getUrlEncoder().withoutPadding().encodeToString(ByteArray(32).also(random::nextBytes))

    fun isDeviceId(text: String?): Boolean = text != null && DEVICE_ID.matches(text)

    // ---- what the phone sends ----

    /** The first message: the phone's name and its own ID ([newDeviceId]). */
    fun hello(device: String, id: String) = message("hello") {
        put("device", device)
        put("device_id", id)
        put("kind", "app")
        put("version", VERSION)
    }

    /** A message for Tomo, with pictures (JPEG, base64). */
    fun say(text: String, pictures: List<String>) = message("say") {
        put("text", text)
        put("pictures", JSONArray(pictures))
    }

    /** Walk to here: 0 the left of the computer's screen … 1 the right. */
    fun walk(x: Float) = message("walk") { put("x", x.toDouble()) }

    fun newChat() = message("new_chat") {}

    fun hide(on: Boolean) = message("hide") { put("on", on) }

    /** Ask for a picture in the chat. */
    fun picture(id: String) = message("picture") { put("id", id) }

    fun ping() = message("ping") {}

    private inline fun message(type: String, fill: JSONObject.() -> Unit): String =
        JSONObject().apply { put("type", type); fill() }.toString()

    // ---- what the computer sends ----

    /** A line from the computer (null: not one this app knows). */
    fun parse(line: String): Incoming? {
        val o = try {
            JSONObject(line)
        } catch (e: JSONException) {
            return null
        }
        return when (o.optString("type")) {
            "hello" -> Incoming.Hello(o.optString("name").ifBlank { "Tomo" }, o.optString("computer"), o.optInt("version"))
            "transcript" -> Incoming.Transcript(lines(o.optJSONArray("lines")))
            "line" -> Incoming.NewLine(line(o))
            "draft" -> Incoming.Draft(o.optString("text"))
            "thinking" -> Incoming.Thinking(o.optBoolean("on"))
            "hidden" -> Incoming.Hidden(o.optBoolean("on"))
            "where" -> Incoming.Where(
                o.optDouble("x", 0.5).toFloat(), o.optDouble("y", 0.5).toFloat(),
                o.optDouble("size", 0.3).toFloat(), o.optDouble("aspect", 16.0 / 9.0).toFloat(),
            )
            "look" -> bytes(o, "image")?.let { Incoming.Look(it) }
            "picture" -> Incoming.Picture(o.optString("id"), bytes(o, "image"))
            "remote" -> Incoming.Remote(if (o.isNull("link")) null else o.optString("link").ifBlank { null })
            "pong" -> Incoming.Pong
            "waiting" -> Incoming.Waiting
            "bye" -> Incoming.Bye(o.optString("reason").ifBlank { null })
            else -> null
        }
    }

    private fun lines(array: JSONArray?): List<Line> =
        if (array == null) emptyList() else (0 until array.length()).mapNotNull { array.optJSONObject(it)?.let(::line) }

    private fun line(o: JSONObject): Line {
        val role = when (o.optString("role")) {
            "user" -> Role.USER
            "assistant" -> Role.ASSISTANT
            else -> Role.SYSTEM
        }
        val ids = o.optJSONArray("pictures")
        val pictures = if (ids == null) emptyList() else (0 until ids.length()).map { ids.optString(it) }
        return Line(role, o.optString("text"), o.optLong("at"), pictures)
    }

    private fun bytes(o: JSONObject, key: String): ByteArray? {
        if (o.isNull(key)) return null
        return try {
            Base64.getDecoder().decode(o.optString(key))
        } catch (e: IllegalArgumentException) {
            null
        }
    }
}

enum class Role { USER, ASSISTANT, SYSTEM }

/** A line in the chat: who said it, what, when (ms), and its pictures' ids. */
data class Line(val role: Role, val text: String, val at: Long, val pictures: List<String>)

sealed interface Incoming {
    data class Hello(val name: String, val computer: String, val version: Int) : Incoming
    data class Transcript(val lines: List<Line>) : Incoming
    data class NewLine(val line: Line) : Incoming
    data class Draft(val text: String) : Incoming
    data class Thinking(val on: Boolean) : Incoming
    data class Hidden(val on: Boolean) : Incoming

    /**
     * Where she is: her middle, 0–1 across and down the computer's screen;
     * her picture's side, as a share of the screen's height; the screen's
     * width over its height.
     */
    data class Where(val x: Float, val y: Float, val size: Float, val aspect: Float) : Incoming

    /** Her picture as she is now (WebP, see-through around her). */
    class Look(val image: ByteArray) : Incoming

    /** A picture in the chat (JPEG; null: it's gone). */
    class Picture(val id: String, val image: ByteArray?) : Incoming

    /** Tomo's internet link, to reach it away from the computer (null: it's closed) — over Bluetooth only. */
    data class Remote(val link: String?) : Incoming
    data object Pong : Incoming

    /** Over the internet link, before [Hello]: Tomo is asking whoever is at the computer to let this phone in. */
    data object Waiting : Incoming

    /**
     * The link ends. [reason]: [ELSEWHERE], another phone or browser took
     * over; [CLOSED], the internet link was closed or made anew on the
     * computer; [DENIED], the phone wasn't let in; [UNANSWERED], no one
     * answered at the computer in time; null, Tomo is closing.
     */
    data class Bye(val reason: String?) : Incoming {
        companion object {
            const val ELSEWHERE = "elsewhere"
            const val CLOSED = "closed"
            const val DENIED = "denied"
            const val UNANSWERED = "unanswered"
        }
    }
}
