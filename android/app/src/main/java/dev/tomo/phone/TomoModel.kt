package dev.tomo.phone

import android.app.Application
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.util.Base64

/** Where the link to Tomo is at. */
sealed interface Status {
    /** The app has no internet link to try yet: it's scanned or pasted ([TomoUi.useLink]). */
    data object NoLink : Status
    data class Connecting(val failures: Int) : Status

    /** Tomo is asking whoever is at the computer to let this phone in. */
    data object Waiting : Status
    data object Connected : Status

    /** Another phone or a browser took over: this one waits to be asked back ("Use here"). */
    data object Elsewhere : Status

    /** Not let in at the computer — or no one answered there in time ([unanswered]): it asks again when told to. */
    data class TurnedAway(val unanswered: Boolean) : Status
}

sealed interface Picture {
    data object Loading : Picture
    data object Gone : Picture
    class Ready(val bitmap: ImageBitmap) : Picture
}

/**
 * The app's state: the link to Tomo on the computer (through Tomo's
 * internet link: it connects while the app is in use, and keeps trying),
 * and what it shows — the chat, Tomo's reply as it's written, and her
 * picture and where she is.
 */
class TomoModel(app: Application) : AndroidViewModel(app), TomoUi {
    private val prefs = app.getSharedPreferences("tomo", Context.MODE_PRIVATE)

    /** This phone's own ID for Tomo, made the first time and kept (see [Protocol.newDeviceId]). */
    private val deviceId: String = prefs.getString(KEY_DEVICE_ID, null)?.takeIf(Protocol::isDeviceId)
        ?: Protocol.newDeviceId().also { prefs.edit().putString(KEY_DEVICE_ID, it).apply() }

    private var link: InternetLink? = InternetLink.parse(prefs.getString(KEY_LINK, null))
    override var status by mutableStateOf<Status>(if (link == null) Status.NoLink else Status.Connecting(0))
        private set
    override var name by mutableStateOf("Tomo")
        private set
    override var computerName by mutableStateOf(prefs.getString(KEY_NAME, null).orEmpty())
        private set
    override var linkHost by mutableStateOf(link?.host)
        private set
    override var notice by mutableStateOf<String?>(null)
        private set
    override var problem by mutableStateOf<String?>(null) // the internet link's, while it isn't reached
        private set
    override val lines = mutableStateListOf<Line>()
    override var draft by mutableStateOf("")
        private set
    override var thinking by mutableStateOf(false)
        private set
    override var hidden by mutableStateOf(false)
        private set
    override var where by mutableStateOf<Incoming.Where?>(null)
        private set
    override var look by mutableStateOf<ImageBitmap?>(null)
        private set
    override val pictures = mutableStateMapOf<String, Picture>()
    private val shownPictures = ArrayDeque<String>() // the ready ones, oldest first

    private var connection: Connection? = null
    private var linking: Job? = null
    private var stopping: Job? = null
    private var wanted = false
    private var ending: Ending? = null // why the connection in use is ending, as Tomo said

    private enum class Ending { LOST, ELSEWHERE, CLOSED, STALE, DENIED, UNANSWERED, TOMO_CLOSING }

    /** Tomo isn't to be tried by itself now: in use elsewhere, or this phone wasn't let in. */
    private val asked get() = status == Status.Elsewhere || status is Status.TurnedAway

    /** The app is in sight: connect (or stay connected). */
    fun start() {
        stopping?.cancel()
        wanted = true
        refresh()
    }

    /** Out of sight: let go of the link a little later (not when a picture is being picked). */
    fun stop() {
        stopping?.cancel()
        stopping = viewModelScope.launch {
            delay(KEEP_MS)
            wanted = false
            disconnect()
        }
    }

    /** Connect, if the app is in sight and has a link (and Tomo wasn't left to another device, or said no). */
    private fun refresh() {
        if (link == null) {
            status = Status.NoLink
            return
        }
        if (status == Status.NoLink) status = Status.Connecting(0)
        if (!wanted || asked || linking?.isActive == true) return
        linking = viewModelScope.launch { keepLinked() }
    }

    /** Tomo's internet link, given (scanned, pasted, or opened in the app): false if it isn't one. */
    override fun useLink(text: String): Boolean {
        val given = InternetLink.parse(text) ?: return false
        notice = null
        if (given == link && connection != null) return true // in use already
        keepLink(given)
        disconnect() // tried at once, rather than after a wait
        if (asked) status = Status.Connecting(0)
        refresh()
        return true
    }

    override fun forgetLink() {
        keepLink(null)
        disconnect()
        refresh()
    }

    /** Another device took over: take Tomo back here. */
    override fun useHere() {
        if (status != Status.Elsewhere) return
        status = Status.Connecting(0)
        refresh()
    }

    /** Not let in (or no answer): ask the computer again. */
    override fun askAgain() {
        if (status !is Status.TurnedAway) return
        status = Status.Connecting(0)
        refresh()
    }

    private fun keepLink(given: InternetLink?) {
        link = given
        linkHost = given?.host
        problem = null
        prefs.edit().apply { if (given == null) remove(KEY_LINK) else putString(KEY_LINK, given.text) }.apply()
    }

    /** Connects, and again whenever the link goes — until Tomo is in use elsewhere, says no, or the link is let go. */
    private suspend fun keepLinked() {
        var failures = 0
        while (wanted) {
            val tried = link ?: break
            status = Status.Connecting(failures)
            val c = try {
                InternetConnection.open(tried.socket, tried.key)
            } catch (e: NoTunnel) {
                problem = "the address answers ${e.code}: Tomo isn't there now"
                null
            } catch (e: IOException) {
                problem = e.message
                null
            }
            if (c == null) {
                failures++
                status = Status.Connecting(failures)
                delay(minOf(MAX_WAIT_MS, 1_000L shl minOf(failures, 5)))
                continue
            }
            failures = 0
            when (val ended = session(c)) {
                Ending.ELSEWHERE -> {
                    status = Status.Elsewhere
                    return
                }
                Ending.DENIED, Ending.UNANSWERED -> {
                    status = Status.TurnedAway(unanswered = ended == Ending.UNANSWERED)
                    return
                }
                Ending.CLOSED -> letGo(
                    "Tomo's internet link was closed or made anew on the computer: scan the new one " +
                        "(/link in Tomo's chat).",
                )
                Ending.STALE -> letGo("That link is an old one: Tomo has a new link. Scan it again (/link in Tomo's chat).")
                Ending.TOMO_CLOSING, Ending.LOST -> delay(1_000)
            }
        }
        if (link == null) status = Status.NoLink
    }

    /** The link doesn't lead to Tomo anymore: it's let go, and why is said once. */
    private fun letGo(why: String) {
        keepLink(null)
        notice = why
    }

    /** One connection, while it lasts: how it ended. */
    private suspend fun session(c: Connection): Ending {
        connection = c
        ending = null
        // Pictures asked for on an earlier link: ask again.
        pictures.filterValues { it == Picture.Loading }.keys.toList().forEach { pictures.remove(it) }
        c.send(Protocol.hello(Build.MODEL ?: "phone", deviceId))
        try {
            c.run { handle(c, it) }
        } catch (e: StaleLink) {
            ending = ending ?: Ending.STALE
        } catch (e: IOException) {
            // the link went
        }
        connection = null
        look = null
        thinking = false
        if (status == Status.Connected || status == Status.Waiting) status = Status.Connecting(0)
        return ending ?: Ending.LOST
    }

    private fun disconnect() {
        linking?.cancel()
        linking = null
        connection?.close()
        connection = null
        look = null
        if (status == Status.Connected || status == Status.Waiting) status = Status.Connecting(0)
    }

    private suspend fun handle(c: Connection, message: Incoming) {
        when (message) {
            is Incoming.Hello -> {
                name = message.name
                if (message.computer.isNotBlank() && message.computer != computerName) {
                    computerName = message.computer
                    prefs.edit().putString(KEY_NAME, message.computer).apply() // to say while connecting next time
                }
                status = Status.Connected
                notice = null
                problem = null
            }
            is Incoming.Transcript -> {
                lines.clear()
                lines.addAll(message.lines.takeLast(MAX_LINES))
                draft = ""
            }
            is Incoming.NewLine -> {
                lines.add(message.line)
                while (lines.size > MAX_LINES) lines.removeAt(0)
                if (message.line.role == Role.ASSISTANT) draft = ""
            }
            is Incoming.Draft -> draft = message.text
            is Incoming.Thinking -> thinking = message.on
            is Incoming.Hidden -> hidden = message.on
            is Incoming.Where -> where = message
            is Incoming.Look -> look = decode(message.image) ?: look
            is Incoming.Picture -> {
                val bitmap = message.image?.let { decode(it) }
                if (bitmap == null) pictures[message.id] = Picture.Gone else ready(message.id, bitmap)
            }
            Incoming.Pong -> Unit
            Incoming.Waiting -> {
                status = Status.Waiting
                notice = null
                problem = null
            }
            is Incoming.Bye -> {
                ending = when (message.reason) {
                    Incoming.Bye.ELSEWHERE -> Ending.ELSEWHERE
                    Incoming.Bye.CLOSED -> Ending.CLOSED
                    Incoming.Bye.DENIED -> Ending.DENIED
                    Incoming.Bye.UNANSWERED -> Ending.UNANSWERED
                    else -> Ending.TOMO_CLOSING // look for it again later
                }
                c.close()
            }
        }
    }

    private suspend fun decode(bytes: ByteArray): ImageBitmap? = withContext(Dispatchers.Default) {
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size)?.asImageBitmap()
    }

    private fun ready(id: String, bitmap: ImageBitmap) {
        pictures[id] = Picture.Ready(bitmap)
        shownPictures.remove(id)
        shownPictures.addLast(id)
        while (shownPictures.size > KEPT_PICTURES) pictures.remove(shownPictures.removeFirst())
    }

    // ---- what the user does ----

    override fun say(text: String, picked: List<Uri>) {
        val c = connection ?: return
        viewModelScope.launch {
            val encoded = withContext(Dispatchers.IO) { picked.mapNotNull { encode(it) } }
            if (text.isNotEmpty() || encoded.isNotEmpty()) c.send(Protocol.say(text, encoded))
        }
    }

    override fun walk(x: Float) {
        connection?.send(Protocol.walk(x.coerceIn(0f, 1f)))
    }

    override fun newChat() {
        connection?.send(Protocol.newChat())
    }

    override fun hide(on: Boolean) {
        connection?.send(Protocol.hide(on))
    }

    /** A picture in the chat is to be shown: ask the computer for it. */
    override fun wantPicture(id: String) {
        val c = connection ?: return
        if (pictures[id] != null) return
        pictures[id] = Picture.Loading
        c.send(Protocol.picture(id))
    }

    /** A picture picked on the phone, for Tomo: a JPEG at most SEND_EDGE px, base64. */
    private fun encode(uri: Uri): String? = try {
        val source = ImageDecoder.createSource(getApplication<Application>().contentResolver, uri)
        val bitmap = ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
            val scale = minOf(1f, SEND_EDGE.toFloat() / maxOf(info.size.width, info.size.height))
            decoder.setTargetSize(
                maxOf(1, (info.size.width * scale).toInt()), maxOf(1, (info.size.height * scale).toInt()),
            )
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
        }
        val flat = if (!bitmap.hasAlpha()) bitmap else {
            // On white, as the computer does with see-through pictures.
            Bitmap.createBitmap(bitmap.width, bitmap.height, Bitmap.Config.ARGB_8888).also {
                Canvas(it).apply {
                    drawColor(android.graphics.Color.WHITE)
                    drawBitmap(bitmap, 0f, 0f, null)
                }
            }
        }
        val out = ByteArrayOutputStream()
        flat.compress(Bitmap.CompressFormat.JPEG, 85, out)
        Base64.getEncoder().encodeToString(out.toByteArray())
    } catch (e: IOException) {
        null
    } catch (e: RuntimeException) {
        null
    }

    override fun onCleared() {
        wanted = false
        disconnect()
    }

    private companion object {
        const val KEY_NAME = "computer_name" // the computer's, as Tomo said it last
        const val KEY_LINK = "internet_link" // the whole link, with its key: this app's own settings only
        const val KEY_DEVICE_ID = "device_id" // this phone's own ID for Tomo
        const val KEEP_MS = 60_000L // out of sight this long, the link is let go
        const val MAX_WAIT_MS = 30_000L // between tries to connect, at most
        const val MAX_LINES = 400
        const val KEPT_PICTURES = 30
        const val SEND_EDGE = 1600
    }
}
