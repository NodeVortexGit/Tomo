package dev.tomo.phone

import android.Manifest
import android.annotation.SuppressLint
import android.app.Application
import android.bluetooth.BluetoothAdapter
import android.bluetooth.BluetoothClass
import android.bluetooth.BluetoothDevice
import android.bluetooth.BluetoothManager
import android.bluetooth.BluetoothSocket
import android.content.Context
import android.content.pm.PackageManager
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
import androidx.core.content.ContextCompat
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.util.Base64

/**
 * Where the link to Tomo is at. The first four: there's no way to try yet —
 * what's in the way over Bluetooth (the internet link would do instead).
 */
sealed interface Status {
    data object NeedsPermission : Status
    data object NoBluetooth : Status
    data object BluetoothOff : Status
    data object ChooseComputer : Status
    data class Connecting(val failures: Int) : Status

    /** Reached over the internet link: Tomo is asking whoever is at the computer to let this phone in. */
    data object Waiting : Status
    data object Connected : Status

    /** Another phone or a browser took over: this one waits to be asked back ("Use here"). */
    data object Elsewhere : Status

    /** Not let in at the computer — or no one answered there in time ([unanswered]): it asks again when told to. */
    data class TurnedAway(val unanswered: Boolean) : Status
}

/** A device this phone is paired with, which Tomo may be on. */
data class Computer(val name: String, val address: String, val isComputer: Boolean)

sealed interface Picture {
    data object Loading : Picture
    data object Gone : Picture
    class Ready(val bitmap: ImageBitmap) : Picture
}

/**
 * The app's state: the link to Tomo on the computer (it connects while the
 * app is in use, and keeps trying — over Bluetooth, or the internet link,
 * the way that worked last first), and what it shows — the chat, Tomo's
 * reply as it's written, and her picture and where she is.
 */
class TomoModel(app: Application) : AndroidViewModel(app), TomoUi {
    private val prefs = app.getSharedPreferences("tomo", Context.MODE_PRIVATE)

    /** This phone's own ID for Tomo, made the first time and kept (see [Protocol.newDeviceId]). */
    private val deviceId: String = prefs.getString(KEY_DEVICE_ID, null)?.takeIf(Protocol::isDeviceId)
        ?: Protocol.newDeviceId().also { prefs.edit().putString(KEY_DEVICE_ID, it).apply() }

    override var status by mutableStateOf<Status>(Status.Connecting(0))
        private set
    override var name by mutableStateOf("Tomo")
        private set
    override var computerName by mutableStateOf(prefs.getString(KEY_NAME, null).orEmpty())
        private set
    override var via by mutableStateOf<Via?>(null)
        private set
    override var trying by mutableStateOf<List<Via>>(emptyList())
        private set
    private var link: InternetLink? = InternetLink.parse(prefs.getString(KEY_LINK, null))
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

    @Volatile
    private var connecting: BluetoothSocket? = null
    private var linking: Job? = null
    private var stopping: Job? = null
    private var wanted = false
    private var choosing = false // a computer to choose, asked for: nothing is tried meanwhile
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

    /** Check what's needed, and connect — over Bluetooth to the computer chosen, or the internet link. */
    override fun refresh() {
        if (!wanted || asked || linking?.isActive == true) return
        if (ways().isEmpty()) {
            status = bluetoothProblem() ?: Status.ChooseComputer
            return
        }
        linking = viewModelScope.launch { keepLinked() }
    }

    /** What's in the way of Bluetooth (null: nothing — the computer chosen is there to try). */
    private fun bluetoothProblem(): Status? {
        val adapter = adapter() ?: return Status.NoBluetooth
        if (!allowed()) return Status.NeedsPermission
        if (!adapter.isEnabled) return Status.BluetoothOff
        val address = prefs.getString(KEY_COMPUTER, null)
        if (address == null || !BluetoothAdapter.checkBluetoothAddress(address)) return Status.ChooseComputer
        return null
    }

    /** The ways to try now, the one that worked last first. */
    private fun ways(): List<Via> {
        if (choosing) return emptyList()
        val ways = listOfNotNull(
            Via.BLUETOOTH.takeIf { bluetoothProblem() == null },
            Via.INTERNET.takeIf { link != null },
        )
        return if (prefs.getString(KEY_VIA, null) == Via.INTERNET.name) ways.sortedByDescending { it == Via.INTERNET } else ways
    }

    private fun allowed() = Build.VERSION.SDK_INT < Build.VERSION_CODES.S ||
        ContextCompat.checkSelfPermission(getApplication(), Manifest.permission.BLUETOOTH_CONNECT) ==
        PackageManager.PERMISSION_GRANTED

    private fun adapter(): BluetoothAdapter? =
        getApplication<Application>().getSystemService(BluetoothManager::class.java)?.adapter

    /** The devices this phone is paired with, computers first. */
    @SuppressLint("MissingPermission")
    override fun computers(): List<Computer> = try {
        adapter()?.bondedDevices.orEmpty()
            .map {
                Computer(
                    it.name ?: it.address, it.address,
                    it.bluetoothClass?.majorDeviceClass == BluetoothClass.Device.Major.COMPUTER,
                )
            }
            .sortedWith(compareBy({ !it.isComputer }, { it.name.lowercase() }))
    } catch (e: SecurityException) {
        emptyList()
    }

    override fun choose(computer: Computer) {
        prefs.edit().putString(KEY_COMPUTER, computer.address).putString(KEY_NAME, computer.name)
            .putString(KEY_VIA, Via.BLUETOOTH.name).apply()
        computerName = computer.name
        choosing = false
        disconnect()
        if (asked) status = Status.Connecting(0)
        lines.clear()
        pictures.clear()
        shownPictures.clear()
        draft = ""
        where = null
        refresh()
    }

    override fun chooseAnother() {
        prefs.edit().remove(KEY_COMPUTER).apply()
        choosing = true
        disconnect()
        status = bluetoothProblem() ?: Status.ChooseComputer
    }

    /** Tomo's internet link, given (scanned, pasted, or opened in the app): false if it isn't one. */
    override fun useLink(text: String): Boolean {
        val given = InternetLink.parse(text) ?: return false
        keepLink(given)
        prefs.edit().putString(KEY_VIA, Via.INTERNET.name).apply() // tried first from now on
        notice = null
        choosing = false
        if (connection == null) { // not in use yet: at once, rather than after a wait
            disconnect()
            if (asked) status = Status.Connecting(0)
            refresh()
        }
        return true
    }

    override fun forgetLink() {
        keepLink(null)
        if (connection?.via == Via.INTERNET) disconnect()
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

    /** Connects, and again whenever the link goes — until Tomo is in use elsewhere, or there's no way to try. */
    private suspend fun keepLinked() {
        var failures = 0
        while (wanted) {
            val ways = ways()
            trying = ways
            if (ways.isEmpty()) {
                via = null
                status = bluetoothProblem() ?: Status.ChooseComputer
                return
            }
            status = Status.Connecting(failures)
            var reached = false
            for (way in ways) {
                if (!wanted) return
                via = way
                val c = try {
                    connect(way)
                } catch (e: NoTunnel) {
                    problem = "the address answers ${e.code}: Tomo isn't there now"
                    null
                } catch (e: IOException) {
                    if (way == Via.INTERNET) problem = e.message
                    null
                } catch (e: SecurityException) {
                    null // Bluetooth's permission, taken back: the next round sees it
                } ?: continue
                reached = true
                when (val ended = session(c)) {
                    Ending.ELSEWHERE -> {
                        status = Status.Elsewhere
                        via = null
                        return
                    }
                    Ending.DENIED, Ending.UNANSWERED -> {
                        status = Status.TurnedAway(unanswered = ended == Ending.UNANSWERED)
                        via = null
                        return
                    }
                    Ending.CLOSED -> if (c.via == Via.INTERNET) {
                        keepLink(null)
                        notice = "Tomo's internet link was closed or made anew on the computer. Connect over " +
                            "Bluetooth once to get the new one, or scan it again (/link in Tomo's chat)."
                    }
                    Ending.STALE -> {
                        keepLink(null)
                        notice = "That link is an old one: Tomo has a new link. Connect over Bluetooth once to " +
                            "get it, or scan it again (/link in Tomo's chat)."
                    }
                    Ending.TOMO_CLOSING, Ending.LOST -> Unit
                }
                break
            }
            if (reached) {
                failures = 0
                delay(1_000)
            } else {
                failures++
                status = Status.Connecting(failures)
                delay(minOf(MAX_WAIT_MS, 1_000L shl minOf(failures, 5)))
            }
        }
    }

    /** A connection the way asked for (null: not there to try now). */
    @SuppressLint("MissingPermission")
    private suspend fun connect(way: Via): Connection? = when (way) {
        Via.BLUETOOTH -> {
            val adapter = adapter()
            val address = prefs.getString(KEY_COMPUTER, null)
            if (adapter == null || address == null || bluetoothProblem() != null) {
                null
            } else {
                BluetoothConnection(withContext(Dispatchers.IO) { open(adapter, adapter.getRemoteDevice(address)) })
            }
        }
        Via.INTERNET -> link?.let { InternetConnection.open(it.socket, it.key) }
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

    @SuppressLint("MissingPermission")
    private fun open(adapter: BluetoothAdapter, device: BluetoothDevice): BluetoothSocket {
        adapter.cancelDiscovery()
        val socket = device.createRfcommSocketToServiceRecord(Protocol.SERVICE_UUID)
        connecting = socket
        try {
            socket.connect()
        } catch (e: IOException) {
            socket.close()
            throw e
        } finally {
            connecting = null
        }
        return socket
    }

    private fun disconnect() {
        linking?.cancel()
        linking = null
        connecting?.let { runCatching { it.close() } }
        connection?.close()
        connection = null
        look = null
        if (status == Status.Connected || status == Status.Waiting) status = Status.Connecting(0)
    }

    private suspend fun handle(c: Connection, message: Incoming) {
        when (message) {
            is Incoming.Hello -> {
                name = message.name
                if (message.computer.isNotBlank()) computerName = message.computer
                status = Status.Connected
                via = c.via
                notice = null
                if (c.via == Via.INTERNET) problem = null
                prefs.edit().putString(KEY_VIA, c.via.name).apply()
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
            is Incoming.Remote -> {
                val given = InternetLink.parse(message.link)
                if (given != link) keepLink(given) // the internet link as it is now (or closed)
            }
            Incoming.Pong -> Unit
            Incoming.Waiting -> {
                status = Status.Waiting
                via = c.via
                notice = null
                if (c.via == Via.INTERNET) problem = null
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
        const val KEY_COMPUTER = "computer"
        const val KEY_NAME = "computer_name"
        const val KEY_LINK = "internet_link" // the whole link, with its key: this app's own settings only
        const val KEY_VIA = "via" // the way that worked last
        const val KEY_DEVICE_ID = "device_id" // this phone's own ID for Tomo
        const val KEEP_MS = 60_000L // out of sight this long, the link is let go
        const val MAX_WAIT_MS = 30_000L // between tries to connect, at most
        const val MAX_LINES = 400
        const val KEPT_PICTURES = 30
        const val SEND_EDGE = 1600
    }
}
