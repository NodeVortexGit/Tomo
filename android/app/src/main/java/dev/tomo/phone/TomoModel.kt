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

/** Where the link to the computer is at. */
sealed interface Status {
    data object NeedsPermission : Status
    data object NoBluetooth : Status
    data object BluetoothOff : Status
    data object ChooseComputer : Status
    data class Connecting(val failures: Int) : Status
    data object Connected : Status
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
 * app is in use, and keeps trying), and what it shows — the chat, Tomo's
 * reply as it's written, and her picture and where she is.
 */
class TomoModel(app: Application) : AndroidViewModel(app), TomoUi {
    private val prefs = app.getSharedPreferences("tomo", Context.MODE_PRIVATE)

    override var status by mutableStateOf<Status>(Status.Connecting(0))
        private set
    override var name by mutableStateOf("Tomo")
        private set
    override var computerName by mutableStateOf(prefs.getString(KEY_NAME, null).orEmpty())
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

    /** Check what's needed, and connect to the computer chosen. */
    override fun refresh() {
        if (!wanted) return
        if (!allowed()) {
            status = Status.NeedsPermission
            return
        }
        val adapter = adapter()
        if (adapter == null) {
            status = Status.NoBluetooth
            return
        }
        if (!adapter.isEnabled) {
            status = Status.BluetoothOff
            return
        }
        val address = prefs.getString(KEY_COMPUTER, null)
        if (address == null || !BluetoothAdapter.checkBluetoothAddress(address)) {
            status = Status.ChooseComputer
            return
        }
        link(adapter, adapter.getRemoteDevice(address))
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
        prefs.edit().putString(KEY_COMPUTER, computer.address).putString(KEY_NAME, computer.name).apply()
        computerName = computer.name
        disconnect()
        lines.clear()
        pictures.clear()
        shownPictures.clear()
        draft = ""
        where = null
        refresh()
    }

    override fun chooseAnother() {
        prefs.edit().remove(KEY_COMPUTER).apply()
        disconnect()
        status = Status.ChooseComputer
    }

    @SuppressLint("MissingPermission")
    private fun link(adapter: BluetoothAdapter, device: BluetoothDevice) {
        if (linking?.isActive == true) return
        linking = viewModelScope.launch {
            var failures = 0
            while (isActive && wanted) {
                status = Status.Connecting(failures)
                val socket = try {
                    withContext(Dispatchers.IO) { open(adapter, device) }
                } catch (e: IOException) {
                    null
                } catch (e: SecurityException) {
                    status = Status.NeedsPermission
                    return@launch
                }
                if (socket == null) {
                    failures++
                    delay(minOf(MAX_WAIT_MS, 1_000L shl minOf(failures, 5)))
                    continue
                }
                failures = 0
                val c = Connection(socket)
                connection = c
                // Pictures asked for on an earlier link: ask again.
                pictures.filterValues { it == Picture.Loading }.keys.toList().forEach { pictures.remove(it) }
                c.send(Protocol.hello(Build.MODEL ?: "phone"))
                status = Status.Connected
                try {
                    c.run { handle(it) }
                } catch (e: IOException) {
                    // the link went
                }
                connection = null
                look = null
                thinking = false
                delay(1_000)
            }
        }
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
        if (status == Status.Connected) status = Status.Connecting(0)
    }

    private suspend fun handle(message: Incoming) {
        when (message) {
            is Incoming.Hello -> name = message.name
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
            Incoming.Bye -> connection?.close() // Tomo closed on the computer: look for it again later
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
        const val KEEP_MS = 60_000L // out of sight this long, the link is let go
        const val MAX_WAIT_MS = 30_000L // between tries to connect, at most
        const val MAX_LINES = 400
        const val KEPT_PICTURES = 30
        const val SEND_EDGE = 1600
    }
}
