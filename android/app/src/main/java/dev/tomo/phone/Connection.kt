package dev.tomo.phone

import android.bluetooth.BluetoothSocket
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.IOException

/** How the phone reaches Tomo: over Bluetooth, near the computer; or, from anywhere, the internet link. */
enum class Via { BLUETOOTH, INTERNET }

/**
 * One connection to Tomo on the computer: a line of JSON at a time, both
 * ways (see [Protocol]) — over Bluetooth ([BluetoothConnection]) or the
 * internet link ([InternetConnection]), the same messages.
 */
abstract class Connection(val via: Via) {
    protected val outgoing = Channel<String>(Channel.UNLIMITED)

    @Volatile
    protected var heard = System.currentTimeMillis()

    fun send(line: String) {
        outgoing.trySend(line)
    }

    /**
     * Passes on each message from the computer until the link ends (it
     * returns, or throws an IOException). Quiet for too long, it's taken
     * for gone.
     */
    abstract suspend fun run(onMessage: suspend (Incoming) -> Unit)

    abstract fun close()

    /** A ping now and then; nothing heard for SILENT_MS, the link is closed. */
    protected fun CoroutineScope.keepAlive() = launch {
        while (isActive) {
            delay(PING_MS)
            if (System.currentTimeMillis() - heard > SILENT_MS) {
                close()
                break
            }
            send(Protocol.ping())
        }
    }

    protected suspend fun pass(line: String, onMessage: suspend (Incoming) -> Unit) {
        heard = System.currentTimeMillis()
        val message = withContext(Dispatchers.Default) { Protocol.parse(line) } ?: return
        onMessage(message)
    }

    companion object {
        const val PING_MS = 15_000L
        const val SILENT_MS = 40_000L
    }
}

/** Tomo over Bluetooth: RFCOMM, a line of JSON and "\n" at a time. */
class BluetoothConnection(private val socket: BluetoothSocket) : Connection(Via.BLUETOOTH) {
    override suspend fun run(onMessage: suspend (Incoming) -> Unit) = coroutineScope {
        val output = socket.outputStream
        val writer = launch(Dispatchers.IO) {
            try {
                for (line in outgoing) {
                    output.write((line + "\n").toByteArray(Charsets.UTF_8))
                    output.flush()
                }
            } catch (e: IOException) {
                close() // the reading stops too
            }
        }
        val pinging = keepAlive()
        try {
            val reader = socket.inputStream.bufferedReader(Charsets.UTF_8)
            while (isActive) {
                val line = withContext(Dispatchers.IO) { reader.readLine() } ?: break
                pass(line, onMessage)
            }
        } finally {
            writer.cancel()
            pinging.cancel()
            outgoing.close()
            close()
        }
    }

    override fun close() {
        try {
            socket.close()
        } catch (e: IOException) {
            // closed already
        }
    }
}
