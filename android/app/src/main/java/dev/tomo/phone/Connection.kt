package dev.tomo.phone

import android.bluetooth.BluetoothSocket
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.IOException

/** One connection to Tomo on the computer: a line of JSON at a time, both ways (see [Protocol]). */
class Connection(private val socket: BluetoothSocket) {
    private val outgoing = Channel<String>(Channel.UNLIMITED)

    @Volatile
    private var heard = System.currentTimeMillis()

    fun send(line: String) {
        outgoing.trySend(line)
    }

    /**
     * Passes on each message from the computer until the link ends (it
     * returns, or throws an IOException). Quiet for too long, it's taken
     * for gone.
     */
    suspend fun run(onMessage: suspend (Incoming) -> Unit) = coroutineScope {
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
        val watchdog = launch {
            while (isActive) {
                delay(PING_MS)
                if (System.currentTimeMillis() - heard > SILENT_MS) {
                    close()
                    break
                }
                send(Protocol.ping())
            }
        }
        try {
            val reader = socket.inputStream.bufferedReader(Charsets.UTF_8)
            while (isActive) {
                val line = withContext(Dispatchers.IO) { reader.readLine() } ?: break
                heard = System.currentTimeMillis()
                val message = withContext(Dispatchers.Default) { Protocol.parse(line) } ?: continue
                onMessage(message)
            }
        } finally {
            writer.cancel()
            watchdog.cancel()
            outgoing.close()
            close()
        }
    }

    fun close() {
        try {
            socket.close()
        } catch (e: IOException) {
            // closed already
        }
    }

    private companion object {
        const val PING_MS = 15_000L
        const val SILENT_MS = 40_000L
    }
}
