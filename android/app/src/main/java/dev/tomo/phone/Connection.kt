package dev.tomo.phone

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * One connection to Tomo on the computer: a line of JSON at a time, both
 * ways (see [Protocol]) — through its internet link ([InternetConnection]).
 */
abstract class Connection {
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
