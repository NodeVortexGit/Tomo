package dev.tomo.phone

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeout
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import okio.ByteString.Companion.toByteString
import java.io.IOException
import java.security.GeneralSecurityException
import java.security.SecureRandom
import java.util.concurrent.TimeUnit

/** Tomo turned the link's key away: the link is an old one — Tomo has a new one (/link new, or it started again). */
class StaleLink : IOException("the link's key doesn't fit: Tomo has a new link")

/** The address answered, but not as Tomo does (Cloudflare's 404, 502, 530…): nothing leads to Tomo there now. */
class NoTunnel(val code: Int) : IOException("the address answers $code, not Tomo")

/**
 * Tomo over the internet link (tomo/remote.py): a WebSocket to wss://…/link,
 * through Cloudflare's tunnel. After a nonce each way, every message is
 * sealed with keys made from the link's ([Seal]): Cloudflare carries them,
 * but can't read them.
 */
class InternetConnection private constructor(
    private val socket: WebSocket,
    private val events: Channel<Event>,
    private val sealer: Sealer,
    private val opener: Opener,
) : Connection(Via.INTERNET) {

    private sealed interface Event {
        data object Opened : Event
        class Frame(val bytes: ByteArray) : Event
        class Closed(val code: Int) : Event
        class Failed(val error: Throwable, val code: Int?) : Event
    }

    override suspend fun run(onMessage: suspend (Incoming) -> Unit) = coroutineScope {
        val writer = launch(Dispatchers.Default) {
            for (line in outgoing) {
                for (frame in sealer.seal(line.toByteArray(Charsets.UTF_8))) {
                    if (!socket.send(frame.toByteString())) { // closed, or too much waiting to go
                        close()
                        return@launch
                    }
                }
            }
        }
        val pinging = keepAlive()
        try {
            for (event in events) {
                when (event) {
                    is Event.Frame -> {
                        val message = try {
                            opener.open(event.bytes)
                        } catch (e: GeneralSecurityException) {
                            throw IOException("a message that doesn't open", e)
                        } catch (e: IllegalStateException) {
                            throw IOException(e.message, e)
                        }
                        heard = System.currentTimeMillis()
                        if (message != null) pass(String(message, Charsets.UTF_8), onMessage)
                    }
                    is Event.Closed -> if (event.code == WRONG_KEY) throw StaleLink() else break
                    is Event.Failed -> throw failure(event)
                    Event.Opened -> Unit
                }
            }
        } finally {
            writer.cancel()
            pinging.cancel()
            outgoing.close()
            close()
        }
    }

    override fun close() {
        socket.close(1000, null)
        events.close() // what's still on its way is no longer listened for
    }

    companion object {
        const val WRONG_KEY = 4401 // tomo/remote.py's close code for a key that doesn't fit
        private const val OPEN_MS = 20_000L
        private val random = SecureRandom()

        val client: OkHttpClient by lazy {
            OkHttpClient.Builder()
                .connectTimeout(15, TimeUnit.SECONDS)
                .pingInterval(20, TimeUnit.SECONDS) // keeps a quiet link open through the networks between
                .build()
        }

        /**
         * Connects to [url] (wss://…/link) and swaps nonces with Tomo: the
         * connection, ready for the phone's [hello][Protocol.hello] — which
         * must be its first message. Throws an IOException if it can't.
         */
        suspend fun open(url: String, key: ByteArray, client: OkHttpClient = InternetConnection.client): InternetConnection {
            val events = Channel<Event>(Channel.UNLIMITED)
            val socket = client.newWebSocket(
                Request.Builder().url(url).build(),
                object : WebSocketListener() {
                    override fun onOpen(webSocket: WebSocket, response: Response) {
                        events.trySend(Event.Opened)
                    }

                    override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
                        events.trySend(Event.Frame(bytes.toByteArray()))
                    }

                    override fun onMessage(webSocket: WebSocket, text: String) {
                        events.trySend(Event.Failed(IOException("a text message, which Tomo doesn't send"), null))
                    }

                    override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                        webSocket.close(1000, null)
                        events.trySend(Event.Closed(code))
                    }

                    override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                        events.trySend(Event.Closed(code))
                    }

                    override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                        events.trySend(Event.Failed(t, response?.code))
                    }
                },
            )
            try {
                return withTimeout(OPEN_MS) {
                    expect(events.receive()) { it is Event.Opened }
                    val mine = ByteArray(Seal.NONCE_BYTES).also(random::nextBytes)
                    socket.send(mine.toByteString())
                    val theirs = (expect(events.receive()) { it is Event.Frame } as Event.Frame).bytes
                    if (theirs.size != Seal.NONCE_BYTES) throw IOException("Tomo's nonce isn't one")
                    val (toServer, toClient) = Seal.sessionKeys(key, mine, theirs)
                    InternetConnection(socket, events, Sealer(toServer), Opener(toClient))
                }
            } catch (e: TimeoutCancellationException) {
                socket.cancel()
                throw IOException("Tomo didn't answer in time", e)
            } catch (e: Throwable) {
                socket.cancel()
                throw e
            }
        }

        private fun expect(event: Event, wanted: (Event) -> Boolean): Event = when {
            wanted(event) -> event
            event is Event.Failed -> throw failure(event)
            event is Event.Closed -> throw if (event.code == WRONG_KEY) StaleLink() else IOException("closed (${event.code})")
            else -> throw IOException("not what Tomo sends now")
        }

        private fun failure(event: Event.Failed): IOException = when (val code = event.code) {
            null -> event.error as? IOException ?: IOException(event.error)
            else -> NoTunnel(code)
        }
    }
}
