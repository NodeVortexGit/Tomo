package dev.tomo.phone

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okio.ByteString
import okio.ByteString.Companion.toByteString
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.security.GeneralSecurityException
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit

/** The app's end of the internet link, against Tomo's end as tomo/remote.py has it (here in Kotlin). */
class InternetConnectionTest {
    private val key = ByteArray(32) { it.toByte() }
    private lateinit var server: MockWebServer

    /** Tomo's side: nonces, then sealed lines; a hello that doesn't open is turned away with 4401. */
    private class FakeTomo(private val key: ByteArray) : WebSocketListener() {
        val heard = LinkedBlockingQueue<String>()
        private var sealer: Sealer? = null
        private var opener: Opener? = null

        @Volatile
        lateinit var socket: WebSocket

        override fun onOpen(webSocket: WebSocket, response: Response) {
            socket = webSocket
        }

        override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
            val opener = this.opener
            if (opener == null) {
                val mine = ByteArray(Seal.NONCE_BYTES) { 7 }
                val (toServer, toClient) = Seal.sessionKeys(key, bytes.toByteArray(), mine)
                this.opener = Opener(toServer)
                sealer = Sealer(toClient)
                webSocket.send(mine.toByteString())
                return
            }
            val message = try {
                opener.open(bytes.toByteArray())
            } catch (e: GeneralSecurityException) {
                webSocket.close(InternetConnection.WRONG_KEY, "the link's key doesn't fit")
                return
            } ?: return
            val line = String(message, Charsets.UTF_8)
            heard.add(line)
            if (JSONObject(line).optString("type") == "hello") {
                send("""{"type":"hello","app":"tomo","version":1,"name":"Tomo","computer":"DESKTOP-7Q2M"}""")
            }
        }

        override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
            webSocket.close(1000, null) // as websockets does on Tomo's side
        }

        fun send(line: String) {
            for (frame in sealer!!.seal(line.toByteArray(Charsets.UTF_8))) socket.send(frame.toByteString())
        }
    }

    @Before
    fun start() {
        server = MockWebServer().apply { start() }
    }

    @After
    fun stop() {
        server.shutdown()
    }

    private fun url() = server.url("/link").toString().replaceFirst("http", "ws")

    @Test(timeout = 60_000)
    fun theAppAndTomoTalkSealedBothWays() = runBlocking {
        val tomo = FakeTomo(key)
        server.enqueue(MockResponse().withWebSocketUpgrade(tomo))
        val c = InternetConnection.open(url(), key)
        val got = Channel<Incoming>(Channel.UNLIMITED)
        val running = launch(Dispatchers.IO) { c.run { got.send(it) } }
        c.send(Protocol.hello("test", Protocol.newDeviceId()))
        val hello = withTimeout(5_000) { got.receive() } as Incoming.Hello
        assertEquals("Tomo" to "DESKTOP-7Q2M", hello.name to hello.computer)
        assertEquals("hello", JSONObject(tomo.heard.poll(5, TimeUnit.SECONDS)!!).getString("type"))

        val long = "word ".repeat(40_000) // a few pieces of Seal.CHUNK, both ways
        tomo.send(JSONObject().put("type", "line").put("role", "assistant").put("text", long).put("at", 1).toString())
        assertEquals(long, (withTimeout(5_000) { got.receive() } as Incoming.NewLine).line.text)
        c.send(Protocol.say(long, emptyList()))
        assertEquals(long, JSONObject(tomo.heard.poll(5, TimeUnit.SECONDS)!!).getString("text"))

        tomo.send("""{"type":"bye","reason":"elsewhere"}""")
        assertEquals(Incoming.Bye(Incoming.Bye.ELSEWHERE), withTimeout(5_000) { got.receive() })
        c.close()
        withTimeout(5_000) { running.join() }
    }

    @Test(timeout = 60_000)
    fun aKeyThatDoesntFitIsAStaleLink() = runBlocking {
        server.enqueue(MockResponse().withWebSocketUpgrade(FakeTomo(ByteArray(32) { 1 })))
        val c = InternetConnection.open(url(), key) // the nonces go either way…
        c.send(Protocol.hello("test", Protocol.newDeviceId())) // …but the hello doesn't open there
        val error = runCatching { withTimeout(5_000) { c.run { } } }.exceptionOrNull()
        assertTrue("$error", error is StaleLink)
    }

    @Test(timeout = 60_000)
    fun anAddressWithoutTomoIsSaidSo() = runBlocking {
        server.enqueue(MockResponse().setResponseCode(530)) // Cloudflare's, for a tunnel that's gone
        val error = runCatching { InternetConnection.open(url(), key) }.exceptionOrNull()
        assertTrue("$error", error is NoTunnel && error.code == 530)
    }
}
