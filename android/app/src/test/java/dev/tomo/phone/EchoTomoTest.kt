package dev.tomo.phone

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test
import java.util.Base64
import kotlin.random.Random

/**
 * The app's end of the internet link against Tomo's own, in Python: a
 * stand-in Tomo (tests/echo_tomo.py) at TOMO_ECHO — ws://127.0.0.1:8765/link —
 * which CI starts for these. Skipped without it. It lets every device in as
 * whoever is at the computer would, but one named "… (turn away)".
 */
class EchoTomoTest {
    private val socket = System.getenv("TOMO_ECHO").orEmpty()
    private val key = ByteArray(32) { it.toByte() } // echo_tomo.py's

    @Before
    fun given() {
        assumeTrue("needs tests/echo_tomo.py, at TOMO_ECHO=ws://127.0.0.1:8765/link", socket.isNotEmpty())
    }

    private class Running(val connection: Connection, val got: Channel<Incoming>)

    private suspend fun CoroutineScope.connect(
        key: ByteArray = this@EchoTomoTest.key,
        name: String = "Kotlin test",
    ): Running {
        val c = InternetConnection.open(socket, key)
        val got = Channel<Incoming>(Channel.UNLIMITED)
        launch(Dispatchers.IO) { runCatching { c.run { got.send(it) } }.onFailure { got.close(it) } }
        c.send(Protocol.hello(name, Protocol.newDeviceId()))
        return Running(c, got)
    }

    /** The next message of this kind (the others before it are passed over). */
    private suspend inline fun <reified T : Incoming> Running.next(): T = withTimeout(10_000) {
        var message = got.receive()
        while (message !is T) message = got.receive()
        message
    }

    @Test(timeout = 60_000)
    fun theAppTalksWithTomoOnTheComputer() = runBlocking {
        val tomo = connect()
        tomo.next<Incoming.Waiting>() // a new phone: asked about first, then let in
        assertEquals("Tomo", tomo.next<Incoming.Hello>().name)
        assertEquals("I have cheese", tomo.next<Incoming.Transcript>().lines.first().text)
        val picture = Random.nextBytes(300_000) // a few of the seal's pieces, once in base64
        tomo.connection.send(Protocol.say("Hello from Kotlin", listOf(Base64.getEncoder().encodeToString(picture))))
        var line: Incoming.NewLine
        do line = tomo.next() while (line.line.role != Role.ASSISTANT)
        assertEquals("You said: Hello from Kotlin (and a picture of 300000 bytes)", line.line.text)
        tomo.connection.close()
    }

    @Test(timeout = 60_000)
    fun aKeyThatDoesntFitIsTurnedAway() = runBlocking {
        val c = InternetConnection.open(socket, ByteArray(32))
        c.send(Protocol.hello("Kotlin test", Protocol.newDeviceId()))
        val error = runCatching { withTimeout(10_000) { c.run { } } }.exceptionOrNull()
        assertTrue("$error", error is StaleLink)
    }

    @Test(timeout = 60_000)
    fun aPhoneTheComputerTurnsAwayIsToldSo() = runBlocking {
        val tomo = connect(name = "Kotlin test (turn away)")
        assertEquals(Incoming.Bye(Incoming.Bye.DENIED), tomo.next<Incoming.Bye>())
        tomo.connection.close()
    }

    @Test(timeout = 60_000)
    fun anotherDeviceTakesOver() = runBlocking {
        val first = connect()
        first.next<Incoming.Hello>()
        val second = connect()
        second.next<Incoming.Hello>()
        assertEquals(Incoming.Bye(Incoming.Bye.ELSEWHERE), first.next<Incoming.Bye>())
        second.connection.close()
    }
}
