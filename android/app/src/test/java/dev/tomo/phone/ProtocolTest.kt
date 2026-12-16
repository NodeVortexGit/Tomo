package dev.tomo.phone

import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Base64

/** The lines tomo/phone.py sends (see tests/test_phone.py there), and the app's own. */
class ProtocolTest {
    @Test
    fun aLineWithAPicture() {
        val message = Protocol.parse(
            """{"type":"line","role":"assistant","text":"On 1 April you had cheese","at":1775001600000,"pictures":["9f2c4e1a0b3d5c7e"]}""",
        )
        assertEquals(
            Incoming.NewLine(Line(Role.ASSISTANT, "On 1 April you had cheese", 1775001600000, listOf("9f2c4e1a0b3d5c7e"))),
            message,
        )
    }

    @Test
    fun theChatAsItIs() {
        val message = Protocol.parse(
            """{"type":"transcript","lines":[{"role":"user","text":"Ћирилица too: сирене","at":1,"pictures":[]},""" +
                """{"role":"system","text":"Tomo looked at your screen","at":2,"pictures":[]}]}""",
        ) as Incoming.Transcript
        assertEquals(listOf(Role.USER, Role.SYSTEM), message.lines.map { it.role })
        assertEquals("Ћирилица too: сирене", message.lines[0].text)
    }

    @Test
    fun hello() {
        assertEquals(
            Incoming.Hello("Tomo", "DESKTOP", 1),
            Protocol.parse("""{"type":"hello","app":"tomo","version":1,"name":"Tomo","computer":"DESKTOP"}"""),
        )
    }

    @Test
    fun whereSheIsAndHowSheLooks() {
        assertEquals(
            Incoming.Where(0.5f, 0.858f, 0.385f, 1.7778f),
            Protocol.parse("""{"type":"where","x":0.5,"y":0.858,"size":0.385,"aspect":1.7778}"""),
        )
        val image = byteArrayOf(82, 73, 70, 70, 0, 1, 2)
        val look = Protocol.parse("""{"type":"look","image":"${Base64.getEncoder().encodeToString(image)}"}""") as Incoming.Look
        assertArrayEquals(image, look.image)
    }

    @Test
    fun aPictureThatsGone() {
        val picture = Protocol.parse("""{"type":"picture","id":"0123456789abcdef","image":null}""") as Incoming.Picture
        assertEquals("0123456789abcdef", picture.id)
        assertNull(picture.image)
    }

    @Test
    fun whatIsntForTheAppIsLeftOut() {
        assertNull(Protocol.parse("not json"))
        assertNull(Protocol.parse("[1, 2]"))
        assertNull(Protocol.parse("""{"type":"something new"}"""))
        assertNull(Protocol.parse("""{"type":"look","image":"not base64!"}"""))
    }

    @Test
    fun theLinkEndsAndWhy() {
        assertEquals(Incoming.Bye(null), Protocol.parse("""{"type":"bye"}"""))
        assertEquals(Incoming.Bye(Incoming.Bye.ELSEWHERE), Protocol.parse("""{"type":"bye","reason":"elsewhere"}"""))
        assertEquals(Incoming.Bye(Incoming.Bye.CLOSED), Protocol.parse("""{"type":"bye","reason":"closed"}"""))
        assertEquals(Incoming.Bye(Incoming.Bye.DENIED), Protocol.parse("""{"type":"bye","reason":"denied"}"""))
        assertEquals(Incoming.Bye(Incoming.Bye.UNANSWERED), Protocol.parse("""{"type":"bye","reason":"unanswered"}"""))
    }

    @Test
    fun aNewPhoneWaitsToBeLetIn() {
        assertEquals(Incoming.Waiting, Protocol.parse("""{"type":"waiting"}"""))
    }

    @Test
    fun thePhonesOwnIdIsRandomAndUrlSafe() {
        val ids = List(50) { Protocol.newDeviceId() }
        assertEquals(50, ids.toSet().size)
        for (id in ids) {
            assertTrue(id, Protocol.isDeviceId(id))
            assertEquals(32, Base64.getUrlDecoder().decode(id).size)
        }
        assertFalse(Protocol.isDeviceId(null))
        assertFalse(Protocol.isDeviceId("too short"))
        assertFalse(Protocol.isDeviceId(ids[0].dropLast(1) + "+"))
    }

    @Test
    fun theInternetLinkComesOverBluetooth() {
        val link = "https://tube-brave-first-mai.trycloudflare.com/#k=AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8"
        assertEquals(Incoming.Remote(link), Protocol.parse("""{"type":"remote","link":"$link"}"""))
        assertEquals(Incoming.Remote(null), Protocol.parse("""{"type":"remote","link":null}"""))
    }

    @Test
    fun whatThePhoneSends() {
        val say = JSONObject(Protocol.say("my fridge", listOf("/9j/AAAA")))
        assertEquals("say", say.getString("type"))
        assertEquals("my fridge", say.getString("text"))
        assertEquals("/9j/AAAA", say.getJSONArray("pictures").getString(0))
        assertEquals(0.25, JSONObject(Protocol.walk(0.25f)).getDouble("x"), 1e-6)
        val id = Protocol.newDeviceId()
        val hello = JSONObject(Protocol.hello("Pixel 8", id))
        assertEquals("Pixel 8", hello.getString("device"))
        assertEquals(id, hello.getString("device_id"))
        assertEquals("app", hello.getString("kind"))
        assertEquals(Protocol.VERSION, hello.getInt("version"))
        assertTrue(JSONObject(Protocol.hide(true)).getBoolean("on"))
        assertEquals("new_chat", JSONObject(Protocol.newChat()).getString("type"))
        assertEquals("abc", JSONObject(Protocol.picture("abc")).getString("id"))
    }
}
