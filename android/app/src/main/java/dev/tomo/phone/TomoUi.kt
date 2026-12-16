package dev.tomo.phone

import android.net.Uri
import androidx.compose.ui.graphics.ImageBitmap

/** What the screen shows and what it can do: [TomoModel], or a sample one to look at the screen with. */
interface TomoUi {
    val status: Status
    val name: String // Tomo's
    val computerName: String
    val lines: List<Line>
    val draft: String
    val thinking: Boolean
    val hidden: Boolean
    val where: Incoming.Where?
    val look: ImageBitmap?
    val pictures: Map<String, Picture>
    val connected: Boolean get() = status == Status.Connected

    /** How it's connected, or being tried now (null: neither). */
    val via: Via?

    /** The ways tried in turn while it isn't connected. */
    val trying: List<Via>

    /** The internet link's address, without https:// (null: the app has none). */
    val linkHost: String?

    /** Why the internet link was let go, to say once (null: nothing to say). */
    val notice: String?

    /** What's in the way of the internet link, while it isn't reached. */
    val problem: String?

    fun refresh()
    fun computers(): List<Computer>
    fun choose(computer: Computer)
    fun chooseAnother()

    /** Tomo's internet link, scanned or pasted: false if the text holds none. */
    fun useLink(text: String): Boolean
    fun forgetLink()

    /** Another device took over: take Tomo back here. */
    fun useHere()

    /** Not let in at the computer (or no one answered there): ask again. */
    fun askAgain()
    fun say(text: String, picked: List<Uri>)
    fun walk(x: Float)
    fun newChat()
    fun hide(on: Boolean)
    fun wantPicture(id: String)
}
