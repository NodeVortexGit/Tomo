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

    fun refresh()
    fun computers(): List<Computer>
    fun choose(computer: Computer)
    fun chooseAnother()
    fun say(text: String, picked: List<Uri>)
    fun walk(x: Float)
    fun newChat()
    fun hide(on: Boolean)
    fun wantPicture(id: String)
}
