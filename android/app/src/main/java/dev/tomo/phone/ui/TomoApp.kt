package dev.tomo.phone.ui

import android.Manifest
import android.bluetooth.BluetoothAdapter
import android.content.Context
import android.content.Intent
import android.graphics.ImageDecoder
import android.net.Uri
import android.provider.Settings
import android.text.format.DateUtils
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListScope
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.MoreVert
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TextField
import androidx.compose.material3.TextFieldDefaults
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.CompositingStrategy
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import dev.tomo.phone.Computer
import dev.tomo.phone.Picture
import dev.tomo.phone.Role
import dev.tomo.phone.Status
import dev.tomo.phone.TomoUi
import dev.tomo.phone.Via
import com.google.mlkit.vision.barcode.common.Barcode
import com.google.mlkit.vision.codescanner.GmsBarcodeScannerOptions
import com.google.mlkit.vision.codescanner.GmsBarcodeScanning
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.text.DateFormat
import java.util.Date
import kotlin.math.roundToInt

private const val MAX_PICTURES = 4 // with a message, as on the computer

/**
 * The app: at the top Tomo's stage — the computer's screen, small, with
 * her walking about it as she does there (a tap sends her walking) — and
 * below it the chat, as on the computer.
 */
@Composable
fun TomoApp(model: TomoUi) {
    val colours = darkColorScheme(
        primary = Accent, onPrimary = Background, background = Background, onBackground = Color.White,
        surface = Panel, onSurface = Color.White, surfaceContainer = Panel,
    )
    MaterialTheme(colorScheme = colours) {
        Surface(color = Background, modifier = Modifier.fillMaxSize()) {
            var opened by remember { mutableStateOf<String?>(null) }
            Column(Modifier.fillMaxSize().systemBarsPadding().imePadding()) {
                TopBar(model)
                Stage(model, Modifier.padding(horizontal = 12.dp).fillMaxWidth())
                when (model.status) {
                    Status.Connected, is Status.Connecting, Status.Waiting -> {
                        Chat(model, Modifier.weight(1f).fillMaxWidth()) { opened = it }
                        Input(model)
                    }
                    Status.Elsewhere -> {
                        Chat(model, Modifier.weight(1f).fillMaxWidth()) { opened = it }
                        Elsewhere(model)
                    }
                    is Status.TurnedAway -> {
                        Chat(model, Modifier.weight(1f).fillMaxWidth()) { opened = it }
                        TurnedAway(model)
                    }
                    else -> Setup(model, Modifier.weight(1f).fillMaxWidth())
                }
            }
            opened?.let { id -> PictureView(model, id) { opened = null } }
        }
    }
}

@Composable
private fun TopBar(model: TomoUi) {
    var menu by remember { mutableStateOf(false) }
    var linkCard by remember { mutableStateOf(false) }
    val computer = model.computerName.ifBlank { "the computer" }
    val way = if (model.via == Via.INTERNET) "over the internet" else "over Bluetooth"
    val (dot, words) = when (val status = model.status) {
        Status.Connected -> Accent to "On $computer, $way"
        is Status.Connecting ->
            Amber to if (status.failures == 0) "Connecting to $computer $way…" else "Can't reach $computer — trying again"
        Status.Waiting -> Amber to "Waiting for $computer to let this phone in"
        Status.Elsewhere -> NameGrey to "In use on another device"
        is Status.TurnedAway -> Danger to if (status.unanswered) "No answer on $computer" else "Not let in on $computer"
        Status.ChooseComputer -> NameGrey to "Not connected"
        Status.NeedsPermission -> Danger to "Needs Bluetooth permission"
        Status.BluetoothOff -> Danger to "Bluetooth is off"
        Status.NoBluetooth -> NameGrey to "Not connected"
    }
    Row(
        Modifier.fillMaxWidth().padding(start = 16.dp, end = 4.dp, top = 6.dp, bottom = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(Modifier.weight(1f)) {
            Text(model.name, color = Color.White, fontSize = 20.sp, fontWeight = FontWeight.SemiBold)
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.size(8.dp).clip(CircleShape).background(dot))
                Spacer(Modifier.width(6.dp))
                Text(words, color = NoteGrey, fontSize = 12.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
            }
        }
        Box {
            IconButton(onClick = { menu = true }) {
                Icon(Icons.Filled.MoreVert, contentDescription = "More", tint = Color.White)
            }
            DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                DropdownMenuItem(
                    text = { Text("New chat") }, enabled = model.connected,
                    onClick = { menu = false; model.newChat() },
                )
                DropdownMenuItem(
                    text = { Text(if (model.hidden) "Come out" else "Hide at the side") }, enabled = model.connected,
                    onClick = { menu = false; model.hide(!model.hidden) },
                )
                DropdownMenuItem(text = { Text("Internet link…") }, onClick = { menu = false; linkCard = true })
                DropdownMenuItem(
                    text = { Text("Choose the computer (Bluetooth)") }, onClick = { menu = false; model.chooseAnother() },
                )
            }
        }
    }
    if (linkCard) {
        Dialog(onDismissRequest = { linkCard = false }) { LinkCard(model) { linkCard = false } }
    }
}

/** The computer's screen, small: Tomo where she is on it, as she is now. A tap sends her walking there. */
@Composable
private fun Stage(model: TomoUi, modifier: Modifier) {
    val where = model.where
    val aspect = (where?.aspect ?: (16f / 9f)).coerceIn(0.75f, 3.5f)
    var tapped by remember { mutableStateOf<Offset?>(null) }
    val ring = remember { Animatable(1f) }
    LaunchedEffect(tapped) {
        if (tapped != null) {
            ring.snapTo(0f)
            ring.animateTo(1f, tween(600))
        }
    }
    BoxWithConstraints(
        modifier
            .aspectRatio(aspect)
            .clip(RoundedCornerShape(16.dp))
            .background(StageBrush)
            .pointerInput(model.connected) {
                if (model.connected) {
                    detectTapGestures { p ->
                        tapped = p
                        model.walk(p.x / size.width)
                    }
                }
            },
    ) {
        val width = constraints.maxWidth.toFloat()
        val height = constraints.maxHeight.toFloat()
        Box(Modifier.align(Alignment.BottomCenter).fillMaxWidth().height(2.dp).background(Floor))
        val at = tapped
        if (at != null && ring.value < 1f) {
            Canvas(Modifier.fillMaxSize()) {
                drawCircle(
                    Accent.copy(alpha = 0.7f * (1f - ring.value)), radius = 6.dp.toPx() + 18.dp.toPx() * ring.value,
                    center = at, style = Stroke(2.dp.toPx()),
                )
            }
        }
        val look = model.look
        if (where != null && look != null && model.connected) {
            val side = where.size * height
            // Between her updates (ten a second), she glides.
            val x by animateFloatAsState(where.x * width - side / 2, tween(120, easing = LinearEasing), label = "x")
            val y by animateFloatAsState(where.y * height - side / 2, tween(120, easing = LinearEasing), label = "y")
            Image(
                look, contentDescription = model.name, filterQuality = FilterQuality.Medium,
                modifier = Modifier
                    .offset { IntOffset(x.roundToInt(), y.roundToInt()) }
                    .size(with(LocalDensity.current) { side.toDp() }),
            )
        }
        if (!model.connected) {
            Text(
                stageNote(model), color = NoteGrey, fontSize = 14.sp, textAlign = TextAlign.Center,
                modifier = Modifier.align(Alignment.Center).padding(16.dp),
            )
        }
    }
}

private fun stageNote(model: TomoUi): String {
    val computer = model.computerName.ifBlank { "the computer" }
    return when (val status = model.status) {
        is Status.Connecting -> when {
            status.failures == 0 -> "Connecting to ${model.name} on $computer…"
            model.trying == listOf(Via.BLUETOOTH) ->
                "$computer isn't answering. Is ${model.name} running there, with Bluetooth on? Trying again…"
            Via.BLUETOOTH !in model.trying ->
                "${model.name} isn't answering at its internet link" + (model.problem?.let { " ($it)" } ?: "") +
                    ". Is it running, with the link open? When ${model.name} starts again, its link is new: " +
                    "scan it again (⋮ › Internet link). Trying again…"
            else -> "${model.name} isn't answering, over Bluetooth or the internet. Trying again…"
        }
        Status.Waiting -> "${model.name} is asking on $computer whether to let this phone in: choose Allow there."
        Status.Elsewhere -> "${model.name} is open on another device now."
        is Status.TurnedAway -> turnedAway(model, status)
        // What to do is asked below; up here, what this is for.
        Status.ChooseComputer, Status.NeedsPermission, Status.BluetoothOff, Status.NoBluetooth ->
            "Once connected, ${model.name} walks about here as on your computer's screen. Tap to send her walking."
        Status.Connected -> ""
    }
}

@Composable
private fun Chat(model: TomoUi, modifier: Modifier, open: (String) -> Unit) {
    val lines = model.lines
    val writing = model.draft.isNotEmpty() || model.thinking
    if (lines.isEmpty() && !writing) {
        // Before the first link the chat isn't known yet: nothing to say about it.
        Column(modifier, verticalArrangement = Arrangement.Center, horizontalAlignment = Alignment.CenterHorizontally) {
            if (model.connected) {
                Text("A new chat.", color = NoteGrey, fontSize = 15.sp)
                Text("What ${model.name} knows about you carries over.", color = NoteGrey, fontSize = 13.sp)
            }
        }
    } else {
        // Upside down, so the newest stays in sight at the bottom as the chat grows.
        LazyColumn(
            modifier.fadingTop(20.dp), reverseLayout = true, contentPadding = PaddingValues(12.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp, Alignment.Bottom),
        ) {
            if (writing) {
                item { Bubble(model, Role.ASSISTANT, model.draft, emptyList(), null, open, typing = true) }
            }
            items(lines.size) { i ->
                val line = lines[lines.size - 1 - i]
                Bubble(model, line.role, line.text, line.pictures, line.at, open)
            }
        }
    }
}

/** Lines going up under the stage fade out there, rather than being cut off. */
private fun Modifier.fadingTop(edge: Dp): Modifier =
    graphicsLayer { compositingStrategy = CompositingStrategy.Offscreen }
        .drawWithContent {
            drawContent()
            val fade = (edge.toPx() / size.height).coerceIn(0f, 1f)
            drawRect(Brush.verticalGradient(0f to Color.Transparent, fade to Color.Black), blendMode = BlendMode.DstIn)
        }

@Composable
private fun Bubble(
    model: TomoUi, role: Role, text: String, pictures: List<String>, at: Long?, open: (String) -> Unit,
    typing: Boolean = false,
) {
    val widest = (LocalConfiguration.current.screenWidthDp * 0.82f).dp
    val (side, colour, who) = when (role) {
        Role.USER -> Triple(Alignment.End, UserBubble, "You")
        Role.ASSISTANT -> Triple(Alignment.Start, TomoBubble, model.name)
        Role.SYSTEM -> Triple(Alignment.CenterHorizontally, SystemBubble, "")
    }
    Column(Modifier.fillMaxWidth(), horizontalAlignment = side) {
        Column(
            Modifier.widthIn(max = widest).clip(RoundedCornerShape(12.dp)).background(colour)
                .padding(horizontal = 10.dp, vertical = 6.dp),
        ) {
            pictures.forEach { id ->
                ChatPicture(model, id, open)
                Spacer(Modifier.height(4.dp))
            }
            when {
                text.isNotEmpty() -> SelectionContainer {
                    Text(
                        text, color = if (role == Role.SYSTEM) SystemText else Color.White,
                        fontSize = if (role == Role.SYSTEM) 13.sp else 16.sp,
                    )
                }
                typing -> Dots()
            }
        }
        if (role != Role.SYSTEM) {
            Text(
                listOfNotNull(who, at?.let(::time)).joinToString(" · "), color = NameGrey, fontSize = 11.sp,
                modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
            )
        }
    }
}

private fun time(at: Long): String = if (DateUtils.isToday(at)) {
    DateFormat.getTimeInstance(DateFormat.SHORT).format(Date(at))
} else {
    DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT).format(Date(at))
}

/** Tomo is thinking: three dots, one lit after another. */
@Composable
private fun Dots() {
    val phase by rememberInfiniteTransition(label = "dots")
        .animateFloat(0f, 3f, infiniteRepeatable(tween(900, easing = LinearEasing)), label = "phase")
    Row(Modifier.padding(vertical = 6.dp), horizontalArrangement = Arrangement.spacedBy(5.dp)) {
        repeat(3) { i ->
            val lit = phase.toInt() == i
            Box(Modifier.size(7.dp).clip(CircleShape).background(Color.White.copy(alpha = if (lit) 1f else 0.35f)))
        }
    }
}

@Composable
private fun ChatPicture(model: TomoUi, id: String, open: (String) -> Unit) {
    val picture = model.pictures[id]
    LaunchedEffect(id, picture == null, model.connected) {
        if (picture == null) model.wantPicture(id)
    }
    when (picture) {
        is Picture.Ready -> Image(
            picture.bitmap, contentDescription = "A picture", contentScale = ContentScale.Fit,
            modifier = Modifier.widthIn(max = 260.dp).fillMaxWidth()
                .aspectRatio(picture.bitmap.width.toFloat() / picture.bitmap.height.coerceAtLeast(1))
                .clip(RoundedCornerShape(8.dp)).clickable { open(id) },
        )
        Picture.Gone -> Text("(the picture is gone)", color = NoteGrey, fontSize = 13.sp)
        else -> Box(
            Modifier.size(180.dp, 120.dp).clip(RoundedCornerShape(8.dp)).background(Color(0x22FFFFFF)),
            contentAlignment = Alignment.Center,
        ) {
            CircularProgressIndicator(Modifier.size(20.dp), color = Accent, strokeWidth = 2.dp)
        }
    }
}

/** A picture from the chat, the whole screen; a tap closes it. */
@Composable
private fun PictureView(model: TomoUi, id: String, close: () -> Unit) {
    val picture = model.pictures[id] as? Picture.Ready ?: return
    Dialog(onDismissRequest = close, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        Box(Modifier.fillMaxSize().background(Color.Black).clickable(onClick = close), contentAlignment = Alignment.Center) {
            Image(picture.bitmap, contentDescription = "A picture", contentScale = ContentScale.Fit, modifier = Modifier.fillMaxSize())
        }
    }
}

@Composable
private fun Input(model: TomoUi) {
    var text by rememberSaveable { mutableStateOf("") }
    val picked = remember { mutableStateListOf<Uri>() }
    val pick = rememberLauncherForActivityResult(ActivityResultContracts.PickMultipleVisualMedia(MAX_PICTURES)) { uris ->
        picked.addAll(uris.take(MAX_PICTURES - picked.size))
    }
    val canSend = model.connected && (text.isNotBlank() || picked.isNotEmpty())
    Column(Modifier.fillMaxWidth().padding(horizontal = 6.dp, vertical = 6.dp)) {
        if (picked.isNotEmpty()) {
            Row(
                Modifier.horizontalScroll(rememberScrollState()).padding(start = 48.dp, bottom = 6.dp),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                picked.toList().forEach { uri -> Thumbnail(uri) { picked.remove(uri) } }
            }
        }
        Row(verticalAlignment = Alignment.Bottom) {
            IconButton(
                onClick = { pick.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
                enabled = picked.size < MAX_PICTURES,
            ) {
                Icon(Icons.Filled.Add, contentDescription = "Add a picture", tint = Color.White)
            }
            TextField(
                value = text, onValueChange = { text = it }, modifier = Modifier.weight(1f),
                placeholder = { Text("Message ${model.name}") }, shape = RoundedCornerShape(20.dp), maxLines = 5,
                colors = TextFieldDefaults.colors(
                    focusedContainerColor = Field, unfocusedContainerColor = Field, disabledContainerColor = Field,
                    focusedIndicatorColor = Color.Transparent, unfocusedIndicatorColor = Color.Transparent,
                    disabledIndicatorColor = Color.Transparent, cursorColor = Accent,
                    focusedTextColor = Color.White, unfocusedTextColor = Color.White,
                    focusedPlaceholderColor = NoteGrey, unfocusedPlaceholderColor = NoteGrey,
                ),
            )
            IconButton(
                onClick = {
                    model.say(text.trim(), picked.toList())
                    text = ""
                    picked.clear()
                },
                enabled = canSend,
            ) {
                Icon(Icons.AutoMirrored.Filled.Send, contentDescription = "Send", tint = if (canSend) Accent else NameGrey)
            }
        }
    }
}

/** A picture picked to go with the next message, small, with an × to take it off. */
@Composable
private fun Thumbnail(uri: Uri, remove: () -> Unit) {
    val context = LocalContext.current
    val bitmap by produceState<ImageBitmap?>(null, uri) {
        value = withContext(Dispatchers.IO) {
            runCatching {
                ImageDecoder.decodeBitmap(ImageDecoder.createSource(context.contentResolver, uri)) { decoder, info, _ ->
                    val scale = 192f / maxOf(info.size.width, info.size.height)
                    if (scale < 1f) {
                        decoder.setTargetSize(
                            maxOf(1, (info.size.width * scale).toInt()), maxOf(1, (info.size.height * scale).toInt()),
                        )
                    }
                    decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                }.asImageBitmap()
            }.getOrNull()
        }
    }
    Box(Modifier.size(64.dp).clip(RoundedCornerShape(8.dp)).background(Color(0x22FFFFFF))) {
        bitmap?.let { Image(it, contentDescription = null, contentScale = ContentScale.Crop, modifier = Modifier.fillMaxSize()) }
        Box(
            Modifier.align(Alignment.TopEnd).padding(2.dp).size(20.dp).clip(CircleShape)
                .background(Color(0xAA000000)).clickable(onClick = remove),
            contentAlignment = Alignment.Center,
        ) {
            Icon(Icons.Filled.Close, contentDescription = "Take it off", tint = Color.White, modifier = Modifier.size(14.dp))
        }
    }
}

/**
 * Before there's a way to Tomo: over Bluetooth — permission, Bluetooth on,
 * and which computer — or, from anywhere, the internet link.
 */
@Composable
private fun Setup(model: TomoUi, modifier: Modifier) {
    val context = LocalContext.current
    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { model.refresh() }
    val enable = rememberLauncherForActivityResult(ActivityResultContracts.StartActivityForResult()) { model.refresh() }
    var computers by remember(model.status) { mutableStateOf(model.computers()) }
    LazyColumn(modifier, contentPadding = PaddingValues(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        model.notice?.let { notice -> item { Notice(notice) } }
        when (model.status) {
            Status.NeedsPermission -> item {
                Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Note("Near the computer, this app reaches ${model.name} over Bluetooth — with the devices this phone is paired with only.")
                    Button(onClick = { permission.launch(Manifest.permission.BLUETOOTH_CONNECT) }, colors = accented()) {
                        Text("Allow")
                    }
                    TextButton(onClick = {
                        context.startActivity(
                            Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", context.packageName, null)),
                        )
                    }) { Text("Open the app's settings", color = Accent) }
                }
            }
            Status.BluetoothOff -> item {
                Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Note("Bluetooth is off.")
                    Button(onClick = { enable.launch(Intent(BluetoothAdapter.ACTION_REQUEST_ENABLE)) }, colors = accented()) {
                        Text("Turn Bluetooth on")
                    }
                }
            }
            Status.NoBluetooth -> item { Note("This phone has no Bluetooth: ${model.name} is reached through its internet link.") }
            else -> computers(model, computers) { computers = model.computers() }
        }
        item { LinkCard(model) }
    }
}

private fun LazyListScope.computers(model: TomoUi, computers: List<Computer>, lookAgain: () -> Unit) {
    item {
        Text("Which computer is ${model.name} on?", color = Color.White, fontSize = 18.sp, fontWeight = FontWeight.SemiBold)
    }
    items(computers) { computer -> ComputerRow(computer) { model.choose(computer) } }
    item {
        Column {
            Note(
                (if (computers.isEmpty()) "This phone isn't paired with anything yet. " else "Not in the list? ") +
                    "Pair the phone with the computer first — on Windows: Settings › Bluetooth & devices › Add device › " +
                    "Bluetooth, with this phone's Bluetooth settings open — then come back here.",
            )
            TextButton(onClick = lookAgain) { Text("Look again", color = Accent) }
        }
    }
}

/** Tomo's internet link: its QR code, scanned — or the link, pasted. */
@Composable
private fun LinkCard(model: TomoUi, done: () -> Unit = {}) {
    val context = LocalContext.current
    val clipboard = LocalClipboardManager.current
    var trouble by remember { mutableStateOf<String?>(null) }
    fun use(text: String) {
        if (model.useLink(text)) {
            trouble = null
            done()
        } else {
            trouble = "That isn't ${model.name}'s link: it starts with https:// and has #k= in it."
        }
    }
    Column(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(Panel).padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Text("From anywhere: the internet link", color = Color.White, fontSize = 16.sp, fontWeight = FontWeight.SemiBold)
        val host = model.linkHost
        Note(
            if (host != null) {
                "${model.name}'s link: $host. A new one — after /link new, or when ${model.name} starts again — " +
                    "comes over Bluetooth by itself, or is scanned here the same way."
            } else {
                "Away from the computer, ${model.name} is reached through Cloudflare: type /link on in ${model.name}'s " +
                    "chat on the computer, then scan the QR code it shows — or paste the link."
            },
        )
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
            Button(
                onClick = {
                    scan(context, ::use) {
                        trouble = "This phone can't scan here (that needs Google Play services). Scan the code with " +
                            "the camera and, on the page, choose ⋮ › Open in Tomo's app — or paste the link."
                    }
                },
                colors = accented(),
            ) { Text("Scan the code") }
            TextButton(onClick = { use(clipboard.getText()?.text.orEmpty()) }) { Text("Paste the link", color = Accent) }
        }
        if (host != null) {
            TextButton(onClick = { model.forgetLink(); done() }) { Text("Forget this link", color = Danger) }
        }
        trouble?.let { Text(it, color = Danger, fontSize = 13.sp) }
    }
}

/** The link's QR code, read with Google's code scanner (it asks for no camera permission: it's Google Play's own). */
private fun scan(context: Context, found: (String) -> Unit, failed: () -> Unit) {
    val options = GmsBarcodeScannerOptions.Builder().setBarcodeFormats(Barcode.FORMAT_QR_CODE).enableAutoZoom().build()
    try {
        GmsBarcodeScanning.getClient(context, options).startScan()
            .addOnSuccessListener { barcode -> barcode.rawValue?.let(found) }
            .addOnFailureListener { failed() }
    } catch (e: RuntimeException) { // no Google Play services at all
        failed()
    }
}

private fun turnedAway(model: TomoUi, status: Status.TurnedAway): String {
    val computer = model.computerName.ifBlank { "the computer" }
    return if (status.unanswered) "No one answered on $computer in time." else "$computer didn't let this phone in."
}

/** Not let in at the computer (or no one answered there): ask again with a tap. */
@Composable
private fun TurnedAway(model: TomoUi) {
    val status = model.status as? Status.TurnedAway ?: return
    Row(
        Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(turnedAway(model, status), color = NoteGrey, fontSize = 14.sp, modifier = Modifier.weight(1f))
        Spacer(Modifier.width(12.dp))
        Button(onClick = model::askAgain, colors = accented()) { Text("Ask again") }
    }
}

/** Another phone or a browser took Tomo over: back here with a tap. */
@Composable
private fun Elsewhere(model: TomoUi) {
    Row(
        Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text("${model.name} is open on another device now.", color = NoteGrey, fontSize = 14.sp, modifier = Modifier.weight(1f))
        Spacer(Modifier.width(12.dp))
        Button(onClick = model::useHere, colors = accented()) { Text("Use here") }
    }
}

@Composable
private fun Notice(text: String) {
    Text(
        text, color = SystemText, fontSize = 14.sp,
        modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(SystemBubble).padding(12.dp),
    )
}

@Composable
private fun ComputerRow(computer: Computer, choose: () -> Unit) {
    Row(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(Panel).clickable(onClick = choose)
            .padding(horizontal = 14.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(Modifier.weight(1f)) {
            Text(computer.name, color = Color.White, fontSize = 16.sp)
            Text(computer.address, color = NameGrey, fontSize = 12.sp)
        }
        if (computer.isComputer) Text("computer", color = Accent, fontSize = 12.sp)
    }
}

@Composable
private fun Note(text: String) {
    Text(text, color = NoteGrey, fontSize = 14.sp)
}

@Composable
private fun accented() = ButtonDefaults.buttonColors(containerColor = Accent, contentColor = Background)
