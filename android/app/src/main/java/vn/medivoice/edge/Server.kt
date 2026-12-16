package vn.medivoice.edge

import android.content.res.AssetManager
import fi.iki.elonen.NanoHTTPD
import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.io.FileInputStream
import java.io.IOException
import java.io.InputStream
import java.util.Collections
import java.util.Timer
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.concurrent.scheduleAtFixedRate

/**
 * In-app web server on 127.0.0.1 only: serves the web UI from the APK's assets (assets/web =
 * web/dist-android) and answers the /api/... calls of the Phiên dịch and Người Điếc (sign
 * language) screens from [Engine] and [SignApi], Học and Sức khỏe from the laptop's Python
 * ([PyBridge]), including the server-sent stream the UI listens to (/api/stream: "state",
 * "meter" and "ble" events).
 */
class Server(
    private val assets: AssetManager,
    private val engine: Engine,
    private val signApi: SignApi,
    private val py: PyBridge,
    port: Int,
) : NanoHTTPD("127.0.0.1", port) {

    private val clients = Collections.synchronizedList(ArrayList<SseStream>())
    private val keepAlive = Timer("sse-keepalive", true)
    @Volatile private var pending = false

    init {
        engine.onChange = { schedule() }
        engine.onMeter = { m -> broadcast("meter", m.toString()) }
        engine.onEvent = { name, data -> broadcast(name, data) }  // health: "ble" readings
        keepAlive.scheduleAtFixedRate(15_000, 15_000) { synchronized(clients) { clients.toList() }.forEach { it.push(": keep-alive\n\n") } }
    }

    /** Coalesce bursts of changes into one "state" event every 60 ms at most. */
    private fun schedule() {
        if (pending) return
        pending = true
        keepAlive.schedule(object : java.util.TimerTask() {
            override fun run() {
                pending = false
                broadcast("state", engine.snapshot().toString())
            }
        }, 60)
    }

    private fun broadcast(event: String, data: String) {
        val msg = "event: $event\ndata: $data\n\n"
        synchronized(clients) { clients.toList() }.forEach { if (!it.push(msg)) clients.remove(it) }
    }

    /** NanoHTTPD gzips every text reply when the browser accepts it; GZIPOutputStream holds the
     *  event stream in its buffer, so the WebView never saw a state event. Keep the stream plain. */
    override fun useGzipWhenAccepted(r: Response): Boolean =
        r.mimeType?.startsWith("text/event-stream") != true && super.useGzipWhenAccepted(r)

    override fun serve(session: IHTTPSession): Response {
        val uri = session.uri
        return try {
            when {
                uri.startsWith("/api/") -> api(session, uri)
                else -> static(uri)
            }
        } catch (e: Exception) {
            json(Response.Status.INTERNAL_ERROR, JSONObject().put("message", e.message ?: "lỗi"))
        }
    }

    private fun bodyBytes(session: IHTTPSession): ByteArray {
        val len = session.headers["content-length"]?.toIntOrNull() ?: 0
        if (len <= 0) return ByteArray(0)
        val buf = ByteArray(len)
        var off = 0
        while (off < len) {
            val n = session.inputStream.read(buf, off, len - off)
            if (n < 0) break
            off += n
        }
        return if (off == len) buf else buf.copyOf(off)
    }

    private fun bodyText(session: IHTTPSession): String = String(bodyBytes(session), Charsets.UTF_8)

    /** Học and Sức khỏe: the laptop's Python routes (PyBridge.kt, python/mv_bridge.py). The body
     *  goes over as bytes: a BP monitor photo is a JPEG, not text. */
    private fun python(session: IHTTPSession, uri: String): Response {
        val r = py.handle(session.method.name, uri, session.queryParameterString, bodyBytes(session))
        val mime = if (r.mime.startsWith("application/json") && !r.mime.contains("charset")) "application/json; charset=utf-8" else r.mime
        if (r.stream != null) {
            // Đoạn dài's own event stream (/api/longform/stream), chunk by chunk from Python
            return newChunkedResponse(status(r.status), mime, r.stream).apply {
                r.headers.forEach { (k, v) -> addHeader(k, v) }
            }
        }
        return newFixedLengthResponse(status(r.status), mime, ByteArrayInputStream(r.body), r.body.size.toLong()).apply {
            addHeader("Cache-Control", "no-store")
            r.headers.forEach { (k, v) -> addHeader(k, v) }
        }
    }

    private fun body(session: IHTTPSession): JSONObject =
        try { JSONObject(bodyText(session)) } catch (_: Exception) { JSONObject() }

    private fun status(code: Int): Response.Status =
        Response.Status.values().firstOrNull { it.requestStatus == code } ?: Response.Status.INTERNAL_ERROR

    /** The sign-language screen (Sign.kt): its runtime and model files, and taught examples. */
    private fun sign(session: IHTTPSession, sub: String): Response =
        when (val out = signApi.handle(session.method.name, sub) { bodyText(session) }) {
            is SignApi.Out.Asset -> newFixedLengthResponse(Response.Status.OK, out.mime, FileInputStream(out.file), out.file.length()).apply {
                addHeader("Cache-Control", "public, max-age=86400")
            }
            is SignApi.Out.Json -> newFixedLengthResponse(status(out.status), "application/json; charset=utf-8", out.body.toString()).apply {
                addHeader("Cache-Control", "no-store")
                out.headers.forEach { (k, v) -> addHeader(k, v) }
            }
        }

    private fun ok(msg: String = ""): Response = json(Response.Status.OK, JSONObject().put("ok", true).put("message", msg))

    private fun json(status: Response.Status, o: JSONObject): Response =
        newFixedLengthResponse(status, "application/json; charset=utf-8", o.toString()).apply {
            addHeader("Cache-Control", "no-store")
        }

    private fun api(session: IHTTPSession, uri: String): Response {
        val post = session.method == Method.POST
        if (uri.startsWith("/api/sign/")) return sign(session, uri.removePrefix("/api/sign/"))
        // The laptop's Python: Học, Sức khỏe, phiếu tóm tắt + QR + emergency terms, Nạp WAV, Đoạn dài
        if (PY_PREFIXES.any { uri.startsWith(it) }) return python(session, uri)
        return when (uri) {
            "/api/state" -> json(Response.Status.OK, engine.snapshot())
            "/api/history" -> json(Response.Status.OK, engine.historyJson(session.parms["after"]?.toIntOrNull() ?: 0))
            "/api/stream" -> stream()
            "/api/system" -> json(Response.Status.OK, engine.system())
            "/api/system/reverify" -> ok()
            "/api/translate/record" -> { engine.record(body(session).optString("action", "toggle")); ok() }
            "/api/translate/text" -> { engine.translateText(body(session).optString("text")); ok() }
            "/api/translate/direction" -> { val b = body(session); engine.chooseDirection(if (b.has("direction")) b.optString("direction") else null); ok() }
            "/api/translate/pair" -> { engine.choosePair(body(session).optString("pair")); ok() }
            "/api/translate/stop_audio" -> { engine.stopAudio(); ok() }
            "/api/translate/cancel" -> { engine.record("stop"); ok() }
            "/api/translate/replay" -> { engine.replay(); ok() }
            "/api/translate/confirm" -> { engine.replay(); ok() }
            "/api/session/reset" -> { engine.reset(); ok() }
            "/api/conversation/start" -> { engine.startConversation(); ok() }
            "/api/conversation/stop" -> { engine.stopConversation(); ok() }
            "/api/settings" -> { if (post) engine.settings(body(session)); ok() }
            "/api/settings/translation_mode" -> ok("Máy tính bảng chỉ có một chế độ dịch.")
            else -> json(Response.Status.NOT_FOUND, JSONObject().put("message", "Chức năng này chỉ có trên bản laptop."))
        }
    }

    private fun stream(): Response {
        val s = SseStream()
        s.push("retry: 1000\n\nevent: state\ndata: ${engine.snapshot()}\n\n")
        clients.add(s)
        return newChunkedResponse(Response.Status.OK, "text/event-stream", s).apply {
            addHeader("Cache-Control", "no-cache")
            addHeader("X-Accel-Buffering", "no")
        }
    }

    private fun static(uri: String): Response {
        val path = uri.trimStart('/').ifEmpty { "index.html" }
        val stream = try {
            assets.open("web/$path")
        } catch (_: IOException) {
            // single-page app: unknown paths get the shell
            return newChunkedResponse(Response.Status.OK, "text/html; charset=utf-8", assets.open("web/index.html"))
                .apply { addHeader("Cache-Control", "no-store") }
        }
        val mime = when (path.substringAfterLast('.', "").lowercase()) {
            "html" -> "text/html; charset=utf-8"
            "js", "mjs" -> "text/javascript; charset=utf-8"
            "css" -> "text/css; charset=utf-8"
            "svg" -> "image/svg+xml"
            "png" -> "image/png"
            "json", "webmanifest" -> "application/json"
            "woff2" -> "font/woff2"
            "woff" -> "font/woff"
            "wav" -> "audio/wav"
            "wasm" -> "application/wasm"
            else -> "application/octet-stream"
        }
        return newChunkedResponse(Response.Status.OK, mime, stream).apply {
            addHeader("Cache-Control", if (path == "index.html") "no-store" else "max-age=31536000, immutable")
        }
    }

    /** A blocking InputStream fed by [push]; NanoHTTPD reads it into the chunked response. */
    companion object {
        /** Routes answered by the laptop's Python modules (PyBridge.kt, python/mv_bridge.py). */
        private val PY_PREFIXES = listOf("/api/learn/", "/api/health/", "/api/summary", "/api/emergency/", "/api/batch", "/api/longform/")
    }

    class SseStream : InputStream() {
        private val queue = LinkedBlockingQueue<ByteArray>()
        private var current: ByteArray? = null
        private var pos = 0
        @Volatile private var closed = false

        fun push(text: String): Boolean {
            if (closed) return false
            queue.offer(text.toByteArray(Charsets.UTF_8))
            return true
        }

        override fun read(): Int {
            val b = ByteArray(1)
            return if (read(b, 0, 1) <= 0) -1 else (b[0].toInt() and 0xff)
        }

        override fun read(b: ByteArray, off: Int, len: Int): Int {
            while (!closed) {
                val cur = current
                if (cur != null && pos < cur.size) {
                    val n = minOf(len, cur.size - pos)
                    System.arraycopy(cur, pos, b, off, n)
                    pos += n
                    return n
                }
                current = queue.poll(20, TimeUnit.SECONDS) ?: continue
                pos = 0
            }
            return -1
        }

        override fun available(): Int = (current?.size ?: 0) - pos

        override fun close() {
            closed = true
        }
    }
}
