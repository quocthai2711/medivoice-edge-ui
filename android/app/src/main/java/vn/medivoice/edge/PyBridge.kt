package vn.medivoice.edge

import android.content.Context
import android.util.Log
import com.chaquo.python.PyObject
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/**
 * Học (learn) and Sức khỏe (health): the laptop's own Python modules running in the app's
 * embedded CPython (Chaquopy). Python starts in the background at launch; Server.kt hands it
 * every /api/learn/... and /api/health/... request (python/mv_bridge.py: handle) and waits for it
 * to be up. The learn module's progress file and the health readings (SQLite) stay in the
 * app's private storage (files/py/data/...), like data/ on the laptop.
 */
class PyBridge(private val context: Context, private val engine: Engine, private val ble: Ble) {

    class Reply(val status: Int, val mime: String, val body: ByteArray, val headers: Map<String, String>, val stream: java.io.InputStream? = null)

    private val ready = CountDownLatch(1)
    @Volatile private var module: PyObject? = null
    @Volatile private var error = ""
    private val root = File(context.filesDir, "py")

    fun start() {
        Thread({ boot() }, "python-start").start()
    }

    private fun boot() {
        val t0 = System.currentTimeMillis()
        try {
            copyCurriculum()
            if (!Python.isStarted()) Python.start(AndroidPlatform(context))
            val m = Python.getInstance().getModule("mv_bridge")
            val err = m.callAttr("init", PyHost(engine, ble, context.cacheDir), root.absolutePath).toString()
            if (err.isEmpty()) {
                module = m
                engine.pyStateProvider = { extraState(m) }
                engine.pyBusyProvider = { m.callAttr("busy_owner").toString() }
                ble.onData = { address, uuid, value ->
                    try { m.callAttr("ble_data", address, uuid, value) } catch (e: Throwable) { Log.e(TAG, "ble_data", e) }
                }
                Log.i(TAG, "Python (learn, health) ready in ${System.currentTimeMillis() - t0} ms")
            } else {
                error = err
                Log.e(TAG, "Python init failed:\n$err")
            }
        } catch (e: Throwable) {
            error = "${e.javaClass.simpleName}: ${e.message}"
            Log.e(TAG, "Python start failed", e)
        } finally {
            ready.countDown()
        }
    }

    /** The curriculum JSON files (data/phrasebook) from the APK into files/py/data/phrasebook (every start: an app
     *  update brings its own curriculum). */
    private fun copyCurriculum() {
        // assets/pydata/<dir> -> files/py/<target>: the curriculum, the emergency terms and the
        // drug lexicon (configs/medical_terms).
        copyAssets("pydata/phrasebook", File(root, "data/phrasebook"))
        copyAssets("pydata/configs", File(root, "configs"))
        copyAssets("pydata/longform", File(root, "longform_data"))
    }

    private fun copyAssets(asset: String, dst: File) {
        val names = context.assets.list(asset).orEmpty()
        dst.mkdirs()
        for (name in names) {
            val child = "$asset/$name"
            if (context.assets.list(child).orEmpty().isNotEmpty()) {
                copyAssets(child, File(dst, name))  // a folder
            } else {
                context.assets.open(child).use { inp -> File(dst, name).outputStream().use { inp.copyTo(it) } }
            }
        }
    }

    private fun extraState(m: PyObject): JSONObject? = try {
        JSONObject(m.callAttr("extra_state").toString())
    } catch (e: Throwable) {
        null
    }

    /** A streamed reply (Đoạn dài's event stream): Python produces the chunks, this reads them. */
    inner class PyStream(private val sid: String) : java.io.InputStream() {
        private var cur = ByteArray(0)
        private var pos = 0
        @Volatile private var closed = false

        override fun read(): Int {
            val one = ByteArray(1)
            return if (read(one, 0, 1) <= 0) -1 else one[0].toInt() and 0xff
        }

        override fun read(b: ByteArray, off: Int, len: Int): Int {
            while (pos >= cur.size) {
                if (closed) return -1
                val next = module?.callAttr("stream_next", sid, 1000) ?: return -1
                cur = next.toJava(ByteArray::class.java)
                pos = 0
            }
            val n = minOf(len, cur.size - pos)
            System.arraycopy(cur, pos, b, off, n)
            pos += n
            return n
        }

        override fun available(): Int = cur.size - pos

        override fun close() {
            if (closed) return
            closed = true
            try { module?.callAttr("stream_close", sid) } catch (_: Throwable) {}
        }
    }

    fun handle(method: String, path: String, query: String?, body: ByteArray): Reply {
        if (!ready.await(90, TimeUnit.SECONDS)) {
            return fail(503, "Học và Sức khỏe đang khởi động, thử lại sau vài giây.")
        }
        val m = module ?: return fail(503, "Không khởi động được Học / Sức khỏe trên máy này: ${error.lines().lastOrNull { it.isNotBlank() } ?: "lỗi"}")
        return try {
            val r = m.callAttr("handle", method, path, query ?: "", body).asList()
            val headers = JSONObject(r[3].toString())
            Reply(
                r[0].toInt(),
                r[1].toString(),
                r[2].toJava(ByteArray::class.java),
                headers.keys().asSequence().associateWith { headers.getString(it) },
                if (r.size > 4) PyStream(r[4].toString()) else null,
            )
        } catch (e: Throwable) {
            Log.e(TAG, "python $method $path", e)
            fail(500, "Lỗi Học / Sức khỏe: ${e.message}")
        }
    }

    private fun fail(status: Int, message: String) = Reply(
        status, "application/json",
        JSONObject().put("ok", false).put("message", message).put("detail", message).toString().toByteArray(Charsets.UTF_8),
        emptyMap(),
    )

    companion object {
        private const val TAG = "MediVoice"

        fun floats(pcm: ByteArray): FloatArray {
            val fb = ByteBuffer.wrap(pcm).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            return FloatArray(fb.remaining()).also { fb.get(it) }
        }

        fun bytes(samples: FloatArray): ByteArray {
            val bb = ByteBuffer.allocate(samples.size * 4).order(ByteOrder.LITTLE_ENDIAN)
            bb.asFloatBuffer().put(samples)
            return bb.array()
        }
    }
}

/**
 * What Python's mv_bridge reaches for (the laptop's desktop controller, microphone and
 * sounddevice): every method is called from Python threads. Audio crosses as little-endian
 * float32 bytes, JSON as strings.
 */
@Suppress("unused")
class PyHost(private val engine: Engine, private val ble: Ble, private val tmpDir: File) {
    // Nạp WAV and Đoạn dài: MT, language ID + ASR, timed ASR, file decoding, the mic stream.
    fun translate(text: String, src: String, tgt: String): String = engine.translateForPy(text, src, tgt).toString()
    fun transcribeAuto(pcm: ByteArray, a: String, b: String): String = engine.transcribeAuto(PyBridge.floats(pcm), a, b).toString()
    fun transcribeTimed(lang: String, pcm: ByteArray): String = engine.transcribeTimed(lang, PyBridge.floats(pcm)).toString()
    fun decodeAudio(data: ByteArray): ByteArray = PyBridge.bytes(AudioDecoder.decode(data, tmpDir))
    fun streamStart(block: Int): Boolean = engine.streamStart(block)
    fun streamRead(timeoutMs: Int): ByteArray? = engine.streamRead(timeoutMs)?.let { PyBridge.bytes(it) }
    fun streamStop() = engine.streamStop()
    // Đoạn dài's end-of-speech: Silero speech probability per 512-sample frame (the laptop's
    // SileroVAD.prob through onnxruntime; here sherpa-onnx's own Silero).
    fun vadProb(pcm: ByteArray): Double = engine.vadProb(PyBridge.floats(pcm)).toDouble()
    fun vadReset() = engine.vadReset()

    // Sức khỏe: Bluetooth health devices (Ble.kt); readings come back through ble_data.
    fun bleAvailable(): Boolean = ble.available()
    fun bleScan(timeoutS: Double): String = ble.scan(timeoutS).toString()
    fun bleConnect(address: String, wantedJson: String): String {
        val arr = org.json.JSONArray(wantedJson)
        return ble.connect(address, (0 until arr.length()).map { arr.getString(it).lowercase() }.toSet()).toString()
    }
    fun bleDisconnect() = ble.disconnect()

    fun stage(): String = engine.stage
    fun continuousActive(): Boolean = engine.contActive
    fun modelStates(): String = engine.modelStatesJson()
    fun pair(): String = engine.pair

    fun speak(text: String, lang: String, rate: Double): String = engine.speakBlocking(text, lang, rate.toFloat()).toString()
    fun transcribe(lang: String, pcm: ByteArray): String = engine.transcribePcm(lang, PyBridge.floats(pcm)).toString()

    fun recStart(maxSeconds: Double): Boolean = engine.practiceStart(maxSeconds.toFloat())
    fun recLevel(): Double = engine.practiceLevel.toDouble()
    fun recDone(): Boolean = engine.practiceDone()
    fun recStop(): ByteArray = PyBridge.bytes(engine.practiceStop())

    fun playPcm(pcm: ByteArray, rate: Int) = engine.playPcm(PyBridge.floats(pcm), rate)
    fun playWait() = engine.playWait()
    fun playStop() = engine.stopAudio()

    fun history(after: Int): String = engine.historyJson(after).toString()
    fun changed() = engine.notifyChanged()
    fun event(name: String, data: String) {
        engine.onEvent?.invoke(name, data)
    }
}
