package vn.medivoice.edge

import android.media.AudioRecord
import android.os.Build
import android.util.Log
import java.io.File
import org.json.JSONArray
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.CompletableFuture
import java.util.concurrent.Executors
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

private const val TAG = "MediVoice"

/** One translated turn, in the shape the web UI reads (api.ts: Turn / Outcome). */
data class Turn(
    val id: Int,
    val time: String,
    val src: String,
    val tgt: String,
    val source: String,
    val translated: String,
    val kind: String,
    val error: String,
    val asrMs: Long?,
    val mtMs: Long?,
    var ttsFirstMs: Long?,
    var totalMs: Long?,
) {
    fun json(): JSONObject = JSONObject()
        .put("request_id", id).put("time", time)
        .put("source_lang", src).put("target_lang", tgt)
        .put("source_text", source).put("translated_text", translated)
        .put("kind", kind).put("codes", JSONArray()).put("reasons", JSONArray())
        .put("origin", if (kind == "error") "ERROR" else "MT").put("engine", "hy_mt")
        .put("asr_confidence", JSONObject.NULL)
        .put("asr_ms", asrMs ?: JSONObject.NULL).put("mt_ms", mtMs ?: JSONObject.NULL)
        .put("tts_first_ms", ttsFirstMs ?: JSONObject.NULL).put("total_ms", totalMs ?: JSONObject.NULL)
        .put("emergency", JSONObject.NULL)
}

/**
 * The tablet's whole back end: state, the pipeline (ASR -> MT -> TTS) and the state stream.
 * Mirrors what the laptop server gives the web UI (src/web/backend.py snapshot()), for the
 * Phiên dịch screen: Từng câu (record / type), Hội thoại (continuous listening), the
 * full-screen subtitles and Vivi. Learn / health / long-passage modes stay on the laptop.
 */
class Engine(val models: Models) {
    private val threads = minOf(6, Runtime.getRuntime().availableProcessors())
    val asr = Asr(models, 4)
    val tts = Tts(models, 4)
    val mt = Mt(models.mt, threads)
    private val player = Player()
    private val mic = Mic()

    private val work = Executors.newSingleThreadExecutor()
    private val ids = AtomicInteger(0)
    private val history = ArrayList<Turn>()
    private val lock = Any()

    // --- state ------------------------------------------------------------------------------
    @Volatile var stage = "IDLE"
    @Volatile var banner = "Đang nạp model…"
    @Volatile var pair = "vi-en"
    @Volatile var direction = "vi_to_en"
    @Volatile var autoPlay = true
    @Volatile var alertSound = false
    @Volatile var voice = "female"
    @Volatile var transcript = ""
    @Volatile var outcome: Turn? = null
    @Volatile var speaking = false
    @Volatile private var recActive = false
    @Volatile private var recStart = 0L
    @Volatile var level = 0f
    @Volatile var contActive = false
    @Volatile private var contStarted: Double? = null
    @Volatile private var convRun: JSONObject? = null
    private val segments = ArrayList<Pair<String, String>>() // phase, source text
    private val modelState = HashMap<String, String>().apply { put("hy_mt", "LOADING"); put("asr", "LOADING"); put("tts", "LOADING") }
    private var version = 0
    private var lastAudio: Pair<FloatArray, Int>? = null
    private val startedAt = System.currentTimeMillis()

    /** Called on every state change (the server pushes it to the open streams). */
    var onChange: (() -> Unit)? = null
    var onMeter: ((JSONObject) -> Unit)? = null

    private fun changed() {
        synchronized(lock) { version++ }
        onChange?.invoke()
    }

    val src: String get() = direction.substringBefore("_to_")
    val tgt: String get() = direction.substringAfter("_to_")
    private val other: String get() = pair.substringAfter("-")

    // --- start-up ---------------------------------------------------------------------------
    fun warmUp() {
        work.execute {
            try {
                modelState["asr"] = "LOADING"; changed()
                asr.warm("vi"); asr.warm(other)
                modelState["asr"] = "READY"; changed()
                modelState["tts"] = "LOADING"; changed()
                tts.warm("vi")
                modelState["tts"] = "READY"; changed()
                modelState["hy_mt"] = "LOADING"; changed()
                modelState["hy_mt"] = if (mt.load()) "READY" else "ERROR"
                banner = if (modelState["hy_mt"] == "READY") "Sẵn sàng. Bấm micro rồi nói, hoặc gõ câu cần dịch." else "Không nạp được model dịch."
            } catch (e: Throwable) {
                Log.e(TAG, "warm-up failed", e)
                banner = "Lỗi nạp model: ${e.message}"
            }
            changed()
        }
    }

    // --- snapshot (api.ts Snapshot) ----------------------------------------------------------
    fun snapshot(): JSONObject {
        val tail = synchronized(history) { history.takeLast(20).map { it.json() } }
        val count = synchronized(history) { history.size }
        val o = outcome
        val pairs = JSONArray()
        for ((id, label) in listOf("vi-en" to "Việt ⇄ Anh", "vi-zh" to "Việt ⇄ Trung", "vi-ko" to "Việt ⇄ Hàn")) {
            pairs.put(JSONObject().put("id", id).put("label", label).put("status", "ready").put("active", id == pair).put("note", ""))
        }
        val segs = JSONArray()
        synchronized(segments) { for ((ph, t) in segments) segs.put(JSONObject().put("phase", ph).put("source_text", t)) }
        val pyExtra = try { pyStateProvider?.invoke() } catch (_: Throwable) { null }
        return JSONObject()
            .put("version", synchronized(lock) { version }).put("fake", false).put("mic_replay", JSONObject.NULL)
            .put("platform", "android")
            .put("stage", stage).put("banner", banner)
            .put("worker_status", "Máy tính bảng · ASR sherpa-onnx · dịch HY-MT1.5 1.8B · giọng Supertonic / Melo")
            .put("direction", direction).put("pair", pair).put("source_lang", src).put("target_lang", tgt)
            .put("model_tier", "hy_mt").put("effective_tier", "hy_mt").put("voice", voice)
            .put("auto_play", autoPlay).put("alert_sound", alertSound)
            .put("models", JSONObject(modelState as Map<*, *>)).put("tts_note", "")
            .put("transcript", transcript).put("asr_confidence", JSONObject.NULL).put("mismatch_warning", JSONObject.NULL)
            .put("outcome", if (o == null) JSONObject.NULL else o.json().put("is_current", true).put("confirmed", true)
                .put("needs_confirm", false).put("error", o.error))
            .put("recording", JSONObject().put("active", recActive).put("elapsed_s", if (recActive) (System.currentTimeMillis() - recStart) / 1000.0 else 0.0)
                .put("level", level.toDouble()).put("max_s", 15.0))
            .put("speaking", speaking).put("busy", stage != "IDLE")
            .put("continuous", JSONObject().put("active", contActive).put("started_at", contStarted ?: JSONObject.NULL).put("segments", segs))
            .put("conv_run", convRun ?: JSONObject.NULL)
            .put("history_count", count).put("history_tail", JSONArray(tail))
            .put("pairs", pairs).put("translation_modes", JSONObject())
            .put("batch", pyExtra?.opt("batch") ?: JSONObject.NULL).put("guard", pyExtra?.opt("guard") ?: JSONObject.NULL)
            .put("practice", pyExtra?.opt("practice") ?: JSONObject().put("active", false).put("level", 0.0))
    }

    fun historyJson(after: Int): JSONObject {
        val items = synchronized(history) { history.filter { it.id > after }.map { it.json() } }
        return JSONObject().put("items", JSONArray(items))
    }

    // --- actions ----------------------------------------------------------------------------
    fun choosePair(p: String) {
        if (p !in setOf("vi-en", "vi-zh", "vi-ko") || recActive || contActive) return
        pair = p
        direction = "vi_to_${other}"
        banner = "Đã chọn cặp ${p.uppercase()}."
        work.execute { try { asr.warm(other) } catch (e: Throwable) { Log.e(TAG, "asr", e) } }
        changed()
    }

    fun chooseDirection(d: String?) {
        if (recActive) return
        direction = when {
            d != null && (d == "vi_to_$other" || d == "${other}_to_vi") -> d
            else -> "${tgt}_to_${src}"
        }
        banner = "Đã đổi chiều dịch: ${name(src)} → ${name(tgt)}."
        changed()
    }

    fun reset() {
        synchronized(history) { history.clear() }
        outcome = null
        transcript = ""
        banner = "Phiên mới."
        changed()
    }

    fun stopAudio() {
        player.stop()
    }

    fun replay() {
        val a = lastAudio ?: return
        work.execute { play(a) }
    }

    fun translateText(text: String) {
        val t = text.trim()
        if (t.isEmpty() || contActive || refuseIfPythonBusy()) return
        work.execute { pipeline(null, t, src, tgt) }
    }

    /** Từng câu: start / stop / toggle the microphone; ends by itself after a pause or 15 s. */
    fun record(action: String) {
        when {
            action == "stop" || (action == "toggle" && recActive) -> recActive = false
            !recActive && !contActive && stage == "IDLE" && !refuseIfPythonBusy() -> startRecording()
        }
    }

    private fun startRecording() {
        recActive = true
        recStart = System.currentTimeMillis()
        stage = "RECORDING_MIC"
        banner = "Đang nghe… nói hết câu rồi dừng."
        player.stop()
        changed()
        Thread {
            val samples = ArrayList<FloatArray>()
            val vad = makeVad(models.vad, 0.8f, 15f)
            var heard = false
            var rec: AudioRecord? = null
            try {
                rec = mic.open()
                val buf = FloatArray(512)
                var lastMeter = 0L
                while (recActive) {
                    val n = rec.read(buf, 0, buf.size, AudioRecord.READ_BLOCKING)
                    if (n <= 0) continue
                    val chunk = buf.copyOf(n)
                    samples.add(chunk)
                    level = Mic.rms(buf, n)
                    vad.acceptWaveform(chunk)
                    if (vad.isSpeechDetected()) heard = true
                    if (heard && !vad.isSpeechDetected() && !vad.empty()) recActive = false // end of sentence
                    val now = System.currentTimeMillis()
                    if (now - recStart > 15_000) recActive = false
                    if (now - lastMeter > 80) {
                        lastMeter = now
                        onMeter?.invoke(JSONObject().put("active", true).put("elapsed_s", (now - recStart) / 1000.0).put("level", level.toDouble()).put("practice_level", 0.0))
                    }
                }
            } catch (e: Throwable) {
                Log.e(TAG, "mic", e)
                banner = "Không mở được micro."
            } finally {
                try { rec?.stop(); rec?.release() } catch (_: Exception) {}
                vad.release()
                recActive = false
                level = 0f
            }
            val total = samples.sumOf { it.size }
            val audio = FloatArray(total).also { out -> var o = 0; for (c in samples) { c.copyInto(out, o); o += c.size } }
            if (total < SR / 3) {
                stage = "IDLE"; banner = "Chưa nghe thấy lời nói."; changed(); return@Thread
            }
            work.execute { pipeline(audio, null, src, tgt) }
        }.start()
    }

    /** ASR (when audio) -> MT -> TTS; records the turn; plays it when auto-play is on. */
    private fun pipeline(audio: FloatArray?, typed: String?, s: String, t: String) {
        val t0 = System.currentTimeMillis()
        var asrMs: Long? = null
        val text: String
        try {
            if (audio != null) {
                stage = "TRANSCRIBING_ASR"; banner = "Đang nhận dạng giọng nói…"; changed()
                val a0 = System.currentTimeMillis()
                text = asr.transcribe(s, audio)
                asrMs = System.currentTimeMillis() - a0
                transcript = text
                if (text.isBlank()) {
                    stage = "IDLE"; banner = "Chưa nhận được lời nói, mời nói lại."; changed(); return
                }
            } else {
                text = typed ?: return
                transcript = text
            }
            stage = "TRANSLATING_MT"; banner = "Đang dịch…"; changed()
            val m0 = System.currentTimeMillis()
            val out = mt.translate(text, s, t)
            val mtMs = System.currentTimeMillis() - m0
            val turn = Turn(ids.incrementAndGet(), clock(), s, t, text, out ?: "", if (out == null) "error" else "ok",
                if (out == null) "Không dịch được câu này" else "", asrMs, mtMs, null, null)
            synchronized(history) { history.add(turn); if (history.size > 600) history.removeAt(0) }
            outcome = turn
            if (out == null) {
                stage = "IDLE"; banner = "Không dịch được câu này, mời nói lại."; changed(); return
            }
            if (autoPlay) {
                stage = "SYNTHESIZING_TTS"; changed()
                val s0 = System.currentTimeMillis()
                val clip = tts.synth(out, t)
                turn.ttsFirstMs = System.currentTimeMillis() - s0
                turn.totalMs = (asrMs ?: 0) + mtMs + turn.ttsFirstMs!!
                lastAudio = clip
                stage = "IDLE"; banner = "Đang đọc bản dịch."; changed()
                play(clip)
            } else {
                turn.totalMs = (asrMs ?: 0) + mtMs
            }
            stage = "IDLE"
            banner = if (contActive) "Đang nghe liên tục…" else "Xong. Bấm micro để nói câu tiếp."
            changed()
        } catch (e: Throwable) {
            Log.e(TAG, "pipeline", e)
            stage = "IDLE"; banner = "Lỗi: ${e.message}"; changed()
        }
        Log.i(TAG, "turn ${System.currentTimeMillis() - t0} ms")
    }

    // --- Học / Sức khỏe (the laptop's Python, PyBridge.kt) ----------------------------------
    // What the laptop's learn module gets from its desktop controller: a voice, a recogniser,
    // a microphone and a loudspeaker. Python calls these through PyHost.

    /** Called for each state change the Python side makes (learn: be().mark_dirty()). */
    fun notifyChanged() = changed()

    /** The snapshot fields Python owns once it is up: {practice, batch, guard} (mv_bridge.extra_state). */
    @Volatile var pyStateProvider: (() -> JSONObject?)? = null

    /** Who holds the pipeline on the Python side (Nạp WAV, Đoạn dài, Nói theo), "" if nobody:
     *  Từng câu and Hội thoại wait meanwhile, as on the laptop (ActivityGuard). */
    @Volatile var pyBusyProvider: (() -> String)? = null

    private fun refuseIfPythonBusy(): Boolean {
        val owner = try { pyBusyProvider?.invoke().orEmpty() } catch (_: Throwable) { "" }
        if (owner.isEmpty()) return false
        banner = "Đang bận ($owner). Đợi xong hoặc dừng việc đó trước."
        changed()
        return true
    }

    /** Other server-sent events (health: "ble" readings). */
    @Volatile var onEvent: ((String, String) -> Unit)? = null

    fun modelStatesJson(): String = synchronized(modelState) { JSONObject(modelState as Map<*, *>).toString() }

    /** MT for Python (Nạp WAV, Đoạn dài): {ok, text, mt_ms} or {ok: false, message}. */
    fun translateForPy(text: String, s: String, t: String): JSONObject {
        val f = CompletableFuture<Pair<String?, Long>>()
        work.execute {
            try {
                val t0 = System.currentTimeMillis()
                val out = mt.translate(text, s, t)
                f.complete(out to (System.currentTimeMillis() - t0))
            } catch (e: Throwable) {
                f.completeExceptionally(e)
            }
        }
        return try {
            val (out, ms) = f.get(180, TimeUnit.SECONDS)
            if (out == null) JSONObject().put("ok", false).put("message", "Không dịch được câu này.")
            else JSONObject().put("ok", true).put("text", out).put("mt_ms", ms)
        } catch (e: Exception) {
            JSONObject().put("ok", false).put("message", "Không dịch được: ${e.cause?.message ?: e.message}")
        }
    }

    /** "auto" for Nạp WAV: spoken language (Whisper tiny) within the pair, then that language's
     *  recogniser. {ok, text, asr_ms, detected_lang, lang} like the laptop worker's reply. */
    fun transcribeAuto(samples: FloatArray, a: String, b: String): JSONObject {
        val f = CompletableFuture<JSONObject>()
        work.execute {
            try {
                val t0 = System.currentTimeMillis()
                val spoken = asr.detect(samples.copyOf(minOf(samples.size, SR * 30)))
                val lang = if (spoken == a || spoken == b) spoken else a
                val text = asr.transcribe(lang, samples)
                val ms = System.currentTimeMillis() - t0
                f.complete(
                    if (text.isBlank()) JSONObject().put("ok", false).put("error_code", "empty_asr_transcript").put("asr_ms", ms).put("detected_lang", lang)
                    else JSONObject().put("ok", true).put("text", text.trim()).put("asr_ms", ms).put("detected_lang", lang).put("lang", lang),
                )
            } catch (e: Throwable) {
                f.completeExceptionally(e)
            }
        }
        return try {
            f.get(300, TimeUnit.SECONDS)
        } catch (e: Exception) {
            JSONObject().put("ok", false).put("error_code", "asr_error").put("error_message", "Không nhận dạng được: ${e.cause?.message ?: e.message}")
        }
    }

    /** Đoạn dài (vi, en): tokens and their start times for the sentence segmenter. */
    fun transcribeTimed(lang: String, samples: FloatArray): JSONObject {
        val f = CompletableFuture<Pair<Array<String>, FloatArray>>()
        work.execute {
            try { f.complete(asr.transcribeTimed(lang, samples)) } catch (e: Throwable) { f.completeExceptionally(e) }
        }
        return try {
            val (tokens, times) = f.get(120, TimeUnit.SECONDS)
            JSONObject().put("ok", true).put("tokens", JSONArray(tokens.toList())).put("timestamps", JSONArray(times.map { it.toDouble() }))
        } catch (e: Exception) {
            JSONObject().put("ok", false).put("tokens", JSONArray()).put("timestamps", JSONArray()).put("message", e.cause?.message ?: e.message)
        }
    }

    // Đoạn dài's microphone: a continuous 16 kHz stream (sounddevice.InputStream in Python).
    @Volatile private var streamActive = false
    private val streamQueue = LinkedBlockingQueue<FloatArray>()

    fun streamStart(block: Int): Boolean {
        synchronized(pracSamples) {
            if (recActive || contActive || pracActive || streamActive) return false
            streamActive = true
        }
        streamQueue.clear()
        player.stop()
        Thread({
            var rec: AudioRecord? = null
            try {
                rec = mic.open()
                val n = block.coerceIn(256, 8192)
                while (streamActive) {
                    val buf = FloatArray(n)
                    val got = rec.read(buf, 0, n, AudioRecord.READ_BLOCKING)
                    if (got > 0) streamQueue.offer(if (got == n) buf else buf.copyOf(got))
                }
            } catch (e: Throwable) {
                Log.e(TAG, "long-form mic", e)
            } finally {
                try { rec?.stop(); rec?.release() } catch (_: Exception) {}
                streamActive = false
            }
        }, "longform-mic").start()
        return true
    }

    /** The next block (null when none came within [timeoutMs]). */
    fun streamRead(timeoutMs: Int): FloatArray? = streamQueue.poll(timeoutMs.toLong(), TimeUnit.MILLISECONDS)

    fun streamStop() {
        streamActive = false
    }

    // Silero for Đoạn dài's segmenter: its own instance (the pipeline's VADs keep their state).
    private var probeVad: com.k2fsa.sherpa.onnx.Vad? = null

    @Synchronized
    fun vadProb(frame: FloatArray): Float {
        val v = probeVad ?: makeVad(models.vad, 0.5f, 30f).also { probeVad = it }
        return v.compute(frame)
    }

    @Synchronized
    fun vadReset() {
        probeVad?.reset()
    }

    /**
     * Read one text aloud at [rate] (0.75 = Học's slow sample) and return once it has been
     * heard, like the laptop's speak_phrase: {ok, first_audio_ms, audio_seconds} where
     * audio_seconds is the normal-speed length (pace feedback). Used by POST /api/learn/speak
     * (Học, and the Người Điếc screen's curated phrases).
     */
    private val normalSeconds = HashMap<String, Double>()

    fun speakBlocking(text: String, lang: String, rate: Float): JSONObject {
        fun fail(m: String) = JSONObject().put("ok", false).put("message", m)
        val t = text.trim()
        if (lang !in NAMES.keys) return fail("Chưa có giọng đọc cho ngôn ngữ này.")
        if (t.isEmpty()) return fail("Không có câu để đọc.")
        if (recActive || stage != "IDLE") return fail("Máy đang bận dịch câu khác, thử lại sau giây lát.")
        val first = CompletableFuture<Pair<Long, Double>>()
        val done = CompletableFuture<Unit>()
        work.execute {
            try {
                val s0 = System.currentTimeMillis()
                val clip = tts.synth(t, lang, rate.coerceIn(0.5f, 1.5f))
                val played = clip.first.size.toDouble() / clip.second
                // The normal-speed length is the learner's pace reference: measured when it was
                // spoken at rate 1, estimated from the slow sample otherwise.
                val key = "$lang\u0000$t"
                val seconds = if (rate == 1.0f) played.also { synchronized(normalSeconds) { if (normalSeconds.size > 600) normalSeconds.clear(); normalSeconds[key] = it } }
                    else synchronized(normalSeconds) { normalSeconds[key] } ?: (played * rate)
                first.complete((System.currentTimeMillis() - s0) to seconds)
                play(clip)
                done.complete(Unit)
            } catch (e: Throwable) {
                Log.e(TAG, "speak", e)
                first.completeExceptionally(e)
                done.completeExceptionally(e)
            }
        }
        return try {
            val (ms, seconds) = first.get(90, TimeUnit.SECONDS)
            try { done.get(120, TimeUnit.SECONDS) } catch (_: Exception) {}
            JSONObject().put("ok", true).put("first_audio_ms", ms).put("audio_seconds", seconds)
        } catch (e: Exception) {
            fail("Không đọc được câu này: ${e.cause?.message ?: e.message}")
        }
    }

    /** The laptop client's transcribe_audio for one recording in a fixed language:
     *  {ok, text, asr_ms} or {ok: false, error_code, error_message}. Runs on the model thread. */
    fun transcribePcm(lang: String, samples: FloatArray): JSONObject {
        if (lang !in NAMES.keys) {
            return JSONObject().put("ok", false).put("error_code", "bad_lang").put("error_message", "Chưa nhận dạng được tiếng này.")
        }
        val f = CompletableFuture<Pair<String, Long>>()
        work.execute {
            try {
                val t0 = System.currentTimeMillis()
                val text = asr.transcribe(lang, samples)
                f.complete(text to (System.currentTimeMillis() - t0))
            } catch (e: Throwable) {
                Log.e(TAG, "practice asr", e)
                f.completeExceptionally(e)
            }
        }
        return try {
            val (text, ms) = f.get(120, TimeUnit.SECONDS)
            if (text.isBlank()) JSONObject().put("ok", false).put("error_code", "empty_asr_transcript").put("asr_ms", ms)
            else JSONObject().put("ok", true).put("text", text.trim()).put("asr_ms", ms)
        } catch (e: Exception) {
            JSONObject().put("ok", false).put("error_code", "asr_error").put("error_message", "Không nhận dạng được câu vừa nói: ${e.cause?.message ?: e.message}")
        }
    }

    // "Nói theo": one attempt from the microphone, ended by the VAD after the learner stops.
    @Volatile var practiceLevel = 0f
    @Volatile private var pracActive = false
    @Volatile private var pracDone = false
    private val pracSamples = ArrayList<FloatArray>()
    private var pracThread: Thread? = null

    fun practiceStart(maxSeconds: Float): Boolean {
        synchronized(pracSamples) {
            if (recActive || contActive || pracActive) return false
            pracActive = true
            pracDone = false
            pracSamples.clear()
        }
        practiceLevel = 0f
        player.stop()
        pracThread = Thread({
            val vad = makeVad(models.vad, 0.8f, 15f)
            var heard = false
            var rec: AudioRecord? = null
            val t0 = System.currentTimeMillis()
            var lastMeter = 0L
            try {
                rec = mic.open()
                val buf = FloatArray(512)
                while (pracActive && !pracDone) {
                    val n = rec.read(buf, 0, buf.size, AudioRecord.READ_BLOCKING)
                    if (n <= 0) continue
                    val chunk = buf.copyOf(n)
                    synchronized(pracSamples) { pracSamples.add(chunk) }
                    practiceLevel = minOf(1f, Mic.rms(buf, n) * 18f)
                    vad.acceptWaveform(chunk)
                    if (vad.isSpeechDetected()) heard = true
                    val now = System.currentTimeMillis()
                    if ((heard && !vad.isSpeechDetected() && !vad.empty()) || now - t0 > (maxSeconds * 1000).toLong()) pracDone = true
                    if (now - lastMeter > 80) {
                        lastMeter = now
                        onMeter?.invoke(JSONObject().put("active", false).put("elapsed_s", 0.0).put("level", 0.0).put("practice_level", practiceLevel.toDouble()))
                    }
                }
            } catch (e: Throwable) {
                Log.e(TAG, "practice mic", e)
            } finally {
                try { rec?.stop(); rec?.release() } catch (_: Exception) {}
                vad.release()
                pracDone = true
                practiceLevel = 0f
                onMeter?.invoke(JSONObject().put("active", false).put("elapsed_s", 0.0).put("level", 0.0).put("practice_level", 0.0))
            }
        }, "practice-mic").apply { start() }
        return true
    }

    fun practiceDone(): Boolean = pracDone

    /** Stops the attempt (if the VAD has not) and returns its samples (16 kHz mono). */
    fun practiceStop(): FloatArray {
        pracActive = false
        try { pracThread?.join(1500) } catch (_: InterruptedException) {}
        pracThread = null
        val chunks = synchronized(pracSamples) { pracSamples.toList().also { pracSamples.clear() } }
        val out = FloatArray(chunks.sumOf { it.size })
        var o = 0
        for (c in chunks) { c.copyInto(out, o); o += c.size }
        return out
    }

    // The learner's last attempt played back (sounddevice.play / wait / stop in Python).
    @Volatile private var pcmThread: Thread? = null

    fun playPcm(samples: FloatArray, rate: Int) {
        player.stop()
        pcmThread = Thread({ play(samples to rate) }, "attempt-playback").apply { start() }
    }

    fun playWait() {
        try { pcmThread?.join() } catch (_: InterruptedException) {}
    }

    private fun play(clip: Pair<FloatArray, Int>) {
        speaking = true; changed()
        try { player.play(clip.first, clip.second) } finally { speaking = false; changed() }
    }

    // --- Hội thoại: continuous listening ------------------------------------------------------
    private val segQueue = LinkedBlockingQueue<FloatArray>()

    fun startConversation() {
        if (contActive || refuseIfPythonBusy()) return
        recActive = false
        contActive = true
        contStarted = System.currentTimeMillis() / 1000.0
        convRun = JSONObject().put("after", ids.get()).put("started", contStarted).put("stopped", JSONObject.NULL)
        banner = "Đang nghe liên tục: cứ nói tự nhiên, từng câu sẽ được dịch và đọc."
        changed()
        Thread { listenLoop() }.start()
        Thread { segmentWorker() }.start()
    }

    fun stopConversation() {
        if (!contActive) return
        contActive = false
        convRun?.put("stopped", System.currentTimeMillis() / 1000.0)
        synchronized(segments) { segments.clear() }
        banner = "Đã dừng nghe."
        changed()
    }

    private fun listenLoop() {
        var rec: AudioRecord? = null
        val vad = makeVad(models.vad, 0.6f, 15f)
        try {
            rec = mic.open()
            val buf = FloatArray(512)
            var wasSpeech = false
            var lastMeter = 0L
            while (contActive) {
                val n = rec.read(buf, 0, buf.size, AudioRecord.READ_BLOCKING)
                if (n <= 0) continue
                // half-duplex: never listen to our own loudspeaker
                if (speaking || player.playing) { vad.reset(); continue }
                val chunk = buf.copyOf(n)
                level = Mic.rms(buf, n)
                vad.acceptWaveform(chunk)
                val speech = vad.isSpeechDetected()
                if (speech != wasSpeech) {
                    wasSpeech = speech
                    synchronized(segments) {
                        segments.removeAll { it.first == "speaking" }
                        if (speech) segments.add("speaking" to "")
                    }
                    changed()
                }
                while (!vad.empty()) {
                    val seg = vad.front().samples
                    vad.pop()
                    if (seg.size >= SR / 3) {
                        synchronized(segments) { segments.add("queued" to "") }
                        segQueue.put(seg)
                        changed()
                    }
                }
                val now = System.currentTimeMillis()
                if (now - lastMeter > 120) {
                    lastMeter = now
                    onMeter?.invoke(JSONObject().put("active", false).put("elapsed_s", 0).put("level", level.toDouble()))
                }
            }
        } catch (e: Throwable) {
            Log.e(TAG, "listen", e)
            banner = "Không mở được micro."
            contActive = false
            changed()
        } finally {
            try { rec?.stop(); rec?.release() } catch (_: Exception) {}
            vad.release()
            level = 0f
        }
    }

    private fun segmentWorker() {
        while (contActive || segQueue.isNotEmpty()) {
            val seg = segQueue.poll(300, java.util.concurrent.TimeUnit.MILLISECONDS) ?: continue
            if (!contActive) break
            try {
                setFirstQueued("transcribing", "")
                val lang = try { asr.detect(seg) } catch (e: Throwable) { "vi" }
                val s = if (lang == other) other else "vi"
                val t = if (s == "vi") other else "vi"
                val a0 = System.currentTimeMillis()
                val text = asr.transcribe(s, seg)
                val asrMs = System.currentTimeMillis() - a0
                if (text.isBlank()) { dropFirst(); continue }
                setFirstQueued("translating", text)
                direction = "${s}_to_$t"
                val m0 = System.currentTimeMillis()
                val out = mt.translate(text, s, t)
                val mtMs = System.currentTimeMillis() - m0
                val turn = Turn(ids.incrementAndGet(), clock(), s, t, text, out ?: "", if (out == null) "error" else "ok",
                    if (out == null) "Không dịch được câu này" else "", asrMs, mtMs, null, null)
                dropFirst()
                synchronized(history) { history.add(turn); if (history.size > 600) history.removeAt(0) }
                outcome = turn
                changed()
                if (out != null && autoPlay) {
                    val s0 = System.currentTimeMillis()
                    val clip = tts.synth(out, t)
                    turn.ttsFirstMs = System.currentTimeMillis() - s0
                    turn.totalMs = asrMs + mtMs + turn.ttsFirstMs!!
                    lastAudio = clip
                    play(clip)
                } else {
                    turn.totalMs = asrMs + mtMs
                    changed()
                }
            } catch (e: Throwable) {
                Log.e(TAG, "segment", e)
                dropFirst()
            }
        }
    }

    private fun setFirstQueued(phase: String, text: String) {
        synchronized(segments) {
            val i = segments.indexOfFirst { it.first != "speaking" }
            if (i >= 0) segments[i] = phase to text
        }
        changed()
    }

    private fun dropFirst() {
        synchronized(segments) {
            val i = segments.indexOfFirst { it.first != "speaking" }
            if (i >= 0) segments.removeAt(i)
        }
        changed()
    }

    // --- system page (Settings › Hệ thống) -----------------------------------------------------
    private val soc: String
        get() = if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL.ifBlank { Build.HARDWARE } else Build.HARDWARE

    fun system(): JSONObject {
        val totals = synchronized(history) { history.mapNotNull { it.totalMs } }.sorted()
        fun stat(v: List<Long>): Any = if (v.isEmpty()) JSONObject.NULL else JSONObject()
            .put("p50", v[v.size / 2]).put("p95", v[minOf(v.size - 1, (v.size * 95) / 100)]).put("max", v.last()).put("n", v.size)
        val rt = Runtime.getRuntime()
        val modelList = JSONArray()
        for ((id, name, file) in listOf(
            Triple("asr", "ASR (gipformer, Parakeet, SenseVoice)", models.asrEn),
            Triple("hy_mt", "HY-MT1.5 1.8B Q4_K_M", models.mt),
            Triple("tts", "Supertonic 3 / MeloTTS", models.ttsSupertonic),
        )) {
            modelList.put(JSONObject().put("id", id).put("name", name).put("short", name).put("state", modelState[id] ?: "NOT_LOADED")
                .put("exists", file.exists()).put("size_mb", models.sizeMb(file)).put("dtype", "int8 / q4").put("device", "CPU")
                .put("sha", "").put("verified", false))
        }
        return JSONObject()
            .put("fake", false).put("app_version", "Android 0.1.0")
            .put("release_banner", "Bản thử nghiệm trên máy tính bảng. Không thay thế phiên dịch viên hay đánh giá lâm sàng.")
            .put("hardware", "${Build.MANUFACTURER} ${Build.MODEL} · $soc")
            .put("manifest_verifying", false).put("models", modelList)
            .put("model_states", JSONObject(modelState as Map<*, *>))
            .put("tiers", JSONArray().put(JSONObject().put("id", "hy_mt").put("label", "HY-MT1.5 1.8B (máy tính bảng)")))
            .put("settings", JSONObject().put("auto_play", autoPlay).put("voice", voice).put("model_tier", "hy_mt")
                .put("safety_gate", "advisory").put("numbers_as_words", false))
            .put("offline", JSONObject().put("bind", "127.0.0.1:8765").put("hf_hub_offline", true)
                .put("transformers_offline", true).put("external_assets", false))
            .put("latency", JSONObject().put("total", stat(totals)).put("tts_first", JSONObject.NULL).put("asr", JSONObject.NULL)
                .put("mt", JSONObject.NULL).put("under_2s", totals.count { it < 2000 }).put("simulated", false))
            .put("host", JSONObject().put("platform", "Android ${Build.VERSION.RELEASE}").put("cpu_count", rt.availableProcessors())
                .put("processor", soc).put("server_rss_mb", (rt.totalMemory() - rt.freeMemory()) / (1024 * 1024)))
            .put("worker_log_tail", JSONArray()).put("audit", JSONArray())
            .put("uptime_s", (System.currentTimeMillis() - startedAt) / 1000).put("turn_log_dir", "(không ghi)")
    }

    fun settings(body: JSONObject) {
        if (body.has("auto_play")) autoPlay = body.optBoolean("auto_play", autoPlay)
        if (body.has("voice")) voice = body.optString("voice", voice)
        // "Âm báo cảnh báo cấp cứu": the web plays the beep itself; the server keeps the choice
        // (it used to answer false whatever was set, so the switch jumped back off).
        if (body.has("alert_sound")) alertSound = body.optBoolean("alert_sound", alertSound)
        if (body.has("pair")) choosePair(body.optString("pair"))
        if (body.has("auto_play") || body.has("voice") || body.has("alert_sound")) saveSettings()
        changed()
    }

    // The user's choices survive a restart, like the laptop's settings file.
    private val settingsFile = File(models.root.parentFile, "settings.json")

    private fun saveSettings() {
        try {
            settingsFile.writeText(JSONObject().put("auto_play", autoPlay).put("voice", voice).put("alert_sound", alertSound).toString())
        } catch (e: Exception) {
            Log.w(TAG, "settings not saved", e)
        }
    }

    private fun loadSettings() {
        try {
            if (!settingsFile.isFile) return
            val o = JSONObject(settingsFile.readText())
            autoPlay = o.optBoolean("auto_play", autoPlay)
            voice = o.optString("voice", voice)
            alertSound = o.optBoolean("alert_sound", alertSound)
        } catch (e: Exception) {
            Log.w(TAG, "settings not read", e)
        }
    }

    init {
        loadSettings()
    }

    companion object {
        private val NAMES = mapOf("vi" to "Việt", "en" to "Anh", "zh" to "Trung", "ko" to "Hàn")
        fun name(c: String) = NAMES[c] ?: c
        private fun clock(): String = SimpleDateFormat("HH:mm:ss", Locale.US).format(Date())
    }
}
