package vn.medivoice.edge

import org.json.JSONArray
import org.json.JSONObject
import org.json.JSONTokener
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID

/**
 * The sign-language screen's routes (/api/sign/...): a port of the laptop's
 * src/web/sign_routes.py, same paths, replies and checks.
 *
 * Recognition runs in the WebView (MediaPipe hand + pose landmarks, then the trained ONNX
 * recogniser in ONNX Runtime Web). This side only serves their runtime and models from the
 * tablet's models folder (mediapipe/, ort/, sign/: copied by android/push_models.ps1, the same
 * files as the laptop's models/), and keeps the sign examples taught on this tablet, one JSON
 * file per sign language, in app-private storage (they describe a person's body movement).
 */
class SignApi(private val models: File, private val store: File) {

    sealed class Out {
        class Json(val status: Int, val body: Any, val headers: Map<String, String> = emptyMap()) : Out()
        class Asset(val file: File, val mime: String) : Out()
    }

    private class Bad(message: String) : Exception(message)

    companion object {
        private const val OCTET = "application/octet-stream"
        private const val JS = "text/javascript; charset=utf-8"
        private const val WASM = "application/wasm"
        // as src/web/sign_routes.py: only the simple sets (scripts/sign/basic) since 16/12/2026
        val MODEL_PACKS = listOf("vsl_basic", "asl_basic")

        /** Served names -> (path under the models folder, media type). Nothing else is reachable. */
        val ASSETS: Map<String, Pair<String, String>> = LinkedHashMap<String, Pair<String, String>>().apply {
            put("hand_landmarker.task", "mediapipe/hand_landmarker.task" to OCTET)
            put("pose_landmarker_lite.task", "mediapipe/pose_landmarker_lite.task" to OCTET)
            put("wasm/vision_wasm_internal.js", "mediapipe/wasm/vision_wasm_internal.js" to JS)
            put("wasm/vision_wasm_internal.wasm", "mediapipe/wasm/vision_wasm_internal.wasm" to WASM)
            put("ort/ort-wasm-simd-threaded.wasm", "ort/ort-wasm-simd-threaded.wasm" to WASM)
            put("ort/ort-wasm-simd-threaded.mjs", "ort/ort-wasm-simd-threaded.mjs" to JS)
            for (p in MODEL_PACKS) {
                put("model/$p.onnx", "sign/$p.onnx" to OCTET)
                put("model/$p.json", "sign/$p.json" to "application/json")
            }
        }
        val REQUIRED = listOf("hand_landmarker.task", "wasm/vision_wasm_internal.js", "wasm/vision_wasm_internal.wasm")

        private val PACK_RE = Regex("^[a-z][a-z0-9_-]{1,23}$")
        private val CONCEPT_RE = Regex("^[A-Za-z0-9_.:-]{1,64}$")
        private val ID_RE = Regex("^[A-Za-z0-9_-]{6,40}$")
        private const val MAX_TEMPLATES_PER_PACK = 6000
        private const val MAX_FRAMES = 160
        private const val MAX_HANDS = 2
        private const val HAND_POINTS = 21
        private const val MAX_POSE_POINTS = 33
        private val KINDS = setOf("sign", "letter", "number")
        private val SOURCES = setOf("record", "correction", "import", "synthetic")
    }

    private val lock = Any()

    /** [sub] is the path after /api/sign/; [body] the raw request body (POST). */
    fun handle(method: String, sub: String, body: () -> String): Out = try {
        when {
            sub == "status" && method == "GET" -> Out.Json(200, status())
            sub.startsWith("assets/") && method == "GET" -> asset(sub.removePrefix("assets/"))
            sub.startsWith("templates/") -> templates(method, sub.removePrefix("templates/").split('/'), body)
            else -> error(404, "Không có đường dẫn này.")
        }
    } catch (e: Bad) {
        error(400, e.message ?: "Yêu cầu không hợp lệ.")
    }

    private fun error(status: Int, message: String) =
        Out.Json(status, JSONObject().put("ok", false).put("detail", message).put("message", message))

    // --- assets -----------------------------------------------------------------------------
    private fun status(): JSONObject {
        val present = ASSETS.mapValues { (_, v) -> File(models, v.first).isFile }
        val missing = REQUIRED.filter { present[it] != true }
        return JSONObject()
            .put("ok", missing.isEmpty())
            .put("assets", JSONObject(present as Map<*, *>))
            .put("missing", JSONArray(missing))
            .put("pose", present["pose_landmarker_lite.task"] == true)
            .put("models", JSONArray(MODEL_PACKS.filter { present["model/$it.onnx"] == true && present["model/$it.json"] == true }))
            .put("packs", synchronized(lock) { JSONObject(packs() as Map<*, *>) })
            .put("fake", false)
            .put("message", if (missing.isEmpty()) "" else
                "Thiếu model MediaPipe trên máy tính bảng (${missing.joinToString(", ")}). " +
                    "Trên laptop chạy android\\push_models.ps1 rồi mở lại app.")
    }

    private fun asset(name: String): Out {
        val entry = ASSETS[name] ?: return error(404, "Không có tệp này.")
        val f = File(models, entry.first)
        if (!f.isFile) return error(404, "Thiếu ${entry.first} trong thư mục model của máy tính bảng.")
        return Out.Asset(f, entry.second)
    }

    // --- taught examples --------------------------------------------------------------------
    private fun templates(method: String, seg: List<String>, body: () -> String): Out {
        val pack = seg[0]
        if (!PACK_RE.matches(pack)) return error(400, "Mã ngôn ngữ kí hiệu không hợp lệ.")
        return when {
            seg.size == 1 && method == "GET" -> Out.Json(200, JSONObject().put("pack", pack).put("templates", JSONArray(synchronized(lock) { load(pack) })))
            seg.size == 1 && method == "POST" -> add(pack, parse(body()))
            seg.size == 2 && seg[1] == "clear" && method == "POST" -> clear(pack, parse(body()))
            seg.size == 2 && seg[1] == "import" && method == "POST" -> import(pack, parse(body()))
            seg.size == 2 && seg[1] == "export" && method == "GET" -> export(pack)
            seg.size == 2 && method == "DELETE" -> delete(pack, seg[1])
            else -> error(404, "Không có đường dẫn này.")
        }
    }

    private fun parse(raw: String): Any? {
        if (raw.isBlank()) return JSONObject()
        return try {
            JSONTokener(raw).nextValue()
        } catch (_: Exception) {
            throw Bad("Nội dung gửi lên không phải JSON.")
        }
    }

    private fun add(pack: String, body: Any?): Out {
        val raw: Any? = if (body is JSONObject && body.has("templates")) body.opt("templates")
        else JSONArray().put(if (body is JSONObject) body.opt("template") ?: JSONObject.NULL else JSONObject.NULL)
        if (raw !is JSONArray || raw.length() == 0) return error(400, "Không có mẫu để lưu.")
        val clean = (0 until minOf(raw.length(), 200)).map { cleanTemplate(raw.opt(it)) }
        synchronized(lock) {
            val items = load(pack)
            val have = items.map { it.optString("id") }.toMutableSet()
            for (t in clean) {
                while (t.optString("id") in have) t.put("id", newId())
                have.add(t.optString("id"))
            }
            if (items.size + clean.size > MAX_TEMPLATES_PER_PACK) {
                return error(409, "Đã đủ $MAX_TEMPLATES_PER_PACK mẫu cho ngôn ngữ này; xoá bớt trước.")
            }
            items.addAll(clean)
            save(pack, items)
            return Out.Json(200, JSONObject().put("ok", true).put("ids", JSONArray(clean.map { it.optString("id") })).put("count", items.size))
        }
    }

    private fun delete(pack: String, tid: String): Out {
        synchronized(lock) {
            val items = load(pack)
            val keep = items.filter { it.optString("id") != tid }
            if (keep.size == items.size) return error(404, "Không tìm thấy mẫu này.")
            save(pack, keep)
            return Out.Json(200, JSONObject().put("ok", true).put("count", keep.size))
        }
    }

    /** {concept?}: drop every example of one sign, or of the whole pack. */
    private fun clear(pack: String, body: Any?): Out {
        val concept = if (body is JSONObject && body.has("concept")) body.opt("concept")?.toString().orEmpty() else ""
        synchronized(lock) {
            val items = load(pack)
            val keep = items.filter { concept.isNotEmpty() && it.optString("concept") != concept }
            save(pack, keep)
            return Out.Json(200, JSONObject().put("ok", true).put("removed", items.size - keep.size).put("count", keep.size))
        }
    }

    /** {templates: [...], replace?: bool} or a whole exported file. */
    private fun import(pack: String, body: Any?): Out {
        val raw = if (body is JSONObject) body.opt("templates") else body
        if (raw !is JSONArray) return error(400, "File không có danh sách mẫu (templates).")
        if (raw.length() > MAX_TEMPLATES_PER_PACK) return error(400, "Tối đa $MAX_TEMPLATES_PER_PACK mẫu mỗi lần nhập.")
        val clean = ArrayList<JSONObject>()
        var bad = 0
        for (i in 0 until raw.length()) {
            try {
                clean.add(cleanTemplate(raw.opt(i)))
            } catch (_: Bad) {
                bad++
            }
        }
        val replace = body is JSONObject && truthy(body.opt("replace"))
        synchronized(lock) {
            val items = if (replace) ArrayList() else load(pack)
            val have = items.map { it.optString("id") }.toMutableSet()
            var added = 0
            for (t in clean) {
                if (t.optString("id") in have) continue // the same example imported twice
                if (items.size >= MAX_TEMPLATES_PER_PACK) break
                items.add(t)
                have.add(t.optString("id"))
                added++
            }
            save(pack, items)
            return Out.Json(200, JSONObject().put("ok", true).put("added", added).put("skipped_invalid", bad).put("count", items.size))
        }
    }

    private fun export(pack: String): Out {
        val items = synchronized(lock) { load(pack) }
        val stamp = SimpleDateFormat("yyyyMMdd-HHmm", Locale.US).format(Date())
        return Out.Json(
            200,
            fileBody(pack, items),
            mapOf("Content-Disposition" to "attachment; filename=\"mau_ki_hieu_${pack}_$stamp.json\""),
        )
    }

    // --- storage (callers hold [lock]) --------------------------------------------------------
    private fun path(pack: String) = File(store, "$pack.json")

    private fun fileBody(pack: String, items: List<JSONObject>) = JSONObject()
        .put("format", "medivoice-sign-templates").put("version", 1).put("pack", pack).put("templates", JSONArray(items))

    private fun load(pack: String): MutableList<JSONObject> {
        val p = path(pack)
        if (!p.isFile) return ArrayList()
        val data = try {
            JSONTokener(p.readText(Charsets.UTF_8)).nextValue()
        } catch (_: Exception) {
            // A damaged file is kept aside, never silently overwritten.
            p.renameTo(File(store, "$pack.damaged-${System.currentTimeMillis() / 1000}.json"))
            return ArrayList()
        }
        val items = (data as? JSONObject)?.optJSONArray("templates") ?: return ArrayList()
        return (0 until items.length()).mapNotNull { items.opt(it) as? JSONObject }.toMutableList()
    }

    /** One JSON file per pack, rewritten atomically. */
    private fun save(pack: String, items: List<JSONObject>) {
        store.mkdirs()
        val tmp = File(store, "$pack.tmp")
        tmp.writeText(fileBody(pack, items).toString(), Charsets.UTF_8)
        if (!tmp.renameTo(path(pack))) throw IllegalStateException("Không lưu được mẫu kí hiệu.")
    }

    private fun packs(): Map<String, Int> {
        val files = store.listFiles { f -> f.isFile && f.name.endsWith(".json") } ?: return emptyMap()
        return files.map { it.name.removeSuffix(".json") }.filter { PACK_RE.matches(it) }.sorted()
            .associateWith { load(it).size }
    }

    // --- validation (clean_template) ----------------------------------------------------------
    private fun newId() = UUID.randomUUID().toString().replace("-", "").take(16)

    private fun truthy(v: Any?): Boolean = when (v) {
        null, JSONObject.NULL -> false
        is Boolean -> v
        is Number -> v.toDouble() != 0.0
        is String -> v.isNotEmpty()
        is JSONArray -> v.length() > 0
        is JSONObject -> v.length() > 0
        else -> true
    }

    private fun num(v: Any?): Double {
        if (v !is Number) throw Bad("toạ độ không hợp lệ")
        val d = v.toDouble()
        if (!d.isFinite()) throw Bad("toạ độ không hợp lệ")
        return Math.round(d * 1e5) / 1e5
    }

    private fun points(raw: Any?, nMax: Int, dims: Set<Int>): JSONArray {
        if (raw !is JSONArray || raw.length() == 0 || raw.length() > nMax) throw Bad("danh sách điểm không hợp lệ")
        val out = JSONArray()
        for (i in 0 until raw.length()) {
            val pt = raw.opt(i)
            if (pt !is JSONArray || pt.length() !in dims) throw Bad("điểm không hợp lệ")
            out.put(JSONArray().apply { for (j in 0 until pt.length()) put(num(pt.opt(j))) })
        }
        return out
    }

    private fun JSONObject.getOr(key: String, fallback: Any): Any? = if (has(key)) opt(key) else fallback

    /** Validate one example and keep only known fields (throws [Bad] in Vietnamese). */
    private fun cleanTemplate(raw: Any?): JSONObject {
        if (raw !is JSONObject) throw Bad("Mẫu kí hiệu phải là một đối tượng JSON.")
        val concept = raw.getOr("concept", "").toString()
        if (!CONCEPT_RE.matches(concept)) throw Bad("Mẫu thiếu mã kí hiệu (concept) hợp lệ.")
        val kind = raw.getOr("kind", "sign").toString()
        if (kind !in KINDS) throw Bad("Loại mẫu '$kind' không hợp lệ.")
        val framesRaw = raw.opt("frames")
        if (framesRaw !is JSONArray || framesRaw.length() == 0 || framesRaw.length() > MAX_FRAMES) {
            throw Bad("Mẫu cần 1–$MAX_FRAMES khung hình.")
        }
        val frames = JSONArray()
        try {
            for (i in 0 until framesRaw.length()) {
                val f = framesRaw.opt(i) as? JSONObject ?: throw Bad("khung hình không hợp lệ")
                val handsRaw = f.opt("hands").let { if (truthy(it)) it else JSONArray() }
                if (handsRaw !is JSONArray || handsRaw.length() > MAX_HANDS) throw Bad("số bàn tay không hợp lệ")
                val hands = JSONArray()
                for (j in 0 until handsRaw.length()) {
                    val h = handsRaw.opt(j) as? JSONObject ?: throw Bad("bàn tay không hợp lệ")
                    val side = h.opt("side")
                    if (side != "L" && side != "R") throw Bad("bàn tay không hợp lệ")
                    val lm = points(h.opt("lm"), HAND_POINTS, setOf(3))
                    if (lm.length() != HAND_POINTS) throw Bad("bàn tay cần đủ 21 điểm")
                    hands.put(JSONObject().put("side", side).put("score", num(h.getOr("score", 1.0))).put("lm", lm))
                }
                val pose = f.opt("pose")
                val w = num(f.getOr("w", 640)).toInt()
                val h = num(f.getOr("h", 480)).toInt()
                if (w <= 0 || h <= 0) throw Bad("kích thước khung không hợp lệ")
                frames.put(
                    JSONObject().put("t", num(f.getOr("t", 0))).put("w", w).put("h", h).put("hands", hands)
                        .put("pose", if (truthy(pose)) points(pose, MAX_POSE_POINTS, setOf(2, 3)) else JSONObject.NULL),
                )
            }
        } catch (e: Bad) {
            throw Bad("Mẫu kí hiệu hỏng: ${e.message}.")
        }
        val src = raw.getOr("source", "record").toString()
        val tid = raw.opt("id").let { if (truthy(it)) it?.toString().orEmpty() else "" }
        return JSONObject()
            .put("id", if (ID_RE.matches(tid)) tid else newId())
            .put("concept", concept)
            .put("kind", kind)
            .put("dominant", if (raw.opt("dominant") == "L") "L" else "R")
            .put("source", if (src in SOURCES) src else "record")
            .put("signer", raw.getOr("signer", "").toString().take(40))
            .put("created", num(raw.getOr("created", System.currentTimeMillis().toDouble())))
            .put("frames", frames)
    }
}
