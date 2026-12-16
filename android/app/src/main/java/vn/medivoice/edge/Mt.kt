package vn.medivoice.edge

import java.io.File

/**
 * HY-MT1.5-1.8B through llama.cpp (libmvmt.so). Prompts and output cleaning are the laptop's
 * (src/pipeline/pairs/mt.py: hy_prompt, clean_llm_output); the chat template is the one stored
 * in the GGUF (tokenizer.chat_template), rendered here for a single user message.
 */
class Mt(private val model: File, private val threads: Int) {
    private external fun nativeLoad(path: String, threads: Int, nctx: Int): Boolean
    private external fun nativeGenerate(prompt: String, maxTokens: Int): String?
    private external fun nativeFree()

    @Volatile var ready = false
        private set

    @Synchronized
    fun load(): Boolean {
        if (!ready) ready = nativeLoad(model.absolutePath, threads, 1024)
        return ready
    }

    fun close() {
        nativeFree()
        ready = false
    }

    /** Translation, or null when the model refused (cut at max tokens) or failed. */
    fun translate(text: String, src: String, tgt: String): String? {
        if (!load()) return null
        val prompt = BOS + USER + hyPrompt(text, src, tgt) + ASSISTANT
        val raw = nativeGenerate(prompt, 256) ?: return null
        return clean(raw).ifBlank { null }
    }

    companion object {
        init {
            System.loadLibrary("mvmt")
        }

        private const val BOS = "<｜hy_begin▁of▁sentence｜>"
        private const val USER = "<｜hy_User｜>"
        private const val ASSISTANT = "<｜hy_Assistant｜>"

        private val NAMES_ZH = mapOf("zh" to "中文", "vi" to "越南语", "ko" to "韩语", "en" to "英语")
        private val NAMES_EN = mapOf("zh" to "Chinese", "vi" to "Vietnamese", "ko" to "Korean", "en" to "English")

        fun hyPrompt(text: String, src: String, tgt: String): String =
            if (src == "zh" || tgt == "zh") {
                "将以下文本翻译为${NAMES_ZH[tgt]}，注意只需要输出翻译后的结果，不要额外解释：\n\n$text"
            } else {
                "Translate the following segment into ${NAMES_EN[tgt]}, without additional explanation.\n\n$text"
            }

        private val THINK = Regex("<think>.*?</think>", RegexOption.DOT_MATCHES_ALL)
        private val TARGET = Regex("^<target>(.*)</target>$", RegexOption.DOT_MATCHES_ALL)
        private val QUOTES = mapOf('"' to '"', '\'' to '\'', '“' to '”', '「' to '」')

        fun clean(raw: String): String {
            var t = THINK.replace(raw, "").trim()
            TARGET.matchEntire(t)?.let { t = it.groupValues[1].trim() }
            if (t.length >= 2 && QUOTES[t.first()] == t.last()) t = t.substring(1, t.length - 1).trim()
            return t.split("\n\n").first().trim()
        }
    }
}
