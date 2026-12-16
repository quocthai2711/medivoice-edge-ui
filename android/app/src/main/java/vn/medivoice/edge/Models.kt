package vn.medivoice.edge

import java.io.File

/**
 * Model files on the tablet. They are too large for the APK (≈2.4 GB) and are copied once into
 * the app's own folder:  /sdcard/Android/data/vn.medivoice.edge/files/models/  (adb push, see
 * android/README.md). The layout mirrors the laptop's models/ folder.
 */
class Models(val root: File) {
    private fun f(rel: String) = File(root, rel)

    val vad = f("vad/silero_vad.onnx")
    val asrVi = f("asr/gipformer-65m-rnnt-int8")          // VI: gipformer 65M RNN-T int8 (same as laptop)
    val asrEn = f("asr/parakeet-tdt-0.6b-v2-int8")        // EN: Parakeet TDT 0.6B v2 int8
    val asrSense = f("asr/sense-voice-int8")              // ZH / KO: SenseVoice small int8
    val lid = f("lid/whisper-tiny")                       // language ID for Hội thoại
    val mt = f("mt/HY-MT1.5-1.8B-Q4_K_M.gguf")             // all pairs on the tablet
    val ttsSupertonic = f("tts/supertonic-3")             // vi, en, ko voices
    val ttsMelo = f("tts/vits-melo-tts-zh_en")            // zh voice
    val ttsPiperZh = f("tts/vits-piper-zh_CN-xiao_ya")    // zh: short words (optional; MeloTTS mutes them)

    private val required: List<File>
        get() = listOf(
            vad,
            File(asrVi, "encoder.int8.onnx"), File(asrVi, "decoder.onnx"), File(asrVi, "joiner.int8.onnx"), File(asrVi, "tokens.txt"),
            File(asrEn, "encoder.int8.onnx"), File(asrEn, "decoder.int8.onnx"), File(asrEn, "joiner.int8.onnx"), File(asrEn, "tokens.txt"),
            File(asrSense, "model.int8.onnx"), File(asrSense, "tokens.txt"),
            File(lid, "tiny-encoder.int8.onnx"), File(lid, "tiny-decoder.int8.onnx"),
            mt,
            File(ttsSupertonic, "voice.bin"), File(ttsSupertonic, "tts.json"),
            File(ttsMelo, "model.onnx"), File(ttsMelo, "lexicon.txt"),
        )

    fun missing(): List<String> = required.filter { !it.isFile }.map { it.relativeTo(root).path.replace('\\', '/') }

    fun sizeMb(file: File): Long = if (file.isDirectory) {
        (file.walkTopDown().filter { it.isFile }.sumOf { it.length() }) / (1024 * 1024)
    } else file.length() / (1024 * 1024)
}
