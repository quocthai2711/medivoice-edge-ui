package vn.medivoice.edge

import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.GenerationConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineSenseVoiceModelConfig
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig
import com.k2fsa.sherpa.onnx.OfflineTts
import com.k2fsa.sherpa.onnx.OfflineTtsConfig
import com.k2fsa.sherpa.onnx.OfflineTtsModelConfig
import com.k2fsa.sherpa.onnx.OfflineTtsSupertonicModelConfig
import com.k2fsa.sherpa.onnx.OfflineTtsVitsModelConfig
import com.k2fsa.sherpa.onnx.SpokenLanguageIdentification
import com.k2fsa.sherpa.onnx.SpokenLanguageIdentificationConfig
import com.k2fsa.sherpa.onnx.SpokenLanguageIdentificationWhisperConfig
import java.io.File

/** Speech recognition: one recogniser per language, built on first use (same models as the laptop). */
class Asr(private val m: Models, private val threads: Int) {
    private val recognizers = HashMap<String, OfflineRecognizer>()
    private var slid: SpokenLanguageIdentification? = null

    @Synchronized
    private fun recognizer(lang: String): OfflineRecognizer = recognizers.getOrPut(lang) {
        val model = when (lang) {
            "vi" -> OfflineModelConfig(
                transducer = OfflineTransducerModelConfig(
                    encoder = File(m.asrVi, "encoder.int8.onnx").path,
                    decoder = File(m.asrVi, "decoder.onnx").path,
                    joiner = File(m.asrVi, "joiner.int8.onnx").path,
                ),
                tokens = File(m.asrVi, "tokens.txt").path, numThreads = threads, modelType = "transducer",
            )
            "en" -> OfflineModelConfig(
                transducer = OfflineTransducerModelConfig(
                    encoder = File(m.asrEn, "encoder.int8.onnx").path,
                    decoder = File(m.asrEn, "decoder.int8.onnx").path,
                    joiner = File(m.asrEn, "joiner.int8.onnx").path,
                ),
                tokens = File(m.asrEn, "tokens.txt").path, numThreads = threads, modelType = "nemo_transducer",
            )
            else -> OfflineModelConfig(
                senseVoice = OfflineSenseVoiceModelConfig(
                    model = File(m.asrSense, "model.int8.onnx").path, language = lang, useInverseTextNormalization = true,
                ),
                tokens = File(m.asrSense, "tokens.txt").path, numThreads = threads,
            )
        }
        OfflineRecognizer(null, OfflineRecognizerConfig(featConfig = FeatureConfig(16000, 80), modelConfig = model))
    }

    fun warm(lang: String) {
        recognizer(lang)
    }

    fun transcribe(lang: String, samples: FloatArray): String {
        val rec = recognizer(lang)
        val stream = rec.createStream()
        stream.acceptWaveform(samples, 16000)
        rec.decode(stream)
        val text = rec.getResult(stream).text
        stream.release()
        return finish(text, lang)
    }

    /** Raw tokens with their start times (seconds), for Đoạn dài's sentence segmenter (the
     *  laptop's TransducerDecoder): no clean-up, the segmenter builds the words itself. */
    fun transcribeTimed(lang: String, samples: FloatArray): Pair<Array<String>, FloatArray> {
        val rec = recognizer(lang)
        val stream = rec.createStream()
        stream.acceptWaveform(samples, 16000)
        rec.decode(stream)
        val r = rec.getResult(stream)
        stream.release()
        return r.tokens to r.timestamps
    }

    /** Spoken language of a segment (Whisper tiny), as an ISO code such as "vi", "en", "zh", "ko". */
    @Synchronized
    fun detect(samples: FloatArray): String {
        val id = slid ?: SpokenLanguageIdentification(
            null,
            SpokenLanguageIdentificationConfig(
                whisper = SpokenLanguageIdentificationWhisperConfig(
                    encoder = File(m.lid, "tiny-encoder.int8.onnx").path,
                    decoder = File(m.lid, "tiny-decoder.int8.onnx").path,
                ),
                numThreads = 2,
            ),
        ).also { slid = it }
        val stream = id.createStream()
        stream.acceptWaveform(samples, 16000)
        val lang = id.compute(stream)
        stream.release()
        return lang
    }

    companion object {
        /** Sentence case and a closing stop for recogniser text that has none (VI gipformer). */
        fun finish(raw: String, lang: String): String {
            var t = raw.trim().replace(Regex("\\s+"), " ")
            if (t.isEmpty()) return t
            // Gipformer (vi) writes everything in capitals: bring it to sentence case.
            val letters = t.filter { it.isLetter() }
            if (letters.length >= 2 && letters.count { it.isUpperCase() } * 10 >= letters.length * 8) t = t.lowercase()
            if (lang == "vi" || lang == "en") {
                t = t.substring(0, 1).uppercase() + t.substring(1)
                if (t.last() !in ".?!…") t += "."
            }
            return t
        }
    }
}

/** Speech synthesis: Supertonic 3 for vi / en / ko (one model), MeloTTS for zh sentences and
 *  Piper zh_CN for short Chinese texts (a word, a syllable). */
class Tts(private val m: Models, private val threads: Int) {
    private var supertonic: OfflineTts? = null
    private var melo: OfflineTts? = null

    @Synchronized
    private fun engineFor(lang: String): OfflineTts =
        if (lang == "zh") {
            melo ?: OfflineTts(
                null,
                OfflineTtsConfig(
                    model = OfflineTtsModelConfig(
                        vits = OfflineTtsVitsModelConfig(
                            model = File(m.ttsMelo, "model.onnx").path,
                            lexicon = File(m.ttsMelo, "lexicon.txt").path,
                            tokens = File(m.ttsMelo, "tokens.txt").path,
                        ),
                        numThreads = threads,
                    ),
                    ruleFsts = listOf("phone.fst", "date.fst", "number.fst", "new_heteronym.fst")
                        .map { File(m.ttsMelo, it) }.filter { it.isFile }.joinToString(",") { it.path },
                    maxNumSentences = 1,
                ),
            ).also { melo = it }
        } else {
            supertonic ?: OfflineTts(
                null,
                OfflineTtsConfig(
                    model = OfflineTtsModelConfig(
                        supertonic = OfflineTtsSupertonicModelConfig(
                            durationPredictor = File(m.ttsSupertonic, "duration_predictor.int8.onnx").path,
                            textEncoder = File(m.ttsSupertonic, "text_encoder.int8.onnx").path,
                            vectorEstimator = File(m.ttsSupertonic, "vector_estimator.int8.onnx").path,
                            vocoder = File(m.ttsSupertonic, "vocoder.int8.onnx").path,
                            ttsJson = File(m.ttsSupertonic, "tts.json").path,
                            unicodeIndexer = File(m.ttsSupertonic, "unicode_indexer.bin").path,
                            voiceStyle = File(m.ttsSupertonic, "voice.bin").path,
                        ),
                        numThreads = threads,
                    ),
                    maxNumSentences = 1,
                ),
            ).also { supertonic = it }
        }

    fun warm(lang: String) {
        engineFor(lang)
    }

    // MeloTTS says a lone syllable almost silently (measured 14/12: 爸 妈 药 头 voiced for under
    // 0.05 s at peak 0.02-0.03, 药 sometimes not at all, 你好 at peak 0.03), so Học's single
    // words came out mute. Piper zh_CN xiao_ya (20 MB) says them clearly (0.15-0.2 s, peak
    // 0.2-0.4): it reads short Chinese texts, and any text MeloTTS returns near silent.
    private var piperZh: OfflineTts? = null
    private var piperTried = false

    @Synchronized
    private fun piperZh(): OfflineTts? {
        if (piperTried) return piperZh
        piperTried = true
        val d = m.ttsPiperZh
        val model = File(d, "zh_CN-xiao_ya-medium.onnx")
        if (!model.isFile) return null
        piperZh = try {
            OfflineTts(
                null,
                OfflineTtsConfig(
                    model = OfflineTtsModelConfig(
                        vits = OfflineTtsVitsModelConfig(model = model.path, lexicon = File(d, "lexicon.txt").path, tokens = File(d, "tokens.txt").path),
                        numThreads = threads,
                    ),
                    ruleFsts = listOf("phone.fst", "date.fst", "number.fst").map { File(d, it) }.filter { it.isFile }.joinToString(",") { it.path },
                    maxNumSentences = 1,
                ),
            )
        } catch (e: Throwable) {
            null
        }
        return piperZh
    }

    /** Samples (mono float) and sample rate. [speed] < 1 speaks slower (Học: the 0.75x sample);
     *  every voice stretches the durations, so the pitch stays. */
    fun synth(text: String, lang: String, speed: Float = 1.0f): Pair<FloatArray, Int> {
        if (lang == "zh") {
            val han = text.count { Character.UnicodeScript.of(it.code) == Character.UnicodeScript.HAN }
            val piper = piperZh()
            if (piper != null && han in 1..SHORT_ZH) {
                val a = piper.generate(text, 0, speed)
                return Pair(trimEdges(a.samples, a.sampleRate), a.sampleRate)
            }
            val a = engineFor(lang).generate(text, 0, speed)
            if (piper != null && voicedSeconds(a.samples, a.sampleRate) < 0.06 * maxOf(1, han)) {
                val b = piper.generate(text, 0, speed)
                return Pair(trimEdges(b.samples, b.sampleRate), b.sampleRate)
            }
            return Pair(trimEdges(a.samples, a.sampleRate), a.sampleRate)
        }
        val audio = engineFor(lang).generateWithConfig(text, GenerationConfig(sid = 0, speed = speed, numSteps = 5, extra = mapOf("lang" to lang)))
        return Pair(trimEdges(audio.samples, audio.sampleRate), audio.sampleRate)
    }

    companion object {
        /** Chinese texts of at most this many Han characters go to Piper (see piperZh). */
        private const val SHORT_ZH = 3

        fun voicedSeconds(s: FloatArray, rate: Int): Double = s.count { kotlin.math.abs(it) > 0.01f }.toDouble() / rate

        /** Cut the voice's own leading / trailing silence to short edges (laptop: trim_edges). */
        fun trimEdges(s: FloatArray, rate: Int, lead: Double = 0.08, tail: Double = 0.25): FloatArray {
            if (s.isEmpty()) return s
            val thr = 0.01f
            var a = 0
            while (a < s.size && kotlin.math.abs(s[a]) < thr) a++
            var b = s.size - 1
            while (b > a && kotlin.math.abs(s[b]) < thr) b--
            if (a >= b) return s
            val from = (a - (lead * rate).toInt()).coerceAtLeast(0)
            val to = (b + (tail * rate).toInt()).coerceAtMost(s.size - 1)
            return s.copyOfRange(from, to + 1)
        }
    }
}
