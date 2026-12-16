package vn.medivoice.edge

import android.annotation.SuppressLint
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import java.io.File
import kotlin.math.sqrt

const val SR = 16000

/** Microphone at 16 kHz mono float (voice-recognition source: Android's own AGC/NS where present). */
class Mic {
    @SuppressLint("MissingPermission")
    fun open(): AudioRecord {
        val min = AudioRecord.getMinBufferSize(SR, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_FLOAT)
        val rec = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION, SR, AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_FLOAT, maxOf(min, SR / 2 * 4),
        )
        rec.startRecording()
        return rec
    }

    companion object {
        fun rms(buf: FloatArray, n: Int): Float {
            var s = 0.0
            for (i in 0 until n) s += buf[i] * buf[i]
            return sqrt(s / maxOf(1, n)).toFloat()
        }
    }
}

/** Plays float PCM; stop() interrupts. One clip at a time. */
class Player {
    @Volatile private var track: AudioTrack? = null
    @Volatile var playing = false
        private set

    fun play(samples: FloatArray, rate: Int) {
        stop()
        val t = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build(),
            )
            .setAudioFormat(
                AudioFormat.Builder().setEncoding(AudioFormat.ENCODING_PCM_FLOAT).setSampleRate(rate)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build(),
            )
            .setTransferMode(AudioTrack.MODE_STREAM)
            // A whole number of float frames (4 bytes): Piper zh runs at 22 050 Hz, and a
            // 22 050-byte buffer was refused ("Invalid audio buffer size"), so nothing played.
            .setBufferSizeInBytes((maxOf(AudioTrack.getMinBufferSize(rate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_FLOAT), rate) + 3) / 4 * 4)
            .build()
        track = t
        playing = true
        // A streaming track starts only once its buffer is full (about 0.25 s here), so a clip
        // shorter than that (a single Chinese word in Học) was released before it ever played.
        // Start at once, end every clip with a little silence, and wait until the hardware has
        // played the last frame before stopping.
        if (android.os.Build.VERSION.SDK_INT >= 31) {
            try { t.setStartThresholdInFrames(rate / 50) } catch (_: Exception) {}
        }
        val tail = FloatArray(rate * 15 / 100)
        val total = samples.size + tail.size
        try {
            t.play()
            var off = 0
            val chunk = rate / 10
            while (off < samples.size && track === t) {
                val n = minOf(chunk, samples.size - off)
                t.write(samples, off, n, AudioTrack.WRITE_BLOCKING)
                off += n
            }
            if (track === t) t.write(tail, 0, tail.size, AudioTrack.WRITE_BLOCKING)
            val deadline = System.currentTimeMillis() + total * 1000L / rate + 2000
            while (track === t && t.playbackHeadPosition < total && System.currentTimeMillis() < deadline) {
                Thread.sleep(15)
            }
        } catch (_: Exception) {
        } finally {
            try {
                t.stop()
            } catch (_: Exception) {
            }
            t.release()
            if (track === t) track = null
            playing = false
        }
    }

    fun stop() {
        val t = track
        track = null
        if (t != null) {
            try {
                t.pause()
                t.flush()
            } catch (_: Exception) {
            }
        }
    }
}

/** Silero VAD (sherpa-onnx) for end-of-sentence detection and conversation segmentation. */
fun makeVad(model: File, minSilence: Float, maxSpeech: Float): Vad = Vad(
    null,
    VadModelConfig(
        sileroVadModelConfig = SileroVadModelConfig(
            model = model.path, threshold = 0.5f, minSilenceDuration = minSilence,
            minSpeechDuration = 0.25f, windowSize = 512, maxSpeechDuration = maxSpeech,
        ),
        sampleRate = SR, numThreads = 1,
    ),
)
