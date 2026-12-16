package vn.medivoice.edge

import android.media.AudioFormat
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.sin

/**
 * Audio files for Nạp WAV and Đoạn dài (the laptop decodes them with soundfile + scipy):
 * mono float at 16 kHz from a WAV (read directly) or anything Android can decode (MP3, FLAC,
 * OGG, M4A... through MediaCodec; the organiser's clips are MP3 files named .wav).
 */
object AudioDecoder {
    private const val OUT = 16000

    fun decode(data: ByteArray, tmpDir: File): FloatArray {
        val (pcm, rate) = wav(data) ?: codec(data, tmpDir)
        return resample(pcm, rate, OUT)
    }

    // --- WAV (PCM 8/16/24/32-bit, float 32/64), any channel count --------------------------
    private fun wav(d: ByteArray): Pair<FloatArray, Int>? {
        if (d.size < 44 || String(d, 0, 4, Charsets.US_ASCII) != "RIFF" || String(d, 8, 4, Charsets.US_ASCII) != "WAVE") return null
        val b = ByteBuffer.wrap(d).order(ByteOrder.LITTLE_ENDIAN)
        var pos = 12
        var format = 0
        var channels = 0
        var rate = 0
        var bits = 0
        while (pos + 8 <= d.size) {
            val id = String(d, pos, 4, Charsets.US_ASCII)
            val size = b.getInt(pos + 4).toLong() and 0xffffffffL
            val body = pos + 8
            if (id == "fmt ") {
                format = b.getShort(body).toInt() and 0xffff
                channels = b.getShort(body + 2).toInt()
                rate = b.getInt(body + 4)
                bits = b.getShort(body + 14).toInt()
                if (format == 0xFFFE && size >= 26) format = b.getShort(body + 24).toInt() and 0xffff // extensible
            } else if (id == "data") {
                if (channels <= 0 || rate <= 0 || (format != 1 && format != 3)) return null
                val end = minOf(d.size.toLong(), body + size).toInt()
                val bytesPer = bits / 8
                val frames = (end - body) / (bytesPer * channels)
                val out = FloatArray(frames)
                var p = body
                for (f in 0 until frames) {
                    var s = 0f
                    for (c in 0 until channels) {
                        s += when {
                            format == 3 && bits == 32 -> b.getFloat(p)
                            format == 3 && bits == 64 -> b.getDouble(p).toFloat()
                            bits == 8 -> ((d[p].toInt() and 0xff) - 128) / 128f
                            bits == 16 -> b.getShort(p) / 32768f
                            bits == 24 -> ((d[p].toInt() and 0xff) or ((d[p + 1].toInt() and 0xff) shl 8) or (d[p + 2].toInt() shl 16)) / 8388608f
                            bits == 32 -> b.getInt(p) / 2147483648f
                            else -> return null
                        }
                        p += bytesPer
                    }
                    out[f] = s / channels
                }
                return out to rate
            }
            pos = body + size.toInt() + (size.toInt() and 1)
        }
        return null
    }

    // --- anything else: MediaExtractor + MediaCodec -----------------------------------------
    private fun codec(data: ByteArray, tmpDir: File): Pair<FloatArray, Int> {
        val tmp = File.createTempFile("mvdec", ".audio", tmpDir)
        try {
            tmp.writeBytes(data)
            val ex = MediaExtractor()
            ex.setDataSource(tmp.path)
            val track = (0 until ex.trackCount).firstOrNull { ex.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true }
                ?: throw IllegalArgumentException("Không có tiếng trong file này.")
            ex.selectTrack(track)
            val inFormat = ex.getTrackFormat(track)
            val dec = MediaCodec.createDecoderByType(inFormat.getString(MediaFormat.KEY_MIME)!!)
            dec.configure(inFormat, null, null, 0)
            dec.start()
            var rate = inFormat.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            var channels = inFormat.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
            var floatPcm = false
            val chunks = ArrayList<FloatArray>()
            val info = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false
            while (!outputDone) {
                if (!inputDone) {
                    val i = dec.dequeueInputBuffer(10_000)
                    if (i >= 0) {
                        val buf = dec.getInputBuffer(i)!!
                        val n = ex.readSampleData(buf, 0)
                        if (n < 0) {
                            dec.queueInputBuffer(i, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            dec.queueInputBuffer(i, 0, n, ex.sampleTime, 0)
                            ex.advance()
                        }
                    }
                }
                val o = dec.dequeueOutputBuffer(info, 10_000)
                if (o == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    val f = dec.outputFormat
                    rate = f.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                    channels = f.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                    floatPcm = f.containsKey(MediaFormat.KEY_PCM_ENCODING) && f.getInteger(MediaFormat.KEY_PCM_ENCODING) == AudioFormat.ENCODING_PCM_FLOAT
                } else if (o >= 0) {
                    val buf = dec.getOutputBuffer(o)!!.order(ByteOrder.LITTLE_ENDIAN)
                    buf.position(info.offset)
                    buf.limit(info.offset + info.size)
                    val frames = info.size / ((if (floatPcm) 4 else 2) * channels)
                    val out = FloatArray(frames)
                    for (fr in 0 until frames) {
                        var s = 0f
                        for (c in 0 until channels) s += if (floatPcm) buf.getFloat() else buf.getShort() / 32768f
                        out[fr] = s / channels
                    }
                    chunks.add(out)
                    dec.releaseOutputBuffer(o, false)
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) outputDone = true
                }
            }
            dec.stop()
            dec.release()
            ex.release()
            val all = FloatArray(chunks.sumOf { it.size })
            var p = 0
            for (c in chunks) { c.copyInto(all, p); p += c.size }
            return all to rate
        } finally {
            tmp.delete()
        }
    }

    // --- sample rate: windowed-sinc low-pass + interpolation --------------------------------
    fun resample(x: FloatArray, from: Int, to: Int): FloatArray {
        if (from == to || x.isEmpty()) return x
        val ratio = to.toDouble() / from
        val cutoff = minOf(1.0, ratio) * 0.95   // of the lower Nyquist
        val half = 16                            // taps on each side, in input samples / cutoff
        val width = (half / cutoff).toInt()
        val n = floor(x.size * ratio).toInt()
        val out = FloatArray(n)
        for (i in 0 until n) {
            val t = i / ratio
            val c = floor(t).toInt()
            var acc = 0.0
            var norm = 0.0
            for (k in (c - width + 1)..(c + width)) {
                if (k < 0 || k >= x.size) continue
                val d = (t - k) * cutoff
                val sinc = if (d == 0.0) 1.0 else sin(PI * d) / (PI * d)
                val w = 0.5 + 0.5 * cos(PI * (t - k) / (width + 1))   // Hann window
                val h = sinc * w
                acc += x[k] * h
                norm += h
            }
            out[i] = if (norm != 0.0) (acc / norm).toFloat() else 0f
        }
        return out
    }
}
