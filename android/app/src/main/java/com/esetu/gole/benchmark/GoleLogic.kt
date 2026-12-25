package com.esetu.gole.benchmark

import java.util.Locale
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Pure (Android-free) preprocessing / decoding logic for the Gole pair
 * recogniser, extracted so it can be unit-tested on the host JVM against
 * tests/cross_platform_vectors.json (see GoleLogicTest).
 *
 * Model contract, read from the actual gole_int8.tflite on 2026-12-25
 * (the app still reads scale/zero-point from the tensors at runtime and
 * exports them; these constants are the expected values for tests):
 *  - input [1,32,32,1] int8, scale 0.003921568859368563 (=1/255),
 *    zero-point -128; normalised input ink=1, background=0.
 *  - RAW output index 0 = modifier (units), index 1 = main (tens).
 *    Sorting outputs by tensor name (StatefulPartitionedCall_1:0 first)
 *    would give [main, modifier] instead — do not sort.
 *  - both outputs int8, scale 0.00390625 (=1/256), zero-point -128.
 *  - pair = 10 * main + modifier.
 */
object GoleLogic {

    const val EXPECTED_INPUT_SCALE = 0.003921568859368563f
    const val EXPECTED_INPUT_ZERO_POINT = -128
    const val EXPECTED_OUTPUT_SCALE = 0.00390625f
    const val EXPECTED_OUTPUT_ZERO_POINT = -128
    const val RAW_INDEX_MODIFIER = 0
    const val RAW_INDEX_MAIN = 1
    const val INK_THRESHOLD = 160f // luminance below this counts as ink

    /** q = clip(round(v/scale) + zeroPoint, -128, 127); scale<=0 fallback. */
    fun quantiseInt8(value: Float, scale: Float, zeroPoint: Int): Int {
        val q = if (scale > 0f) (value / scale).roundToInt() + zeroPoint
        else (value * 255f).roundToInt() - 128
        return q.coerceIn(-128, 127)
    }

    fun quantiseUint8(value: Float, scale: Float, zeroPoint: Int): Int {
        val q = if (scale > 0f) (value / scale).roundToInt() + zeroPoint
        else (value * 255f).roundToInt()
        return q.coerceIn(0, 255)
    }

    /** v = (q - zeroPoint) * scale. */
    fun dequantise(q: Int, scale: Float, zeroPoint: Int): Float =
        if (scale > 0f) (q - zeroPoint) * scale else q.toFloat()

    fun argmax(scores: FloatArray): Int {
        var best = 0
        for (i in 1 until scores.size) if (scores[i] > scores[best]) best = i
        return best
    }

    data class DecodedPair(val mainDigit: Int, val modifierDigit: Int) {
        val pair: Int get() = mainDigit * 10 + modifierDigit
        val pairStr: String get() = "%02d".format(Locale.US, pair)
    }

    /**
     * Decode from RAW interpreter output order:
     * rawOutputs[0] = modifier scores, rawOutputs[1] = main scores.
     */
    fun decodeRawOutputs(rawOutputs: List<FloatArray>): DecodedPair {
        require(rawOutputs.size >= 2) { "expected 2 output heads" }
        return DecodedPair(
            mainDigit = argmax(rawOutputs[RAW_INDEX_MAIN]),
            modifierDigit = argmax(rawOutputs[RAW_INDEX_MODIFIER])
        )
    }

    /** Rec. 601 luminance in 0..255 from packed ARGB ints. */
    fun luminance(pixels: IntArray): FloatArray {
        val out = FloatArray(pixels.size)
        for (i in pixels.indices) {
            val p = pixels[i]
            val r = (p shr 16) and 0xFF
            val g = (p shr 8) and 0xFF
            val b = p and 0xFF
            out[i] = 0.299f * r + 0.587f * g + 0.114f * b
        }
        return out
    }

    /** Ink bounding box [x0,y0,x1,y1) with training pad rule, or null. */
    fun inkBbox(lum: FloatArray, width: Int, height: Int): IntArray? {
        var x0 = width; var y0 = height; var x1 = -1; var y1 = -1
        for (y in 0 until height) {
            for (x in 0 until width) {
                if (lum[y * width + x] < INK_THRESHOLD) {
                    if (x < x0) x0 = x
                    if (y < y0) y0 = y
                    if (x + 1 > x1) x1 = x + 1
                    if (y + 1 > y1) y1 = y + 1
                }
            }
        }
        if (x1 < 0) return null
        val pad = max(2, (0.12 * max(x1 - x0, y1 - y0)).toInt())
        return intArrayOf(
            max(0, x0 - pad), max(0, y0 - pad),
            min(width, x1 + pad), min(height, y1 + pad)
        )
    }

    /**
     * Training-equivalent normalisation (src/common.py:normalise_glyph):
     * ink-bbox crop (pad = max(2, 12% of max side)), square pad with
     * background 255, resize to outSize x outSize (bilinear here vs PIL
     * LANCZOS in Python — close, not pixel-identical), invert ink=1.
     * Input luminance is 0..255, dark glyph on light background.
     * A blank image (no ink) normalises to all zeros, as in Python.
     */
    fun normaliseLuminance(
        lum: FloatArray, width: Int, height: Int, outSize: Int = 32
    ): FloatArray {
        require(lum.size == width * height) { "luminance size mismatch" }
        val bbox = inkBbox(lum, width, height)
            ?: return FloatArray(outSize * outSize)
        val (x0, y0, x1, y1) = bbox
        val cropW = x1 - x0
        val cropH = y1 - y0
        val side = max(cropW, cropH)
        val offX = (side - cropW) / 2
        val offY = (side - cropH) / 2
        // Square canvas, background 255, crop centred.
        val canvas = FloatArray(side * side) { 255f }
        for (y in 0 until cropH) {
            for (x in 0 until cropW) {
                canvas[(y + offY) * side + (x + offX)] = lum[(y0 + y) * width + (x0 + x)]
            }
        }
        // Bilinear resize side x side -> outSize x outSize, then invert.
        val out = FloatArray(outSize * outSize)
        val scale = side.toFloat() / outSize
        for (oy in 0 until outSize) {
            val sy = ((oy + 0.5f) * scale - 0.5f).coerceIn(0f, (side - 1).toFloat())
            val yA = sy.toInt()
            val yB = min(side - 1, yA + 1)
            val fy = sy - yA
            for (ox in 0 until outSize) {
                val sx = ((ox + 0.5f) * scale - 0.5f).coerceIn(0f, (side - 1).toFloat())
                val xA = sx.toInt()
                val xB = min(side - 1, xA + 1)
                val fx = sx - xA
                val top = canvas[yA * side + xA] * (1 - fx) + canvas[yA * side + xB] * fx
                val bot = canvas[yB * side + xA] * (1 - fx) + canvas[yB * side + xB] * fx
                val v = top * (1 - fy) + bot * fy
                out[oy * outSize + ox] = (255f - v) / 255f
            }
        }
        return out
    }

    /** Softmax probability of the winning class (scores may be logits). */
    fun topSoftmax(scores: FloatArray): Double {
        if (scores.isEmpty()) return 0.0
        val m = scores.maxOrNull() ?: 0f
        var sum = 0.0
        for (s in scores) sum += exp((s - m).toDouble())
        return if (sum > 0) 1.0 / sum else 0.0
    }

    data class LatencyStats(
        val count: Int, val avgMs: Double, val medianMs: Double,
        val p95Ms: Double, val minMs: Double, val maxMs: Double,
        val stdMs: Double
    )

    fun latencyStats(valuesMs: List<Double>): LatencyStats {
        require(valuesMs.isNotEmpty()) { "No latency samples" }
        val sorted = valuesMs.sorted()
        val avg = valuesMs.average()
        val median = if (sorted.size % 2 == 1) sorted[sorted.size / 2]
        else (sorted[sorted.size / 2 - 1] + sorted[sorted.size / 2]) / 2.0
        val p95Index = min(sorted.size - 1, max(0, ceil(0.95 * sorted.size).toInt() - 1))
        val variance = valuesMs.sumOf { (it - avg) * (it - avg) } / valuesMs.size
        return LatencyStats(
            count = valuesMs.size, avgMs = avg, medianMs = median,
            p95Ms = sorted[p95Index], minMs = sorted.first(),
            maxMs = sorted.last(), stdMs = sqrt(variance)
        )
    }
}
