package com.esetu.gole.benchmark

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Debug
import android.os.Handler
import android.os.Looper
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import org.json.JSONArray
import org.json.JSONObject
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.Tensor
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Offline on-device benchmark for the two-head Gole pair recogniser.
 *
 * Model contract (assumed; verified at runtime from the tensors, and the
 * actual shapes/dtypes are written into every export):
 *  - asset: gole_int8.tflite (a float model with the same name also works;
 *    the input tensor dtype is read at runtime and preprocessing follows it)
 *  - input:  [1, 32, 32, 1] grayscale, pixel normalised to [0, 1]
 *  - output 0 ("modifier"): 10 scores, modifier digit 0-9
 *  - output 1 ("main"):     10 scores, main digit 0-9
 *    (TFLite conversion lists outputs in reverse order; verified from
 *    tensor names StatefulPartitionedCall_1:1/:0 on 2026-12-25)
 *  - predicted pair = main * 10 + modifier, formatted "%02d"
 *
 * IMPORTANT preprocessing assumption: training-time preprocessing must be
 * matched before any accuracy number from this app means anything. The
 * constants below match training: dark glyph on light background,
 * luminance/255 then INVERTED so ink=1, background=0.
 *
 * Honest status: this code was written on a machine with no JDK/Android
 * SDK. It has NOT been compiled, no APK exists, and it has NOT run on any
 * device. No latency/memory number in this repository comes from this app.
 */
class MainActivity : AppCompatActivity() {

    companion object {
        private const val MODEL_ASSET = "gole_int8.tflite"
        private const val TEST_IMAGE_DIR = "test_images"
        private const val FALLBACK_SIZE = 32
        private const val WARMUP_RUNS = 10
        private const val TIMED_RUNS_PER_IMAGE = 50
        private const val INVERT = true // training input is ink=1, background=0 (verified 2026-12-25)
        private const val NORMALISE_TO_MINUS_ONE_PLUS_ONE = false
        private val IMAGE_EXTENSIONS = setOf("png", "jpg", "jpeg", "webp", "bmp")
    }

    private lateinit var statusText: TextView
    private lateinit var resultText: TextView
    private lateinit var previewImage: ImageView
    private lateinit var runStoredButton: Button
    private lateinit var cameraButton: Button
    private lateinit var shareButton: Button

    private val executor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())

    private var interpreter: Interpreter? = null
    private var modelBytes: Long = -1L
    private var lastExportJson: File? = null
    private var pendingCaptureFile: File? = null

    private val cameraLauncher =
        registerForActivityResult(ActivityResultContracts.TakePicture()) { success ->
            val file = pendingCaptureFile
            if (success && file != null && file.exists()) {
                val bitmap = BitmapFactory.decodeFile(file.absolutePath)
                if (bitmap != null) {
                    previewImage.setImageBitmap(bitmap)
                    classifySingle(bitmap, "camera:${file.name}")
                } else {
                    setStatus("Camera image could not be decoded.")
                }
            } else {
                setStatus("Camera capture cancelled or failed.")
            }
        }

    private val cameraPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) launchCamera() else setStatus("Camera permission denied.")
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        statusText = findViewById(R.id.statusText)
        resultText = findViewById(R.id.resultText)
        previewImage = findViewById(R.id.previewImage)
        runStoredButton = findViewById(R.id.runStoredButton)
        cameraButton = findViewById(R.id.cameraButton)
        shareButton = findViewById(R.id.shareButton)

        runStoredButton.setOnClickListener { runStoredBenchmark() }
        cameraButton.setOnClickListener { ensureCameraPermissionThenLaunch() }
        shareButton.setOnClickListener { shareLastExport() }

        setBusy(true)
        executor.execute {
            try {
                loadModel()
                val summary = modelSummary()
                postUi {
                    setStatus("Model loaded. $summary")
                    setBusy(false)
                }
            } catch (e: Exception) {
                postUi {
                    setStatus(
                        "Model failed to load: ${e.message}. " +
                            "Place gole_int8.tflite in app/src/main/assets/ and rebuild."
                    )
                    resultText.text = e.stackTraceToString()
                    setBusy(false)
                }
            }
        }
    }

    override fun onDestroy() {
        interpreter?.close()
        interpreter = null
        executor.shutdown()
        super.onDestroy()
    }

    // ---------------------------------------------------------------- model

    private fun loadModel() {
        val fd = assets.openFd(MODEL_ASSET)
        modelBytes = fd.length
        val buffer: ByteBuffer = FileInputStream(fd.fileDescriptor).channel.map(
            FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.length
        )
        val options = Interpreter.Options().apply {
            // Single-threaded CPU inference is the reproducible baseline for
            // a "small device" claim. NNAPI/GPU delegates are deliberately
            // not enabled; if they ever are, exports must say so.
            setNumThreads(1)
            setUseNNAPI(false)
        }
        interpreter = Interpreter(buffer, options)
        fd.close()
    }

    private fun requireInterpreter(): Interpreter =
        interpreter ?: throw IllegalStateException("Interpreter not loaded")

    private fun modelSummary(): String {
        val interp = requireInterpreter()
        val input = interp.getInputTensor(0)
        val outputs = (0 until interp.outputTensorCount).map { i ->
            val t = interp.getOutputTensor(i)
            "out$i ${t.shape().joinToString("x")} ${t.dataType()}"
        }
        return "input ${input.shape().joinToString("x")} ${input.dataType()}, " +
            outputs.joinToString(", ") + ", model $modelBytes bytes."
    }

    /** Input height/width from the tensor shape, falling back to 32x32. */
    private fun inputSize(): Pair<Int, Int> {
        val shape = requireInterpreter().getInputTensor(0).shape()
        // Expected NHWC [1, H, W, 1]; tolerate [1, H, W] too.
        return if (shape.size >= 3 && shape[1] > 0 && shape[2] > 0) {
            shape[1] to shape[2]
        } else {
            FALLBACK_SIZE to FALLBACK_SIZE
        }
    }

    // --------------------------------------------------------- preprocessing

    /**
     * Resize to the model input size, convert to grayscale luminance,
     * normalise, and pack into a direct ByteBuffer in the input tensor's
     * dtype (FLOAT32 / INT8 / UINT8), honouring its quantisation params.
     */
    private fun preprocess(bitmap: Bitmap): ByteBuffer {
        val interp = requireInterpreter()
        val inputTensor = interp.getInputTensor(0)
        val (height, width) = inputSize()
        val scaled = Bitmap.createScaledBitmap(bitmap, width, height, true)

        val pixels = IntArray(width * height)
        scaled.getPixels(pixels, 0, width, 0, 0, width, height)
        if (scaled !== bitmap) scaled.recycle()

        val values = FloatArray(pixels.size)
        for (i in pixels.indices) {
            val p = pixels[i]
            // Rec. 601 luminance, matching typical training pipelines.
            var v = (0.299f * Color.red(p) + 0.587f * Color.green(p) +
                0.114f * Color.blue(p)) / 255f
            if (INVERT) v = 1f - v
            if (NORMALISE_TO_MINUS_ONE_PLUS_ONE) v = v * 2f - 1f
            values[i] = v
        }

        val bytesPerElement = when (inputTensor.dataType()) {
            DataType.FLOAT32 -> 4
            DataType.INT8, DataType.UINT8 -> 1
            else -> throw IllegalStateException(
                "Unsupported input dtype ${inputTensor.dataType()}"
            )
        }
        val buffer = ByteBuffer.allocateDirect(values.size * bytesPerElement)
            .order(ByteOrder.nativeOrder())
        val quant = inputTensor.quantizationParams()
        for (v in values) {
            when (inputTensor.dataType()) {
                DataType.FLOAT32 -> buffer.putFloat(v)
                DataType.INT8 -> {
                    val q = quantise(v, quant.scale, quant.zeroPoint)
                    buffer.put(q.coerceIn(-128, 127).toByte())
                }
                DataType.UINT8 -> {
                    val q = quantise(v, quant.scale, quant.zeroPoint)
                    buffer.put(q.coerceIn(0, 255).toByte())
                }
                else -> Unit // unreachable, guarded above
            }
        }
        buffer.rewind()
        return buffer
    }

    private fun quantise(value: Float, scale: Float, zeroPoint: Int): Int {
        // A scale of 0 means the tensor carries no quantisation params
        // (e.g. a float model mislabelled); fall back to plain 0-255.
        return if (scale > 0f) (value / scale).roundToInt() + zeroPoint
        else (value * 255f).roundToInt()
    }

    // ------------------------------------------------------------- inference

    private data class Prediction(
        val mainDigit: Int,
        val modifierDigit: Int,
        val mainScores: FloatArray,
        val modifierScores: FloatArray
    ) {
        val pair: String get() = "%02d".format(Locale.US, mainDigit * 10 + modifierDigit)
    }

    private fun allocateOutputBuffer(tensor: Tensor): ByteBuffer {
        val elements = tensor.shape().fold(1) { acc, d -> acc * max(d, 1) }
        val bytesPerElement = when (tensor.dataType()) {
            DataType.FLOAT32 -> 4
            DataType.INT8, DataType.UINT8 -> 1
            else -> throw IllegalStateException(
                "Unsupported output dtype ${tensor.dataType()}"
            )
        }
        return ByteBuffer.allocateDirect(elements * bytesPerElement)
            .order(ByteOrder.nativeOrder())
    }

    private fun readScores(tensor: Tensor, buffer: ByteBuffer): FloatArray {
        buffer.rewind()
        val elements = tensor.shape().fold(1) { acc, d -> acc * max(d, 1) }
        val quant = tensor.quantizationParams()
        val scores = FloatArray(elements)
        for (i in 0 until elements) {
            scores[i] = when (tensor.dataType()) {
                DataType.FLOAT32 -> buffer.float
                DataType.INT8 -> dequantise(buffer.get().toInt(), quant.scale, quant.zeroPoint)
                DataType.UINT8 -> dequantise(
                    buffer.get().toInt() and 0xFF, quant.scale, quant.zeroPoint
                )
                else -> throw IllegalStateException(
                    "Unsupported output dtype ${tensor.dataType()}"
                )
            }
        }
        return scores
    }

    private fun dequantise(q: Int, scale: Float, zeroPoint: Int): Float =
        if (scale > 0f) (q - zeroPoint) * scale else q.toFloat()

    /** One inference. Returns prediction plus pure interpreter time in ns. */
    private fun inferOnce(input: ByteBuffer): Pair<Prediction, Long> {
        val interp = requireInterpreter()
        require(interp.outputTensorCount >= 2) {
            "Expected two output heads (main, modifier), got ${interp.outputTensorCount}"
        }
        val outputBuffers = HashMap<Int, Any>()
        val rawBuffers = (0 until interp.outputTensorCount).map { i ->
            allocateOutputBuffer(interp.getOutputTensor(i)).also { outputBuffers[i] = it }
        }
        input.rewind()
        val startNs = System.nanoTime()
        interp.runForMultipleInputsOutputs(arrayOf<Any>(input), outputBuffers)
        val elapsedNs = System.nanoTime() - startNs

        val modifierScores = readScores(interp.getOutputTensor(0), rawBuffers[0])
        val mainScores = readScores(interp.getOutputTensor(1), rawBuffers[1])
        return Prediction(
            mainDigit = argmax(mainScores),
            modifierDigit = argmax(modifierScores),
            mainScores = mainScores,
            modifierScores = modifierScores
        ) to elapsedNs
    }

    private fun argmax(scores: FloatArray): Int {
        var best = 0
        for (i in 1 until scores.size) if (scores[i] > scores[best]) best = i
        return best
    }

    /** Softmax probability of the winning class (scores may be logits). */
    private fun topSoftmax(scores: FloatArray): Double {
        if (scores.isEmpty()) return 0.0
        val m = scores.maxOrNull() ?: 0f
        var sum = 0.0
        for (s in scores) sum += exp((s - m).toDouble())
        return if (sum > 0) 1.0 / sum else 0.0
    }

    // ------------------------------------------------------------- benchmark

    private data class ImageResult(
        val name: String,
        val prediction: Prediction,
        val preprocessMs: Double,
        val latencyMs: List<Double>
    )

    private fun runStoredBenchmark() {
        setBusy(true)
        setStatus("Running stored-image benchmark…")
        executor.execute {
            try {
                val names = (assets.list(TEST_IMAGE_DIR) ?: emptyArray())
                    .filter { it.substringAfterLast('.', "").lowercase() in IMAGE_EXTENSIONS }
                    .sorted()
                if (names.isEmpty()) {
                    postUi {
                        setStatus(
                            "No images in assets/$TEST_IMAGE_DIR/. Add PNG/JPG " +
                                "glyph crops there and rebuild."
                        )
                        setBusy(false)
                    }
                    return@execute
                }

                val memoryBefore = memorySnapshot()
                val results = mutableListOf<ImageResult>()
                for (name in names) {
                    val bitmap = assets.open("$TEST_IMAGE_DIR/$name").use {
                        BitmapFactory.decodeStream(it)
                    } ?: continue
                    val preprocessStart = System.nanoTime()
                    val input = preprocess(bitmap)
                    val preprocessMs = (System.nanoTime() - preprocessStart) / 1e6
                    bitmap.recycle()

                    // Warmup (untimed): first runs pay lazy-init/JIT costs
                    // that must not pollute the reported latency.
                    repeat(WARMUP_RUNS) { inferOnce(input) }
                    val latencies = ArrayList<Double>(TIMED_RUNS_PER_IMAGE)
                    var prediction: Prediction? = null
                    repeat(TIMED_RUNS_PER_IMAGE) {
                        val (pred, ns) = inferOnce(input)
                        prediction = pred
                        latencies.add(ns / 1e6)
                    }
                    results.add(
                        ImageResult(name, prediction!!, preprocessMs, latencies)
                    )
                }
                val memoryAfter = memorySnapshot()

                val export = exportBenchmark(results, memoryBefore, memoryAfter)
                val text = buildReportText(results, memoryBefore, memoryAfter, export)
                postUi {
                    lastExportJson = export.first
                    shareButton.isEnabled = true
                    setStatus("Benchmark complete: ${results.size} image(s).")
                    resultText.text = text
                    setBusy(false)
                }
            } catch (e: Exception) {
                postUi {
                    setStatus("Benchmark failed: ${e.message}")
                    resultText.text = e.stackTraceToString()
                    setBusy(false)
                }
            }
        }
    }

    private fun classifySingle(bitmap: Bitmap, sourceName: String) {
        setBusy(true)
        executor.execute {
            try {
                val preprocessStart = System.nanoTime()
                val input = preprocess(bitmap)
                val preprocessMs = (System.nanoTime() - preprocessStart) / 1e6
                repeat(WARMUP_RUNS) { inferOnce(input) }
                val latencies = ArrayList<Double>(TIMED_RUNS_PER_IMAGE)
                var prediction: Prediction? = null
                repeat(TIMED_RUNS_PER_IMAGE) {
                    val (pred, ns) = inferOnce(input)
                    prediction = pred
                    latencies.add(ns / 1e6)
                }
                val result = ImageResult(sourceName, prediction!!, preprocessMs, latencies)
                val stats = latencyStats(latencies)
                postUi {
                    setStatus("Classified $sourceName")
                    resultText.text = formatImageResult(result, stats) +
                        "\n\n(Camera result is shown only; run the stored-image " +
                        "benchmark to export JSON/CSV.)"
                    setBusy(false)
                }
            } catch (e: Exception) {
                postUi {
                    setStatus("Classification failed: ${e.message}")
                    resultText.text = e.stackTraceToString()
                    setBusy(false)
                }
            }
        }
    }

    // ----------------------------------------------------------------- stats

    private data class LatencyStats(
        val count: Int, val avgMs: Double, val medianMs: Double,
        val p95Ms: Double, val minMs: Double, val maxMs: Double, val stdMs: Double
    )

    private fun latencyStats(valuesMs: List<Double>): LatencyStats {
        require(valuesMs.isNotEmpty()) { "No latency samples" }
        val sorted = valuesMs.sorted()
        val avg = valuesMs.average()
        val median = if (sorted.size % 2 == 1) sorted[sorted.size / 2]
        else (sorted[sorted.size / 2 - 1] + sorted[sorted.size / 2]) / 2.0
        // Nearest-rank p95.
        val p95Index = min(sorted.size - 1, max(0, ceil(0.95 * sorted.size).toInt() - 1))
        val variance = valuesMs.sumOf { (it - avg) * (it - avg) } / valuesMs.size
        return LatencyStats(
            count = valuesMs.size, avgMs = avg, medianMs = median,
            p95Ms = sorted[p95Index], minMs = sorted.first(),
            maxMs = sorted.last(), stdMs = sqrt(variance)
        )
    }

    private fun memorySnapshot(): JSONObject {
        val runtime = Runtime.getRuntime()
        val info = Debug.MemoryInfo()
        Debug.getMemoryInfo(info)
        return JSONObject().apply {
            put("runtime_total_bytes", runtime.totalMemory())
            put("runtime_free_bytes", runtime.freeMemory())
            put("runtime_used_bytes", runtime.totalMemory() - runtime.freeMemory())
            put("runtime_max_bytes", runtime.maxMemory())
            put("pss_total_kb", info.totalPss)
            put("pss_dalvik_kb", info.dalvikPss)
            put("pss_native_kb", info.nativePss)
            put("pss_other_kb", info.otherPss)
        }
    }

    // ---------------------------------------------------------------- export

    private fun exportBenchmark(
        results: List<ImageResult>,
        memoryBefore: JSONObject,
        memoryAfter: JSONObject
    ): Pair<File, File> {
        val interp = requireInterpreter()
        val inputTensor = interp.getInputTensor(0)
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val dir = File(getExternalFilesDir(null) ?: filesDir, "benchmarks")
            .apply { mkdirs() }

        val allLatencies = results.flatMap { it.latencyMs }
        val overall = latencyStats(allLatencies)

        val json = JSONObject().apply {
            put("schema", "gole-benchmark/v1")
            put("generated_at", SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ssZ", Locale.US).format(Date()))
            put("device", JSONObject().apply {
                put("manufacturer", Build.MANUFACTURER)
                put("model", Build.MODEL)
                put("device", Build.DEVICE)
                put("android_release", Build.VERSION.RELEASE)
                put("sdk_int", Build.VERSION.SDK_INT)
                put("abis", JSONArray(Build.SUPPORTED_ABIS.toList()))
            })
            put("model", JSONObject().apply {
                put("asset", MODEL_ASSET)
                put("bytes", modelBytes)
                put("input_shape", JSONArray(inputTensor.shape().toList()))
                put("input_dtype", inputTensor.dataType().toString())
                put("output_count", interp.outputTensorCount)
                put("outputs", JSONArray().apply {
                    for (i in 0 until interp.outputTensorCount) {
                        val t = interp.getOutputTensor(i)
                        put(JSONObject().apply {
                            put("index", i)
                            put("shape", JSONArray(t.shape().toList()))
                            put("dtype", t.dataType().toString())
                        })
                    }
                })
                put("threads", 1)
                put("nnapi", false)
                put("preprocessing", JSONObject().apply {
                    put("grayscale", "rec601_luminance/255")
                    put("invert", INVERT)
                    put("normalise_minus_one_plus_one", NORMALISE_TO_MINUS_ONE_PLUS_ONE)
                })
            })
            put("protocol", JSONObject().apply {
                put("warmup_runs_per_image", WARMUP_RUNS)
                put("timed_runs_per_image", TIMED_RUNS_PER_IMAGE)
                put("timed_region", "Interpreter.runForMultipleInputsOutputs only; preprocessing timed separately")
            })
            put("latency_overall_ms", statsJson(overall))
            put("memory_before", memoryBefore)
            put("memory_after", memoryAfter)
            put("images", JSONArray().apply {
                for (r in results) {
                    put(JSONObject().apply {
                        put("name", r.name)
                        put("predicted_pair", r.prediction.pair)
                        put("main_digit", r.prediction.mainDigit)
                        put("modifier_digit", r.prediction.modifierDigit)
                        put("main_top_softmax", topSoftmax(r.prediction.mainScores))
                        put("modifier_top_softmax", topSoftmax(r.prediction.modifierScores))
                        put("main_scores", JSONArray(r.prediction.mainScores.toList()))
                        put("modifier_scores", JSONArray(r.prediction.modifierScores.toList()))
                        put("preprocess_ms", r.preprocessMs)
                        put("latency_ms", statsJson(latencyStats(r.latencyMs)))
                        put("latency_samples_ms", JSONArray(r.latencyMs))
                    })
                }
            })
        }

        val jsonFile = File(dir, "gole_benchmark_$stamp.json")
        jsonFile.writeText(json.toString(2))

        val csv = StringBuilder()
        csv.append("image,predicted_pair,main_digit,modifier_digit,")
        csv.append("main_top_softmax,modifier_top_softmax,preprocess_ms,")
        csv.append("runs,avg_ms,median_ms,p95_ms,min_ms,max_ms,std_ms\n")
        for (r in results) {
            val s = latencyStats(r.latencyMs)
            csv.append(
                listOf(
                    r.name, r.prediction.pair, r.prediction.mainDigit,
                    r.prediction.modifierDigit,
                    "%.6f".format(Locale.US, topSoftmax(r.prediction.mainScores)),
                    "%.6f".format(Locale.US, topSoftmax(r.prediction.modifierScores)),
                    "%.4f".format(Locale.US, r.preprocessMs), s.count,
                    "%.4f".format(Locale.US, s.avgMs),
                    "%.4f".format(Locale.US, s.medianMs),
                    "%.4f".format(Locale.US, s.p95Ms),
                    "%.4f".format(Locale.US, s.minMs),
                    "%.4f".format(Locale.US, s.maxMs),
                    "%.4f".format(Locale.US, s.stdMs)
                ).joinToString(",")
            ).append("\n")
        }
        val csvFile = File(dir, "gole_benchmark_$stamp.csv")
        csvFile.writeText(csv.toString())
        return jsonFile to csvFile
    }

    private fun statsJson(s: LatencyStats): JSONObject = JSONObject().apply {
        put("count", s.count)
        put("avg_ms", s.avgMs)
        put("median_ms", s.medianMs)
        put("p95_ms", s.p95Ms)
        put("min_ms", s.minMs)
        put("max_ms", s.maxMs)
        put("std_ms", s.stdMs)
    }

    private fun buildReportText(
        results: List<ImageResult>,
        memoryBefore: JSONObject,
        memoryAfter: JSONObject,
        export: Pair<File, File>
    ): String {
        val overall = latencyStats(results.flatMap { it.latencyMs })
        val sb = StringBuilder()
        sb.append(modelSummary()).append("\n")
        sb.append(
            "Overall latency over ${overall.count} runs: " +
                "avg %.3f ms, median %.3f ms, p95 %.3f ms, min %.3f, max %.3f\n"
                    .format(
                        Locale.US, overall.avgMs, overall.medianMs,
                        overall.p95Ms, overall.minMs, overall.maxMs
                    )
        )
        sb.append("PSS before ${memoryBefore.optInt("pss_total_kb")} KB, ")
        sb.append("after ${memoryAfter.optInt("pss_total_kb")} KB\n\n")
        for (r in results) sb.append(formatImageResult(r, latencyStats(r.latencyMs))).append("\n")
        sb.append("\nExported:\n${export.first.absolutePath}\n${export.second.absolutePath}")
        return sb.toString()
    }

    private fun formatImageResult(r: ImageResult, s: LatencyStats): String =
        "${r.name}: pair=${r.prediction.pair} " +
            "(main=${r.prediction.mainDigit} p=%.3f, modifier=${r.prediction.modifierDigit} p=%.3f) "
                .format(
                    Locale.US, topSoftmax(r.prediction.mainScores),
                    topSoftmax(r.prediction.modifierScores)
                ) +
            "preprocess=%.3f ms, latency avg=%.3f median=%.3f p95=%.3f ms (n=%d)"
                .format(Locale.US, r.preprocessMs, s.avgMs, s.medianMs, s.p95Ms, s.count)

    private fun shareLastExport() {
        val file = lastExportJson
        if (file == null || !file.exists()) {
            setStatus("No benchmark export yet. Run the stored-image benchmark first.")
            return
        }
        val uri: Uri = FileProvider.getUriForFile(
            this, "$packageName.fileprovider", file
        )
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = "application/json"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, "Gole on-device benchmark ${file.name}")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(Intent.createChooser(intent, "Share benchmark JSON"))
    }

    // ---------------------------------------------------------------- camera

    private fun ensureCameraPermissionThenLaunch() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) {
            launchCamera()
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun launchCamera() {
        val dir = File(cacheDir, "captures").apply { mkdirs() }
        val file = File(dir, "capture_${System.currentTimeMillis()}.jpg")
        pendingCaptureFile = file
        val uri = FileProvider.getUriForFile(this, "$packageName.fileprovider", file)
        cameraLauncher.launch(uri)
    }

    // -------------------------------------------------------------------- ui

    private fun setBusy(busy: Boolean) {
        runStoredButton.isEnabled = !busy
        cameraButton.isEnabled = !busy
    }

    private fun setStatus(text: String) {
        statusText.text = text
    }

    private fun postUi(block: () -> Unit) {
        mainHandler.post(block)
    }
}
