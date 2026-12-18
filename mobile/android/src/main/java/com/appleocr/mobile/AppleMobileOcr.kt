package com.appleocr.mobile

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import java.util.Collections
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Zero-OpenCV Android OCR Engine powered by Apple's extracted OCR models (ONNX Runtime Mobile).
 *
 * Expected assets layout under `assets/<assetDir>/`:
 *   - detector.onnx
 *   - rec_cj.onnx
 *   - rec_latin.onnx
 *   - vocab_cj.json
 *   - vocab_latin.json
 */
class AppleMobileOcr(
    context: Context,
    assetDir: String = "apple_ocr",
    useNnapi: Boolean = false,
    useXnnpack: Boolean = true,
    private val maxDetSide: Int = 960,
) : AutoCloseable {

    data class OcrLine(
        val text: String,
        val confidence: Float,
        val detScore: Float,
        val script: String,
        val bbox: Rect,
        val polygon: Array<FloatArray>, // 4x2 [x, y]
    )

    data class OcrResult(
        val text: String,
        val lines: List<OcrLine>,
        val detectMs: Double,
        val recognizeMs: Double,
        val totalMs: Double,
    )

    private data class Vocab(
        val blankIndex: Int,
        val chars: Array<String>,
    )

    private data class RawCandidate(
        val quad: Array<FloatArray>,
        val bbox: Rect,
        val detScore: Float,
        val script: String,
        val isVertical: Boolean,
        val crop: Bitmap,
    )

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val detSession: OrtSession
    private val recognizers: Map<String, Pair<OrtSession, Vocab>>

    init {
        val cacheRoot = File(context.filesDir, "apple_ocr_models").apply { mkdirs() }

        fun stageAsset(name: String): File {
            val dst = File(cacheRoot, name)
            if (!dst.exists() || dst.length() == 0L) {
                context.assets.open("$assetDir/$name").use { input ->
                    FileOutputStream(dst).use { output -> input.copyTo(output) }
                }
            }
            return dst
        }

        fun makeOptions(allowNnapi: Boolean): OrtSession.SessionOptions {
            return OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                setIntraOpNumThreads(4)
                if (useXnnpack) {
                    runCatching { addXnnpack(emptyMap()) }
                }
                if (allowNnapi && useNnapi) {
                    runCatching { addNnapi() }
                }
            }
        }

        fun loadVocab(assetName: String): Vocab {
            val jsonStr = context.assets.open("$assetDir/$assetName").bufferedReader().use { it.readText() }
            val root = JSONObject(jsonStr)
            val arr = root.getJSONArray("chars")
            val chars = Array(arr.length()) { i -> arr.getString(i) }
            return Vocab(blankIndex = root.getInt("blank_index"), chars = chars)
        }

        detSession = env.createSession(stageAsset("detector.onnx").absolutePath, makeOptions(allowNnapi = true))
        val cjSess = env.createSession(stageAsset("rec_cj.onnx").absolutePath, makeOptions(allowNnapi = false))
        val map = mutableMapOf("cj" to (cjSess to loadVocab("vocab_cj.json")))

        // Optional rec_latin.onnx: if omitted for 10.1MB Slim APK, rec_cj handles both CJK and English/ASCII
        runCatching {
            val latSess = env.createSession(stageAsset("rec_latin.onnx").absolutePath, makeOptions(allowNnapi = false))
            map["latin"] = latSess to loadVocab("vocab_latin.json")
        }
        recognizers = map
    }

    fun recognize(bitmap: Bitmap): OcrResult {
        val t0 = System.nanoTime()
        val src = if (bitmap.config == Bitmap.Config.ARGB_8888) bitmap else bitmap.copy(Bitmap.Config.ARGB_8888, false)

        val candidates = detectLines(src)
        val tDet = System.nanoTime()

        val outLines = ArrayList<OcrLine>(candidates.size)
        for (cand in candidates) {
            val pair = recognizers[cand.script] ?: recognizers.getValue("cj")
            val (txt, conf) = recognizeCrop(pair.first, pair.second, cand.crop)
            if (txt.isNotEmpty() && conf >= 0.20f) {
                outLines.add(
                    OcrLine(
                        text = txt,
                        confidence = conf,
                        detScore = cand.detScore,
                        script = cand.script,
                        bbox = cand.bbox,
                        polygon = cand.quad,
                    )
                )
            }
        }

        val sorted = sortReadingOrder(outLines)
        val tEnd = System.nanoTime()
        return OcrResult(
            text = sorted.joinToString("\n") { it.text },
            lines = sorted,
            detectMs = (tDet - t0) / 1e6,
            recognizeMs = (tEnd - tDet) / 1e6,
            totalMs = (tEnd - t0) / 1e6,
        )
    }

    private fun detectLines(src: Bitmap): List<RawCandidate> {
        val w = src.width
        val h = src.height
        val longest = max(w, h)
        val scale = if (longest > maxDetSide) maxDetSide.toFloat() / longest.toFloat() else 1.0f
        val detW = max(64, ((w * scale) / 32f).roundToInt() * 32)
        val detH = max(64, ((h * scale) / 32f).roundToInt() * 32)

        val resized = Bitmap.createScaledBitmap(src, detW, detH, true)
        val pixels = IntArray(detW * detH)
        resized.getPixels(pixels, 0, detW, 0, 0, detW, detH)

        val plane = detW * detH
        val chw = FloatArray(3 * plane)
        for (i in 0 until plane) {
            val px = pixels[i]
            chw[i] = ((px shr 16) and 0xFF).toFloat()
            chw[plane + i] = ((px shr 8) and 0xFF).toFloat()
            chw[2 * plane + i] = (px and 0xFF).toFloat()
        }

        val sx = w.toFloat() / detW.toFloat()
        val sy = h.toFloat() / detH.toFloat()

        OnnxTensor.createTensor(env, FloatBuffer.wrap(chw), longArrayOf(1, 3, detH.toLong(), detW.toLong())).use { inputTensor ->
            detSession.run(Collections.singletonMap("img_input", inputTensor)).use { res ->
                val outNames = detSession.outputNames.toList()
                fun getMap2D(name: String): Pair<FloatArray, IntArray> {
                    val idx = outNames.indexOf(name)
                    val t = res.get(idx) as OnnxTensor
                    val shp = t.info.shape // [1, C, H, W]
                    val fb = t.floatBuffer
                    val arr = FloatArray(fb.remaining())
                    fb.get(arr)
                    return arr to intArrayOf(shp[1].toInt(), shp[2].toInt(), shp[3].toInt())
                }

                val (reg, regShp) = getMap2D("region_score")
                val (lh, _) = getMap2D("link_score_horizontal")
                val (lv, _) = getMap2D("link_score_vertical")
                val (sf, sfShp) = getMap2D("script_feature")

                val h2 = regShp[1]
                val w2 = regShp[2]
                val h4 = sfShp[1]
                val w4 = sfShp[2]

                val horizMask = BooleanArray(h2 * w2) { i -> reg[i] >= 0.72f || lh[i] >= 0.35f }
                val vertMask = BooleanArray(h2 * w2) { i ->
                    (reg[i] >= 0.72f && lh[i] < 0.25f && lv[i] >= 0.15f) || lv[i] >= 0.35f
                }

                val found = ArrayList<RawCandidate>()
                for ((isVert, mask) in listOf(false to horizMask, true to vertMask)) {
                    val visited = BooleanArray(h2 * w2)
                    val queue = IntArray(h2 * w2)
                    for (startIdx in mask.indices) {
                        if (!mask[startIdx] || visited[startIdx]) continue
                        var head = 0
                        var tail = 0
                        queue[tail++] = startIdx
                        visited[startIdx] = true

                        var minX = w2
                        var maxX = 0
                        var minY = h2
                        var maxY = 0
                        var peak = 0f
                        var sumX = 0.0
                        var sumY = 0.0

                        while (head < tail) {
                            val cur = queue[head++]
                            val cy = cur / w2
                            val cx = cur - cy * w2
                            if (cx < minX) minX = cx
                            if (cx > maxX) maxX = cx
                            if (cy < minY) minY = cy
                            if (cy > maxY) maxY = cy
                            if (reg[cur] > peak) peak = reg[cur]
                            sumX += cx
                            sumY += cy

                            for (dy in -1..1) {
                                val ny = cy + dy
                                if (ny !in 0 until h2) continue
                                for (dx in -1..1) {
                                    val nx = cx + dx
                                    if (nx !in 0 until w2) continue
                                    val ni = ny * w2 + nx
                                    if (mask[ni] && !visited[ni]) {
                                        visited[ni] = true
                                        queue[tail++] = ni
                                    }
                                }
                            }
                        }

                        val area = tail
                        val bw = maxX - minX + 1
                        val bh = maxY - minY + 1
                        if (area < 6 || peak < 1.10f) continue
                        if (isVert && bh < bw * 1.15f) continue

                        // PCA principal orientation angle for rotated text quads
                        val meanX = sumX / area
                        val meanY = sumY / area
                        var covXX = 0.0
                        var covYY = 0.0
                        var covXY = 0.0
                        for (k in 0 until area) {
                            val pt = queue[k]
                            val dx = (pt % w2) - meanX
                            val dy = (pt / w2) - meanY
                            covXX += dx * dx
                            covYY += dy * dy
                            covXY += dx * dy
                        }
                        val theta = if (!isVert && bw >= bh) {
                            0.5 * atan2(2.0 * covXY, covXX - covYY)
                        } else {
                            0.0
                        }
                        val ux = cos(theta).toFloat()
                        val uy = sin(theta).toFloat()
                        val vx = -uy
                        val vy = ux

                        var uMin = Float.POSITIVE_INFINITY
                        var uMax = Float.NEGATIVE_INFINITY
                        var vMin = Float.POSITIVE_INFINITY
                        var vMax = Float.NEGATIVE_INFINITY
                        for (k in 0 until area) {
                            val pt = queue[k]
                            val px = (pt % w2) * 2f * sx
                            val py = (pt / w2) * 2f * sy
                            val u = px * ux + py * uy
                            val v = px * vx + py * vy
                            if (u < uMin) uMin = u
                            if (u > uMax) uMax = u
                            if (v < vMin) vMin = v
                            if (v > vMax) vMax = v
                        }

                        val shortSide = min(uMax - uMin, vMax - vMin)
                        val padU = max(2f, shortSide * 0.44f)
                        val padV = max(2f, shortSide * 0.35f)
                        uMin -= padU; uMax += padU
                        vMin -= padV; vMax += padV

                        fun toXY(u: Float, v: Float): FloatArray = floatArrayOf(
                            (u * ux + v * vx).coerceIn(0f, (w - 1).toFloat()),
                            (u * uy + v * vy).coerceIn(0f, (h - 1).toFloat()),
                        )

                        val quad = arrayOf(
                            toXY(uMin, vMin),
                            toXY(uMax, vMin),
                            toXY(uMax, vMax),
                            toXY(uMin, vMax),
                        )

                        // Pool script_feature [9, h4, w4]
                        val sx0 = (minX / 2).coerceIn(0, w4 - 1)
                        val sx1 = ((maxX + 2) / 2).coerceIn(sx0 + 1, w4)
                        val sy0 = (minY / 2).coerceIn(0, h4 - 1)
                        val sy1 = ((maxY + 2) / 2).coerceIn(sy0 + 1, h4)
                        val sVec = FloatArray(9)
                        var cnt = 0
                        val plane4 = h4 * w4
                        for (yy in sy0 until sy1) {
                            for (xx in sx0 until sx1) {
                                val off = yy * w4 + xx
                                for (c in 0 until 9) sVec[c] += sf[c * plane4 + off]
                                cnt++
                            }
                        }
                        var fgTotal = 1e-6f
                        for (c in 1 until 9) fgTotal += sVec[c]
                        val cjkFg = (sVec[3] + sVec[4]) / fgTotal
                        val script = if (cjkFg >= 0.04f) "cj" else "latin"

                        val crop = warpQuad(src, quad, isVert)
                        val bx1 = quad.minOf { it[0] }.toInt()
                        val by1 = quad.minOf { it[1] }.toInt()
                        val bx2 = ceil(quad.maxOf { it[0] }).toInt()
                        val by2 = ceil(quad.maxOf { it[1] }).toInt()

                        found.add(
                            RawCandidate(
                                quad = quad,
                                bbox = Rect(bx1, by1, bx2, by2),
                                detScore = min(1f, peak / 3.5f),
                                script = script,
                                isVertical = isVert,
                                crop = crop,
                            )
                        )
                    }
                }
                return found
            }
        }
    }

    private fun warpQuad(src: Bitmap, quad: Array<FloatArray>, isVert: Boolean): Bitmap {
        val wCrop = max(8, hypot(quad[1][0] - quad[0][0], quad[1][1] - quad[0][1]).roundToInt())
        val hCrop = max(8, hypot(quad[3][0] - quad[0][0], quad[3][1] - quad[0][1]).roundToInt())
        val dstBitmap = Bitmap.createBitmap(wCrop, hCrop, Bitmap.Config.ARGB_8888)
        val srcPts = floatArrayOf(
            quad[0][0], quad[0][1],
            quad[1][0], quad[1][1],
            quad[2][0], quad[2][1],
            quad[3][0], quad[3][1],
        )
        val dstPts = floatArrayOf(
            0f, 0f,
            wCrop.toFloat(), 0f,
            wCrop.toFloat(), hCrop.toFloat(),
            0f, hCrop.toFloat(),
        )
        val matrix = Matrix()
        // Map quad -> rect by inverting rect -> quad
        val inv = Matrix()
        matrix.setPolyToPoly(srcPts, 0, dstPts, 0, 4)
        Canvas(dstBitmap).drawBitmap(src, matrix, Paint(Paint.FILTER_BITMAP_FLAG))

        if (isVert && hCrop > wCrop * 1.3f) {
            val rotM = Matrix().apply { postRotate(-90f) }
            return Bitmap.createBitmap(dstBitmap, 0, 0, wCrop, hCrop, rotM, true)
        }
        return dstBitmap
    }

    private fun recognizeCrop(session: OrtSession, vocab: Vocab, crop: Bitmap): Pair<String, Float> {
        val targetH = 32
        val scale = targetH.toFloat() / max(1, crop.height).toFloat()
        val newW = (crop.width * scale).roundToInt().coerceIn(16, 3072)
        val scaled = Bitmap.createScaledBitmap(crop, newW, targetH, true)
        val px = IntArray(newW * targetH)
        scaled.getPixels(px, 0, newW, 0, 0, newW, targetH)

        val gray = FloatArray(newW * targetH) { i ->
            val c = px[i]
            val r = (c shr 16) and 0xFF
            val g = (c shr 8) and 0xFF
            val b = c and 0xFF
            (0.299f * r + 0.587f * g + 0.114f * b) / 255f
        }

        // Border median background estimation & auto-polarity
        val border = FloatArray(2 * newW + 2 * targetH)
        var bi = 0
        for (x in 0 until newW) {
            border[bi++] = gray[x]
            border[bi++] = gray[(targetH - 1) * newW + x]
        }
        for (y in 0 until targetH) {
            border[bi++] = gray[y * newW]
            border[bi++] = gray[y * newW + newW - 1]
        }
        border.sort()
        var bg = border[border.size / 2]
        if (bg > 0.5f) {
            for (i in gray.indices) gray[i] = 1f - gray[i]
            bg = 1f - bg
        }

        var peak = 0f
        for (i in gray.indices) {
            val v = (gray[i] - bg * 0.92f).coerceIn(0f, 1f)
            gray[i] = v
            if (v > peak) peak = v
        }
        val denom = max(0.32f, peak)
        if (peak > 0.12f) {
            for (i in gray.indices) gray[i] = (gray[i] / denom).coerceIn(0f, 1f)
        }

        var totalW = newW + 8
        val rem = totalW % 16
        if (rem != 0) totalW += 16 - rem

        val padded = FloatArray(targetH * totalW)
        for (y in 0 until targetH) {
            System.arraycopy(gray, y * newW, padded, y * totalW + 4, newW)
        }

        OnnxTensor.createTensor(env, FloatBuffer.wrap(padded), longArrayOf(1, 1, targetH.toLong(), totalW.toLong())).use { inp ->
            session.run(Collections.singletonMap("img_input", inp)).use { res ->
                val outTensor = res.get(0) as OnnxTensor
                val shp = outTensor.info.shape // [1, T, C]
                val tSteps = shp[1].toInt()
                val numClasses = shp[2].toInt()
                val probs = FloatArray(tSteps * numClasses)
                outTensor.floatBuffer.get(probs)

                val sb = StringBuilder()
                var confSum = 0f
                var confCnt = 0
                var prev = -1
                for (t in 0 until tSteps) {
                    val baseOff = t * numClasses
                    var bestIdx = 0
                    var bestProb = probs[baseOff]
                    for (c in 1 until numClasses) {
                        val p = probs[baseOff + c]
                        if (p > bestProb) {
                            bestProb = p
                            bestIdx = c
                        }
                    }
                    if (bestIdx != vocab.blankIndex && bestIdx != prev) {
                        val ch = vocab.chars[bestIdx]
                        if (ch.isNotEmpty()) {
                            sb.append(ch)
                            confSum += bestProb
                            confCnt++
                        }
                    }
                    prev = bestIdx
                }
                val conf = if (confCnt > 0) confSum / confCnt else 0f
                return sb.toString().trim() to conf
            }
        }
    }

    private fun sortReadingOrder(lines: List<OcrLine>): List<OcrLine> {
        if (lines.size <= 1) return lines
        val initial = lines.sortedWith(compareBy({ (it.bbox.top + it.bbox.bottom) * 0.5f }, { it.bbox.left }))
        val bands = ArrayList<MutableList<OcrLine>>()
        for (ln in initial) {
            val cy = (ln.bbox.top + ln.bbox.bottom) * 0.5f
            val h = max(1, ln.bbox.height()).toFloat()
            var placed = false
            for (i in bands.size - 1 downTo max(0, bands.size - 3)) {
                val band = bands[i]
                val bCy = band.map { (it.bbox.top + it.bbox.bottom) * 0.5f }.average().toFloat()
                val bH = band.map { max(1, it.bbox.height()).toFloat() }.average().toFloat()
                if (abs(cy - bCy) <= 0.48f * min(h, bH)) {
                    band.add(ln)
                    placed = true
                    break
                }
            }
            if (!placed) bands.add(mutableListOf(ln))
        }
        return bands.flatMap { band -> band.sortedBy { it.bbox.left } }
    }

    override fun close() {
        detSession.close()
        recognizers.values.forEach { it.first.close() }
    }
}
