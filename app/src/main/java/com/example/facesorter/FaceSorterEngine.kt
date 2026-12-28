package com.example.facesorter

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import android.provider.OpenableColumns
import androidx.documentfile.provider.DocumentFile
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class DetectedFace(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val landmarks5: FloatArray // [x0, y0, x1, y1, ..., x4, y4]
)

data class SorterConfig(
    val similarityThreshold: Float = 0.45f,
    val unknownClusterThreshold: Float = 0.48f,
    val minFaceWidthRatio: Float = 0.08f,
    val maxDetectEdge: Int = 800,
    val noFaceFolder: String = "No_Face"
)

class FaceSorterEngine(
    private val context: Context,
    private val config: SorterConfig = SorterConfig()
) {
    private val ortEnv: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var detSession: OrtSession? = null
    private var recSession: OrtSession? = null

    fun loadModelsFromFiles(detModelFile: File, recModelFile: File) {
        detSession?.close()
        recSession?.close()
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(min(4, max(1, Runtime.getRuntime().availableProcessors())))
        }
        detSession = ortEnv.createSession(detModelFile.absolutePath, opts)
        recSession = ortEnv.createSession(recModelFile.absolutePath, opts)
    }

    fun close() {
        detSession?.close()
        recSession?.close()
    }

    fun indexToCode(index: Int): String {
        val chars = ArrayList<Char>()
        var n = index
        while (true) {
            val rem = n % 26
            n /= 26
            chars.add(('A'.code + rem).toChar())
            if (n == 0) break
            n -= 1
        }
        return chars.reversed().joinToString("")
    }

    fun l2Normalize(vec: FloatArray): FloatArray {
        var sumSq = 0.0
        for (v in vec) sumSq += (v * v).toDouble()
        val norm = sqrt(sumSq).toFloat()
        if (norm < 1e-12f) return vec
        return FloatArray(vec.size) { i -> vec[i] / norm }
    }

    fun cosineSim(a: FloatArray, b: FloatArray): Float {
        var dot = 0.0
        val len = min(a.size, b.size)
        for (i in 0 until len) dot += (a[i] * b[i]).toDouble()
        return dot.toFloat()
    }

    fun decodeScaledBitmap(uri: Uri): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, bounds)
        }
        val origW = bounds.outWidth
        val origH = bounds.outHeight
        if (origW <= 0 || origH <= 0) return null

        var sample = 1
        val maxSide = max(origW, origH)
        while (maxSide / sample > config.maxDetectEdge * 2) {
            sample *= 2
        }

        val opts = BitmapFactory.Options().apply { inSampleSize = sample }
        val decoded = context.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, opts)
        } ?: return null

        val scale = min(config.maxDetectEdge.toFloat() / max(decoded.width, decoded.height), 1.0f)
        if (scale >= 0.999f) return decoded
        val targetW = max(1, (decoded.width * scale).toInt())
        val targetH = max(1, (decoded.height * scale).toInt())
        val scaled = Bitmap.createScaledBitmap(decoded, targetW, targetH, true)
        if (scaled != decoded) decoded.recycle()
        return scaled
    }

    fun bitmapToNchwTensor(bitmap: Bitmap, mean: Float, std: Float): OnnxTensor {
        val w = bitmap.width
        val h = bitmap.height
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)

        val channelSize = w * h
        val data = FloatArray(3 * channelSize)
        for (i in 0 until channelSize) {
            val c = pixels[i]
            val r = ((c ushr 16) and 0xFF).toFloat()
            val g = ((c ushr 8) and 0xFF).toFloat()
            val b = (c and 0xFF).toFloat()
            data[i] = (r - mean) / std
            data[channelSize + i] = (g - mean) / std
            data[2 * channelSize + i] = (b - mean) / std
        }
        val shape = longArrayOf(1, 3, h.toLong(), w.toLong())
        return OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(data), shape)
    }

    fun alignFace112(bitmap: Bitmap, landmarks5: FloatArray): Bitmap {
        // 簡化版仿射對齊（先以雙眼中心做旋轉縮放；後續可換成完整 5 點 Umeyama 矩陣）
        val leftEyeX = landmarks5[0]
        val leftEyeY = landmarks5[1]
        val rightEyeX = landmarks5[2]
        val rightEyeY = landmarks5[3]
        val dx = rightEyeX - leftEyeX
        val dy = rightEyeY - leftEyeY
        val dist = max(1f, sqrt(dx * dx + dy * dy))
        val angleDeg = Math.toDegrees(kotlin.math.atan2(dy.toDouble(), dx.toDouble())).toFloat()
        val scale = 35.2f / dist
        val cx = (leftEyeX + rightEyeX) * 0.5f
        val cy = (leftEyeY + rightEyeY) * 0.5f

        val matrix = Matrix().apply {
            postTranslate(-cx, -cy)
            postRotate(-angleDeg)
            postScale(scale, scale)
            postTranslate(56f, 52f)
        }
        val out = Bitmap.createBitmap(112, 112, Bitmap.Config.ARGB_8888)
        val canvas = android.graphics.Canvas(out)
        canvas.drawBitmap(bitmap, matrix, android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG))
        return out
    }

    fun extractEmbedding(bitmap: Bitmap, face: DetectedFace): FloatArray? {
        val session = recSession ?: return null
        val aligned = alignFace112(bitmap, face.landmarks5)
        val inputName = session.inputNames.iterator().next()
        val tensor = bitmapToNchwTensor(aligned, 127.5f, 127.5f)
        aligned.recycle()
        tensor.use {
            session.run(mapOf(inputName to it)).use { res ->
                val raw = res[0].value
                val vec = when (raw) {
                    is Array<*> -> (raw[0] as FloatArray)
                    is FloatArray -> raw
                    else -> return null
                }
                return l2Normalize(vec)
            }
        }
    }

    fun clusterUnknown(embeddings: List<FloatArray>, threshold: Float): IntArray {
        val n = embeddings.size
        val clusterIds = IntArray(n) { -1 }
        val visited = BooleanArray(n)
        var currentCluster = 0

        for (i in 0 until n) {
            if (visited[i]) continue
            val stack = ArrayDeque<Int>().apply { add(i) }
            visited[i] = true
            while (stack.isNotEmpty()) {
                val curr = stack.removeLast()
                clusterIds[curr] = currentCluster
                for (j in 0 until n) {
                    if (!visited[j] && cosineSim(embeddings[curr], embeddings[j]) >= threshold) {
                        visited[j] = true
                        stack.add(j)
                    }
                }
            }
            currentCluster++
        }
        return clusterIds
    }

    fun copyFileToFolder(sourceFile: DocumentFile, outputRoot: DocumentFile, folderName: String) {
        val targetDir = outputRoot.findFile(folderName) ?: outputRoot.createDirectory(folderName) ?: return
        val displayName = sourceFile.name ?: queryDisplayName(sourceFile.uri) ?: "photo.jpg"
        val existing = targetDir.findFile(displayName)
        val mime = context.contentResolver.getType(sourceFile.uri) ?: "image/jpeg"
        val destFile = existing ?: targetDir.createFile(mime, displayName) ?: return

        context.contentResolver.openInputStream(sourceFile.uri)?.use { input ->
            context.contentResolver.openOutputStream(destFile.uri, "wt")?.use { output ->
                input.copyTo(output)
            }
        }
    }

    private fun queryDisplayName(uri: Uri): String? {
        context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) return c.getString(0)
        }
        return null
    }

    fun copyModelAssetToCache(assetName: String): File {
        val outFile = File(context.cacheDir, assetName)
        if (outFile.exists() && outFile.length() > 0) return outFile
        context.assets.open("models/$assetName").use { input ->
            FileOutputStream(outFile).use { output -> input.copyTo(output) }
        }
        return outFile
    }
	
	private data class CandidateFace(
        val left: Float,
        val top: Float,
        val right: Float,
        val bottom: Float,
        val score: Float,
        val landmarks5: FloatArray
    )
	
	fun detectFaces(bitmap: Bitmap, scoreThreshold: Float = 0.5f, iouThreshold: Float = 0.4f): List<DetectedFace> {
        val session = detSession ?: return emptyList()
        val inputName = session.inputNames.iterator().next()

        // 統一縮放成 640x640（等比 letterbox），方便對齊標準 SCRFD stride 8/16/32
        val targetSize = 640
        val scale = min(targetSize.toFloat() / bitmap.width, targetSize.toFloat() / bitmap.height)
        val scaledW = max(1, (bitmap.width * scale).toInt())
        val scaledH = max(1, (bitmap.height * scale).toInt())
        val padX = (targetSize - scaledW) * 0.5f
        val padY = (targetSize - scaledH) * 0.5f

        val canvasBitmap = Bitmap.createBitmap(targetSize, targetSize, Bitmap.Config.ARGB_8888)
        val canvas = android.graphics.Canvas(canvasBitmap)
        canvas.drawColor(android.graphics.Color.BLACK)
        val resized = Bitmap.createScaledBitmap(bitmap, scaledW, scaledH, true)
        canvas.drawBitmap(resized, padX, padY, null)
        if (resized != bitmap) resized.recycle()

        val candidates = ArrayList<CandidateFace>()
        val inputTensor = bitmapToNchwTensor(canvasBitmap, mean = 127.5f, std = 128.0f)
        canvasBitmap.recycle()

        inputTensor.use { tensor ->
            session.run(mapOf(inputName to tensor)).use { outputs ->
                val strides = intArrayOf(8, 16, 32)
                val numAnchors = 2

                // 依各 stride 預期列數收集 scores / bboxes / kps
                val scoreMap = HashMap<Int, FloatArray>()
                val bboxMap = HashMap<Int, FloatArray>()
                val kpsMap = HashMap<Int, FloatArray>()

                for (i in 0 until outputs.size()) {
                    val info = outputs[i].info as? ai.onnxruntime.TensorInfo ?: continue
                    val shape = info.shape
                    val flat = flattenFloatOutput(outputs[i].value) ?: continue

                    for (stride in strides) {
                        val cols = (targetSize / stride) * (targetSize / stride) * numAnchors
                        val rows = if (shape.size >= 2 && shape[shape.size - 1] in listOf(1L, 4L, 10L)) {
                            flat.size / shape[shape.size - 1].toInt()
                        } else {
                            flat.size
                        }
                        if (rows == cols) {
                            val featDim = flat.size / cols
                            when (featDim) {
                                1 -> if (!scoreMap.containsKey(stride)) scoreMap[stride] = flat
                                4 -> if (!bboxMap.containsKey(stride)) bboxMap[stride] = flat
                                10 -> if (!kpsMap.containsKey(stride)) kpsMap[stride] = flat
                            }
                        }
                    }
                }

                for (stride in strides) {
                    val scores = scoreMap[stride] ?: continue
                    val bboxes = bboxMap[stride] ?: continue
                    val kps = kpsMap[stride]

                    val featW = targetSize / stride
                    val featH = targetSize / stride
                    var idx = 0

                    for (y in 0 until featH) {
                        for (x in 0 until featW) {
                            for (a in 0 until numAnchors) {
                                val score = scores[idx]
                                if (score >= scoreThreshold) {
                                    val cx = x * stride.toFloat()
                                    val cy = y * stride.toFloat()
                                    val s = stride.toFloat()

                                    val x1 = cx - bboxes[idx * 4 + 0] * s
                                    val y1 = cy - bboxes[idx * 4 + 1] * s
                                    val x2 = cx + bboxes[idx * 4 + 2] * s
                                    val y2 = cy + bboxes[idx * 4 + 3] * s

                                    val lm = FloatArray(10)
                                    if (kps != null) {
                                        for (k in 0 until 5) {
                                            lm[k * 2] = (cx + kps[idx * 10 + k * 2] * s - padX) / scale
                                            lm[k * 2 + 1] = (cy + kps[idx * 10 + k * 2 + 1] * s - padY) / scale
                                        }
                                    } else {
                                        // 若模型未輸出 kps，退回 bbox 估算 5 點
                                        lm[0] = (x1 + (x2 - x1) * 0.35f - padX) / scale
                                        lm[1] = (y1 + (y2 - y1) * 0.38f - padY) / scale
                                        lm[2] = (x1 + (x2 - x1) * 0.65f - padX) / scale
                                        lm[3] = (y1 + (y2 - y1) * 0.38f - padY) / scale
                                        lm[4] = (x1 + (x2 - x1) * 0.50f - padX) / scale
                                        lm[5] = (y1 + (y2 - y1) * 0.55f - padY) / scale
                                        lm[6] = (x1 + (x2 - x1) * 0.38f - padX) / scale
                                        lm[7] = (y1 + (y2 - y1) * 0.78f - padY) / scale
                                        lm[8] = (x1 + (x2 - x1) * 0.62f - padX) / scale
                                        lm[9] = (y1 + (y2 - y1) * 0.78f - padY) / scale
                                    }

                                    val origLeft = ((x1 - padX) / scale).coerceIn(0f, bitmap.width.toFloat())
                                    val origTop = ((y1 - padY) / scale).coerceIn(0f, bitmap.height.toFloat())
                                    val origRight = ((x2 - padX) / scale).coerceIn(0f, bitmap.width.toFloat())
                                    val origBottom = ((y2 - padY) / scale).coerceIn(0f, bitmap.height.toFloat())

                                    candidates.add(CandidateFace(origLeft, origTop, origRight, origBottom, score, lm))
                                }
                                idx++
                            }
                        }
                    }
                }
            }
        }

        val kept = nms(candidates, iouThreshold)
        val minWidth = bitmap.width * config.minFaceWidthRatio
        return kept.filter { (it.right - it.left) >= minWidth }
            .map { DetectedFace(it.left, it.top, it.right, it.bottom, it.landmarks5) }
    }

    private fun flattenFloatOutput(value: Any?): FloatArray? = when (value) {
        is FloatArray -> value
        is Array<*> -> {
            val out = ArrayList<Float>()
            fun walk(node: Any?) {
                when (node) {
                    is FloatArray -> for (v in node) out.add(v)
                    is Array<*> -> for (child in node) walk(child)
                }
            }
            walk(value)
            out.toFloatArray()
        }
        else -> null
    }

    private fun nms(items: List<CandidateFace>, iouThreshold: Float): List<CandidateFace> {
        val sorted = items.sortedByDescending { it.score }
        val selected = ArrayList<CandidateFace>()
        val suppressed = BooleanArray(sorted.size)

        for (i in sorted.indices) {
            if (suppressed[i]) continue
            val a = sorted[i]
            selected.add(a)
            val areaA = max(0f, a.right - a.left) * max(0f, a.bottom - a.top)

            for (j in (i + 1) until sorted.size) {
                if (suppressed[j]) continue
                val b = sorted[j]
                val interL = max(a.left, b.left)
                val interT = max(a.top, b.top)
                val interR = min(a.right, b.right)
                val interB = min(a.bottom, b.bottom)
                val interW = max(0f, interR - interL)
                val interH = max(0f, interB - interT)
                val interArea = interW * interH
                val areaB = max(0f, b.right - b.left) * max(0f, b.bottom - b.top)
                val union = areaA + areaB - interArea
                if (union > 1e-6f && (interArea / union) >= iouThreshold) {
                    suppressed[j] = true
                }
            }
        }
        return selected
    }
	
	fun moveFileToFolders(
        context: android.content.Context,
        sourceDoc: androidx.documentfile.provider.DocumentFile,
        sourceParentDoc: androidx.documentfile.provider.DocumentFile?,
        outputRootDoc: androidx.documentfile.provider.DocumentFile,
        targetFolders: Collection<String>
    ): Boolean {
        val primaryFolder = targetFolders.firstOrNull() ?: return false
        val resolver = context.contentResolver
        val srcUri = sourceDoc.uri
        val srcParentUri = sourceParentDoc?.uri
        val dstFolderDoc = outputRootDoc.findFile(primaryFolder)
            ?: outputRootDoc.createDirectory(primaryFolder)
            ?: return false

        // 1. 優先走 SAF 原生移動（命中多人時只移往第一個目標資料夾）
        if (srcParentUri != null && android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.N) {
            try {
                val moved = android.provider.DocumentsContract.moveDocument(
                    resolver, srcUri, srcParentUri, dstFolderDoc.uri
                )
                if (moved != null) return true
            } catch (_: Exception) {
                // 部分 Provider 不支援跨樹／同樹 moveDocument，改走下方備援
            }
        }

        // 2. 備援：複製到 primaryFolder 後刪除原檔
        val copyOk = runCatching {
            copyFileToFolder(sourceDoc, outputRootDoc, primaryFolder)
            true
        }.getOrDefault(false)
        if (!copyOk) return false
		
		return try {
            sourceDoc.delete() || android.provider.DocumentsContract.deleteDocument(resolver, srcUri)
        } catch (_: Exception) {
            false
        }
    }
}