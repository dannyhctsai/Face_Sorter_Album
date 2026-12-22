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
}