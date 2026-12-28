package com.example.facesorter

import android.animation.ValueAnimator
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.net.Uri
import android.os.Bundle
import android.view.View
import android.view.animation.LinearInterpolator
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.documentfile.provider.DocumentFile
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.LinkedHashSet
import kotlin.math.max
import kotlin.math.min

class MainActivity : AppCompatActivity() {

    private enum class PickTarget { KNOWN, INPUT, OUTPUT }

    private companion object {
        const val PREFS_NAME = "face_sorter_prefs"
        const val KEY_KNOWN_URI = "known_uri"
        const val KEY_INPUT_URI = "input_uri"
        const val KEY_OUTPUT_URI = "output_uri"
    }

    private var currentTarget: PickTarget? = null
    private var knownUri: Uri? = null
    private var inputUri: Uri? = null
    private var outputUri: Uri? = null

    private lateinit var statusText: TextView
    private lateinit var hudView: FaceHudView
    private lateinit var logText: TextView
    private lateinit var engine: FaceSorterEngine

    private val folderPicker = registerForActivityResult(
        ActivityResultContracts.OpenDocumentTree()
    ) { uri ->
        if (uri == null) return@registerForActivityResult
        val flags = Intent.FLAG_GRANT_READ_URI_PERMISSION or
            Intent.FLAG_GRANT_WRITE_URI_PERMISSION
        try {
            contentResolver.takePersistableUriPermission(uri, flags)
        } catch (_: SecurityException) {
        }

        val prefs = getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        when (currentTarget) {
            PickTarget.KNOWN -> {
                knownUri = uri
                prefs.edit().putString(KEY_KNOWN_URI, uri.toString()).apply()
            }
            PickTarget.INPUT -> {
                inputUri = uri
                prefs.edit().putString(KEY_INPUT_URI, uri.toString()).apply()
            }
            PickTarget.OUTPUT -> {
                outputUri = uri
                prefs.edit().putString(KEY_OUTPUT_URI, uri.toString()).apply()
            }
            null -> Unit
        }
        refreshFolderSummary()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        engine = FaceSorterEngine(this)
        restoreSavedUris()

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(36, 128, 36, 36)
            setBackgroundColor(Color.parseColor("#0D1117"))
        }

        statusText = TextView(this).apply {
            textSize = 14f
            setTextColor(Color.parseColor("#E6EDF3"))
            text = "檢查模型中..."
        }
        root.addView(statusText)

        fun addBtn(label: String, onClick: () -> Unit) {
            root.addView(Button(this).apply {
                text = label
                setOnClickListener { onClick() }
            })
        }

        addBtn("1. 選擇 KnownFaces 資料夾（可略過）") {
            currentTarget = PickTarget.KNOWN
            folderPicker.launch(knownUri)
        }
        addBtn("1b. 在輸出目錄建立 KnownFaces 範本") {
            createKnownFacesTemplate()
        }
        addBtn("2. 選擇來源相簿資料夾") {
            currentTarget = PickTarget.INPUT
            folderPicker.launch(inputUri)
        }
        addBtn("3. 選擇輸出資料夾") {
            currentTarget = PickTarget.OUTPUT
            folderPicker.launch(outputUri)
        }
        addBtn("4. 開始辨識並移動整理") {
            runSortingPipeline()
        }

        hudView = FaceHudView(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                420
            ).apply { topMargin = 20 }
        }
        root.addView(hudView)

        logText = TextView(this).apply {
            textSize = 12f
            setTextColor(Color.parseColor("#9BA3B4"))
            setPadding(0, 16, 0, 0)
        }
        val scroll = ScrollView(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                0,
                1f
            )
            addView(logText)
        }
        root.addView(scroll)

        setContentView(root)
        checkLocalModels()
        refreshFolderSummary()
    }

    private fun restoreSavedUris() {
        val prefs = getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        knownUri = prefs.getString(KEY_KNOWN_URI, null)?.let(Uri::parse)
        inputUri = prefs.getString(KEY_INPUT_URI, null)?.let(Uri::parse)
        outputUri = prefs.getString(KEY_OUTPUT_URI, null)?.let(Uri::parse)
    }

    private fun createKnownFacesTemplate() {
        val out = outputUri ?: run {
            appendLog("請先選擇輸出資料夾，再建立 KnownFaces 範本")
            return
        }
        val outDoc = DocumentFile.fromTreeUri(this, out) ?: return
        val knownDir = outDoc.findFile("KnownFaces") ?: outDoc.createDirectory("KnownFaces")
        if (knownDir != null) {
            if (knownDir.findFile("範例_請改名") == null) {
                knownDir.createDirectory("範例_請改名")
            }
            knownUri = knownDir.uri
            getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit().putString(KEY_KNOWN_URI, knownDir.uri.toString()).apply()
            refreshFolderSummary()
            appendLog("已建立 KnownFaces 範本資料夾，放入 2～5 張清晰人臉照後即可重新辨識")
        }
    }

    private fun resolveModelFiles(): Pair<File, File>? {
        val searchDirs = listOf(
            File("/storage/emulated/0/Download/models"),
            File(filesDir, "models")
        )
        val recCandidates = listOf("w600k_r50.onnx", "w600k_mbf.onnx")
        for (dir in searchDirs) {
            val det = File(dir, "det_10g.onnx")
            val rec = recCandidates.map { File(dir, it) }.firstOrNull { it.exists() && it.length() > 0L }
            if (det.exists() && det.length() > 0L && rec != null) {
                return det to rec
            }
        }
        return null
    }

    private fun prepareModelsInPrivateDir(knownTreeUri: Uri?): Pair<File, File>? {
        val targetDir = File(filesDir, "models").apply { mkdirs() }
        val required = listOf("det_10g.onnx", "w600k_r50.onnx")
        if (knownTreeUri != null) {
            val tree = DocumentFile.fromTreeUri(this, knownTreeUri)
            if (tree != null) {
                for (name in required) {
                    val outFile = File(targetDir, name)
                    val doc = tree.findFile(name)
                    if (doc != null && doc.isFile) {
                        val docLen = doc.length()
                        if (!outFile.exists() || (docLen > 0 && outFile.length() != docLen)) {
                            contentResolver.openInputStream(doc.uri)?.use { input ->
                                outFile.outputStream().use { output -> input.copyTo(output) }
                            }
                        }
                    }
                }
            }
        }
        val det = File(targetDir, "det_10g.onnx")
        val rec = File(targetDir, "w600k_r50.onnx")
        return if (det.exists() && det.length() > 0L && rec.exists() && rec.length() > 0L) {
            det to rec
        } else {
            null
        }
    }

    private fun checkLocalModels() {
        val pair = resolveModelFiles()
        statusText.text = if (pair != null) {
            "模型就緒\nDET: ${pair.first.name} | REC: ${pair.second.name}"
        } else {
            "找不到模型！請確認 /storage/emulated/0/Download/models/ 內有 det_10g.onnx 與 w600k_r50.onnx"
        }
    }

    private fun refreshFolderSummary() {
        logText.text = buildString {
            appendLine("KnownFaces: ${knownUri ?: "未選擇（純自動分群模式）"}")
            appendLine("來源相簿: ${inputUri ?: "未選擇"}")
            appendLine("輸出資料夾: ${outputUri ?: "未選擇"}")
        }
    }

    private fun runSortingPipeline() {
        val inUri = inputUri
        val outUri = outputUri
        val kUri = knownUri
        if (inUri == null || outUri == null) {
            appendLog("請先選擇「來源相簿資料夾」與「輸出資料夾」")
            return
        }

        lifecycleScope.launch {
            hudView.setScanning(true)
            appendLog("準備模型檔案中...")
            val pairResult = withContext(Dispatchers.IO) {
                runCatching { prepareModelsInPrivateDir(kUri) ?: resolveModelFiles() }
            }
            val pair = pairResult.getOrNull()
            if (pair == null) {
                appendLog("錯誤：無法準備模型檔案")
                hudView.setScanning(false)
                return@launch
            }

            appendLog("載入 ONNX Session 中...")
            val loadResult = withContext(Dispatchers.IO) {
                runCatching { engine.loadModelsFromFiles(pair.first, pair.second) }
            }
            if (loadResult.isFailure) {
                appendLog("模型載入失敗：${loadResult.exceptionOrNull()?.message}")
                hudView.setScanning(false)
                return@launch
            }

            val inputDir = DocumentFile.fromTreeUri(this@MainActivity, inUri)
            val outputDir = DocumentFile.fromTreeUri(this@MainActivity, outUri)
            if (inputDir == null || outputDir == null) {
                appendLog("無法開啟 SAF 資料夾")
                hudView.setScanning(false)
                return@launch
            }

            val knownDb = withContext(Dispatchers.IO) { buildKnownEmbeddings(kUri) }
            if (knownDb.isEmpty()) {
                appendLog("提示：目前沒有基準人像（0 人），本次將全部以 A、B… 未知分群")
            } else {
                appendLog("KnownFaces 建庫完成：${knownDb.size} 人")
            }

            val imageFiles = withContext(Dispatchers.IO) {
                inputDir.listFiles().filter { f ->
                    f.isFile && (f.name?.lowercase()?.matches(Regex(".*\\.(jpg|jpeg|png|webp)$")) == true)
                }
            }
            appendLog("來源資料夾找到 ${imageFiles.size} 張圖片")

            data class PhotoItem(val doc: DocumentFile, val emb: FloatArray?)
            val items = ArrayList<PhotoItem>()

            for ((idx, file) in imageFiles.withIndex()) {
                val bmp = withContext(Dispatchers.IO) { engine.decodeScaledBitmap(file.uri) }
                if (bmp == null) {
                    hudView.updateScan(null, file.name ?: "", "NO_FACE", 0f)
                    items.add(PhotoItem(file, null))
                    continue
                }
                val faces = withContext(Dispatchers.IO) { engine.detectFaces(bmp) }
                val largest = faces.maxByOrNull { it.right - it.left }
                val crop = largest?.let { cropFaceThumbnail(bmp, it) }
                val emb = withContext(Dispatchers.IO) {
                    largest?.let { engine.extractEmbedding(bmp, it) }
                }
                bmp.recycle()

                val bestHit = if (emb != null && knownDb.isNotEmpty()) {
                    knownDb.maxByOrNull { (_, ref) -> engine.cosineSim(emb, ref) }
                } else null
                val bestSim = bestHit?.let { engine.cosineSim(emb!!, it.second) } ?: 0f
                val tag = when {
                    largest == null -> "NO_FACE"
                    bestHit != null && bestSim >= 0.45f -> "MATCH: ${bestHit.first}"
                    else -> "SCANNING"
                }
                hudView.updateScan(crop, file.name ?: "", tag, bestSim)

                items.add(PhotoItem(file, emb))
                if ((idx + 1) % 5 == 0 || idx == imageFiles.lastIndex) {
                    appendLog("已辨識 ${idx + 1}/${imageFiles.size}")
                }
            }

            val unknownIndices = ArrayList<Int>()
            val unknownEmbeddings = ArrayList<FloatArray>()
            val matchedFolders = Array(items.size) { LinkedHashSet<String>() }
            var knownHitsCount = 0
            var noFaceCount = 0

            items.forEachIndexed { i, item ->
                val emb = item.emb
                if (emb == null) {
                    matchedFolders[i].add("No_Face")
                    noFaceCount++
                } else {
                    val hits = knownDb.filter { (_, refVec) -> engine.cosineSim(emb, refVec) >= 0.45f }
                    if (hits.isNotEmpty()) {
                        hits.forEach { (name, _) -> matchedFolders[i].add(name) }
                        knownHitsCount++
                    } else {
                        unknownIndices.add(i)
                        unknownEmbeddings.add(emb)
                    }
                }
            }

            val clusterCodes = LinkedHashSet<String>()
            if (unknownEmbeddings.isNotEmpty()) {
                val clusterIds = engine.clusterUnknown(unknownEmbeddings, 0.48f)
                clusterIds.forEachIndexed { k, cid ->
                    val folderCode = engine.indexToCode(cid)
                    clusterCodes.add(folderCode)
                    matchedFolders[unknownIndices[k]].add(folderCode)
                }
            }

            var movedCount = 0
            withContext(Dispatchers.IO) {
                items.forEachIndexed { i, item ->
                    val ok = engine.moveFileToFolders(
                        context = this@MainActivity,
                        sourceDoc = item.doc,
                        sourceParentDoc = inputDir,
                        outputRootDoc = outputDir,
                        targetFolders = matchedFolders[i]
                    )
                    if (ok) movedCount++
                }
            }

            hudView.setScanning(false)
            appendLog(
                "移動整理完成！總計 ${imageFiles.size} 張｜已移動 $movedCount 張｜已知命中 $knownHitsCount｜未知群 ${clusterCodes.size} 組｜No_Face $noFaceCount"
            )
        }
    }

    private fun cropFaceThumbnail(src: Bitmap, face: DetectedFace): Bitmap {
        val padW = (face.right - face.left) * 0.2f
        val padH = (face.bottom - face.top) * 0.2f
        val left = max(0, (face.left - padW).toInt())
        val top = max(0, (face.top - padH).toInt())
        val right = min(src.width, (face.right + padW).toInt())
        val bottom = min(src.height, (face.bottom + padH).toInt())
        val w = max(1, right - left)
        val h = max(1, bottom - top)
        val cropped = Bitmap.createBitmap(src, left, top, w, h)
        return Bitmap.createScaledBitmap(cropped, 220, 220, true).also {
            if (it != cropped) cropped.recycle()
        }
    }

    private fun buildKnownEmbeddings(knownUri: Uri?): List<Pair<String, FloatArray>> {
        if (knownUri == null) return emptyList()
        val root = DocumentFile.fromTreeUri(this, knownUri) ?: return emptyList()
        val result = ArrayList<Pair<String, FloatArray>>()

        for (child in root.listFiles()) {
            if (!child.isDirectory) continue
            val personName = child.name ?: continue
            if (personName.startsWith("範例")) continue
            val vecs = ArrayList<FloatArray>()
            for (img in child.listFiles()) {
                if (!img.isFile) continue
                val bmp = engine.decodeScaledBitmap(img.uri) ?: continue
                val faces = engine.detectFaces(bmp)
                val largest = faces.maxByOrNull { it.right - it.left }
                val emb = largest?.let { engine.extractEmbedding(bmp, it) }
                bmp.recycle()
                if (emb != null) vecs.add(emb)
            }
            if (vecs.isNotEmpty()) {
                val dim = vecs.first().size
                val avg = FloatArray(dim)
                for (v in vecs) for (d in 0 until dim) avg[d] += v[d]
                for (d in 0 until dim) avg[d] /= vecs.size
                result.add(personName to engine.l2Normalize(avg))
            }
        }
        return result
    }

    private fun appendLog(msg: String) {
        logText.append("$msg\n")
    }

    override fun onDestroy() {
        hudView.stopAnimation()
        engine.close()
        super.onDestroy()
    }
}

class FaceHudView(context: Context) : View(context) {

    private var currentThumb: Bitmap? = null
    private var fileLabel: String = "IDLE"
    private var statusTag: String = "READY"
    private var similarity: Float = 0f
    private var scanProgress: Float = 0f
    private var isScanning: Boolean = false

    private val bgPaint = Paint().apply { color = Color.parseColor("#080C12") }
    private val gridPaint = Paint().apply {
        color = Color.parseColor("#1B2B3A")
        strokeWidth = 2f
    }
    private val bracketPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#00F0FF")
        strokeWidth = 6f
        style = Paint.Style.STROKE
    }
    private val scanLinePaint = Paint().apply {
        color = Color.parseColor("#9900F0FF")
        strokeWidth = 4f
    }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#00F0FF")
        textSize = 30f
        typeface = Typeface.MONOSPACE
    }
    private val subTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#C9D1D9")
        textSize = 24f
        typeface = Typeface.MONOSPACE
    }

    private val animator = ValueAnimator.ofFloat(0f, 1f).apply {
        duration = 1200L
        repeatCount = ValueAnimator.INFINITE
        interpolator = LinearInterpolator()
        addUpdateListener {
            scanProgress = it.animatedValue as Float
            invalidate()
        }
    }

    fun setScanning(scanning: Boolean) {
        isScanning = scanning
        if (scanning && !animator.isRunning) animator.start()
        if (!scanning && animator.isRunning) animator.cancel()
        invalidate()
    }

    fun updateScan(thumb: Bitmap?, fileName: String, tag: String, sim: Float) {
        currentThumb?.recycle()
        currentThumb = thumb
        fileLabel = fileName
        statusTag = tag
        similarity = sim
        bracketPaint.color = when {
            tag.startsWith("MATCH") -> Color.parseColor("#3FB950")
            tag == "NO_FACE" -> Color.parseColor("#F85149")
            else -> Color.parseColor("#00F0FF")
        }
        textPaint.color = bracketPaint.color
        invalidate()
    }

    fun stopAnimation() {
        animator.cancel()
        currentThumb?.recycle()
        currentThumb = null
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        canvas.drawRect(0f, 0f, w, h, bgPaint)

        val step = 48f
        var x = 0f
        while (x < w) {
            canvas.drawLine(x, 0f, x, h, gridPaint)
            x += step
        }
        var y = 0f
        while (y < h) {
            canvas.drawLine(0f, y, w, y, gridPaint)
            y += step
        }

        val boxSize = min(h - 70f, 260f)
        val boxLeft = 28f
        val boxTop = (h - boxSize) * 0.5f + 10f
        val boxRect = RectF(boxLeft, boxTop, boxLeft + boxSize, boxTop + boxSize)

        currentThumb?.let { bmp ->
            canvas.drawBitmap(bmp, null, boxRect, null)
        }
        drawCornerBrackets(canvas, boxRect, 32f)

        if (isScanning) {
            val lineY = boxRect.top + boxRect.height() * scanProgress
            canvas.drawLine(boxRect.left, lineY, boxRect.right, lineY, scanLinePaint)
        }

        val infoX = boxRect.right + 28f
        canvas.drawText("TARGET // $statusTag", infoX, boxTop + 36f, textPaint)
        canvas.drawText("SIM    // ${"%.2f".format(similarity)}", infoX, boxTop + 84f, subTextPaint)
        canvas.drawText("FILE   // ${fileLabel.take(22)}", infoX, boxTop + 132f, subTextPaint)
        canvas.drawText("MODE   // SAF MOVE", infoX, boxTop + 180f, subTextPaint)
    }

    private fun drawCornerBrackets(canvas: Canvas, rect: RectF, len: Float) {
        canvas.drawLine(rect.left, rect.top, rect.left + len, rect.top, bracketPaint)
        canvas.drawLine(rect.left, rect.top, rect.left, rect.top + len, bracketPaint)

        canvas.drawLine(rect.right, rect.top, rect.right - len, rect.top, bracketPaint)
        canvas.drawLine(rect.right, rect.top, rect.right, rect.top + len, bracketPaint)

        canvas.drawLine(rect.left, rect.bottom, rect.left + len, rect.bottom, bracketPaint)
        canvas.drawLine(rect.left, rect.bottom, rect.left, rect.bottom - len, bracketPaint)

        canvas.drawLine(rect.right, rect.bottom, rect.right - len, rect.bottom, bracketPaint)
        canvas.drawLine(rect.right, rect.bottom, rect.right, rect.bottom - len, bracketPaint)
    }
}