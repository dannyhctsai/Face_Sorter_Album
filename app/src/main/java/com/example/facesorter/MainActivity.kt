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

    private enum class PickTarget { MODELS, KNOWN, INPUT, OUTPUT }

    private companion object {
        const val PREFS_NAME = "face_sorter_prefs"
        const val KEY_MODELS_URI = "models_uri"
        const val KEY_KNOWN_URI = "known_uri"
        const val KEY_INPUT_URI = "input_uri"
        const val KEY_OUTPUT_URI = "output_uri"

        const val DET_MODEL_NAME = "det_10g.onnx"
        val REC_MODEL_CANDIDATES = listOf("w600k_r50.onnx", "w600k_mbf.onnx")
    }

    private var currentTarget: PickTarget? = null
    private var modelsUri: Uri? = null
    private var knownUri: Uri? = null
    private var inputUri: Uri? = null
    private var outputUri: Uri? = null

    private lateinit var statusText: TextView
    private lateinit var hudView: FaceHudView
    private lateinit var logText: TextView
    private lateinit var engine: FaceSorterEngine
	private lateinit var btnCreateTemplate: Button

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
            PickTarget.MODELS -> {
                modelsUri = uri
                prefs.edit().putString(KEY_MODELS_URI, uri.toString()).apply()
                importModelsFromTree(uri)
            }
            PickTarget.KNOWN -> {
				knownUri = uri
				prefs.edit().putString(KEY_KNOWN_URI, uri.toString()).apply()
				updateTemplateButtonVisibility()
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
        checkLocalModels()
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

        addBtn("0. 選擇模型資料夾並匯入私有空間") {
			currentTarget = PickTarget.MODELS
			folderPicker.launch(modelsUri)
		}
		addBtn("1. 選擇 KnownFaces 資料夾（可略過）") {
			currentTarget = PickTarget.KNOWN
			folderPicker.launch(knownUri)
		}
		btnCreateTemplate = Button(this).apply {
			text = "在 KnownFaces 內建立範本"
			visibility = View.GONE
			setOnClickListener { createKnownFacesTemplate() }
		}
		root.addView(btnCreateTemplate)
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
                460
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
        updateTemplateButtonVisibility()
		checkLocalModels()
		refreshFolderSummary()
		
    }

    private fun restoreSavedUris() {
		val prefs = getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
		modelsUri = prefs.getString(KEY_MODELS_URI, null)?.let(Uri::parse)
		knownUri = prefs.getString(KEY_KNOWN_URI, null)?.let(Uri::parse)
		inputUri = prefs.getString(KEY_INPUT_URI, null)?.let(Uri::parse)
		outputUri = prefs.getString(KEY_OUTPUT_URI, null)?.let(Uri::parse)
	}
	
	

    private fun importModelsFromTree(treeUri: Uri) {
        lifecycleScope.launch {
            appendLog("匯入模型至私有空間中...")
            val result = withContext(Dispatchers.IO) {
                runCatching { copyModelsToPrivateDir(treeUri) }
            }
            val pair = result.getOrNull()
            if (pair != null) {
                appendLog("模型匯入完成：${pair.first.name}, ${pair.second.name}")
            } else {
                appendLog("模型匯入失敗：請確認資料夾內有 $DET_MODEL_NAME 與辨識模型")
            }
            checkLocalModels()
        }
    }

    private fun copyModelsToPrivateDir(treeUri: Uri): Pair<File, File>? {
        val tree = DocumentFile.fromTreeUri(this, treeUri) ?: return null
        val targetDir = File(filesDir, "models").apply { mkdirs() }

        val detDoc = tree.findFile(DET_MODEL_NAME)
        val recDoc = REC_MODEL_CANDIDATES.mapNotNull { tree.findFile(it) }.firstOrNull { it.isFile }
        if (detDoc == null || !detDoc.isFile || recDoc == null) return null

        val detOut = copyDocIfChanged(detDoc, File(targetDir, DET_MODEL_NAME)) ?: return null
        val recName = recDoc.name ?: REC_MODEL_CANDIDATES.first()
        val recOut = copyDocIfChanged(recDoc, File(targetDir, recName)) ?: return null
        return detOut to recOut
    }

    private fun copyDocIfChanged(doc: DocumentFile, outFile: File): File? {
        val docLen = doc.length()
        if (outFile.exists() && outFile.length() > 0L && (docLen <= 0L || outFile.length() == docLen)) {
            return outFile
        }
        val tmpFile = File(outFile.parentFile, "${outFile.name}.tmp")
        return try {
            contentResolver.openInputStream(doc.uri)?.use { input ->
                tmpFile.outputStream().use { output -> input.copyTo(output) }
            } ?: return null
            if (tmpFile.length() <= 0L) {
                tmpFile.delete()
                return null
            }
            if (outFile.exists()) outFile.delete()
            if (tmpFile.renameTo(outFile)) outFile else null
        } catch (_: Exception) {
            tmpFile.delete()
            null
        }
    }

    /**
     * 只回傳 app 私有目錄內已驗證的模型檔，避免在 Scoped Storage 下直接將 Download 路徑交給 ORT。
     */
    private fun resolvePrivateModelFiles(): Pair<File, File>? {
        val dir = File(filesDir, "models")
        val det = File(dir, DET_MODEL_NAME)
        val rec = REC_MODEL_CANDIDATES.map { File(dir, it) }.firstOrNull { it.exists() && it.length() > 0L }
        return if (det.exists() && det.length() > 0L && rec != null) {
            det to rec
        } else {
            null
        }
    }

    private fun checkLocalModels() {
        val pair = resolvePrivateModelFiles()
        statusText.text = if (pair != null) {
            "模型就緒（私有空間）\nDET: ${pair.first.name} | REC: ${pair.second.name}"
        } else {
            "尚未匯入模型！請按「0. 選擇模型資料夾並匯入私有空間」"
        }
    }
	
	private fun updateTemplateButtonVisibility() {
		btnCreateTemplate.visibility = if (knownUri != null) View.VISIBLE else View.GONE
	}

    private fun createKnownFacesTemplate() {
		val kUri = knownUri ?: run {
			appendLog("請先完成「1. 選擇 KnownFaces 資料夾」")
			updateTemplateButtonVisibility()
			return
		}

		val knownDir = DocumentFile.fromTreeUri(this, kUri)
		if (knownDir == null || !knownDir.exists() || !knownDir.isDirectory) {
			appendLog("無法開啟 KnownFaces 資料夾，請重新選擇")
			return
		}
		if (!knownDir.canWrite()) {
			appendLog("KnownFaces 資料夾沒有寫入權限，請重新授權")
			return
		}

		if (knownDir.findFile("範例_請改名") == null) {
			val created = knownDir.createDirectory("範例_請改名")
			if (created == null) {
				appendLog("建立範本資料夾失敗")
				return
			}
		}

		appendLog("已在 KnownFaces 內建立「範例_請改名」範本，放入 2～5 張清晰人臉照後即可重新辨識")
	}

    private fun refreshFolderSummary() {
        logText.text = buildString {
            appendLine("Models URI: ${modelsUri ?: "未設定（僅使用已匯入私有模型）"}")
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
            appendLog("準備私有空間模型中...")

            val pair = withContext(Dispatchers.IO) {
                val existing = resolvePrivateModelFiles()
                if (existing != null) return@withContext existing
                val mUri = modelsUri ?: return@withContext null
                copyModelsToPrivateDir(mUri)
            }

            if (pair == null) {
                appendLog("錯誤：私有空間找不到模型，請先按「0. 選擇模型資料夾並匯入私有空間」")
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
                    val hits = knownDb
                        .map { (name, refVec) -> name to engine.cosineSim(emb, refVec) }
                        .filter { (_, sim) -> sim >= 0.45f }
                        .sortedByDescending { (_, sim) -> sim }
                    if (hits.isNotEmpty()) {
                        hits.forEach { (name, _) ->
                            matchedFolders[i].add(toOutputFolderName(name))
                        }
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
	
	private fun toOutputFolderName(knownPersonName: String): String {
		return if (knownPersonName.endsWith("o")) knownPersonName else "${knownPersonName}o"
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
        textSize = 24f
        typeface = Typeface.MONOSPACE
    }
    private val subTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#C9D1D9")
        textSize = 20f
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

        val boxSize = min(h - 48f, 240f)
        val boxLeft = 24f
        val boxTop = (h - boxSize) * 0.5f
        val boxRect = RectF(boxLeft, boxTop, boxLeft + boxSize, boxTop + boxSize)

        currentThumb?.let { bmp ->
            canvas.drawBitmap(bmp, null, boxRect, null)
        }
        drawCornerBrackets(canvas, boxRect, 32f)

        if (isScanning) {
            val lineY = boxRect.top + boxRect.height() * scanProgress
            canvas.drawLine(boxRect.left, lineY, boxRect.right, lineY, scanLinePaint)
        }

        val infoX = boxRect.right + 24f
        val maxChars = max(10, ((w - infoX - 24f) / 14f).toInt())
        val textStartY = boxTop + 36f
        canvas.drawText("TARGET // ${statusTag.take(maxChars)}", infoX, textStartY, textPaint)
        canvas.drawText("SIM    // ${"%.2f".format(similarity)}", infoX, textStartY + 42f, subTextPaint)
        canvas.drawText("FILE   // ${fileLabel.take(maxChars)}", infoX, textStartY + 84f, subTextPaint)
        canvas.drawText("MODE   // SAF MOVE", infoX, textStartY + 126f, subTextPaint)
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