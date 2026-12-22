package com.example.facesorter

import android.content.Intent
import android.net.Uri
import android.os.Bundle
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

class MainActivity : AppCompatActivity() {

    private enum class PickTarget { KNOWN, INPUT, OUTPUT }

    private var currentTarget: PickTarget? = null
    private var knownUri: Uri? = null
    private var inputUri: Uri? = null
    private var outputUri: Uri? = null

    private lateinit var statusText: TextView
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
            // 部分裝置或路徑不支援 persistable，當次仍可嘗試使用
        }

        when (currentTarget) {
            PickTarget.KNOWN -> knownUri = uri
            PickTarget.INPUT -> inputUri = uri
            PickTarget.OUTPUT -> outputUri = uri
            null -> Unit
        }
        refreshFolderSummary()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        engine = FaceSorterEngine(this)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(40, 64, 40, 40)
        }

        statusText = TextView(this).apply {
            textSize = 15f
            text = "檢查模型中..."
        }
        root.addView(statusText)

        fun addBtn(label: String, onClick: () -> Unit) {
            root.addView(Button(this).apply {
                text = label
                setOnClickListener { onClick() }
            })
        }

        addBtn("1. 選擇 KnownFaces 資料夾") {
            currentTarget = PickTarget.KNOWN
            folderPicker.launch(null)
        }
        addBtn("2. 選擇來源相簿資料夾") {
            currentTarget = PickTarget.INPUT
            folderPicker.launch(null)
        }
        addBtn("3. 選擇輸出資料夾") {
            currentTarget = PickTarget.OUTPUT
            folderPicker.launch(null)
        }
        addBtn("4. 驗證模型並開始整理") {
            runSortingTest()
        }

        logText = TextView(this).apply {
            textSize = 13f
            setPadding(0, 24, 0, 0)
        }
        val scroll = ScrollView(this).apply { addView(logText) }
        root.addView(scroll)

        setContentView(root)
        checkLocalModels()
    }

    private fun resolveModelFiles(): Pair<File, File>? {
        val searchDirs = listOf(
            File("/storage/emulated/0/Download/models"),
            File(filesDir, "models")
        )
        val recCandidates = listOf("w600k_mbf.onnx", "w600k_r50.onnx")

        for (dir in searchDirs) {
            val det = File(dir, "det_10g.onnx")
            val rec = recCandidates.map { File(dir, it) }.firstOrNull { it.exists() && it.length() > 0L }
            if (det.exists() && det.length() > 0L && rec != null) {
                return det to rec
            }
        }
        return null
    }

    private fun checkLocalModels() {
        val pair = resolveModelFiles()
        statusText.text = if (pair != null) {
            "模型就緒：\nDET: ${pair.first.absolutePath}\nREC: ${pair.second.absolutePath}"
        } else {
            "找不到模型！請確認 /storage/emulated/0/Download/models/ 內有 det_10g.onnx 與 w600k_mbf.onnx（或 w600k_r50.onnx）"
        }
    }

    private fun refreshFolderSummary() {
        logText.text = buildString {
            appendLine("KnownFaces: ${knownUri ?: "未選擇"}")
            appendLine("來源相簿: ${inputUri ?: "未選擇"}")
            appendLine("輸出資料夾: ${outputUri ?: "未選擇"}")
        }
    }

    private fun runSortingTest() {
        val inUri = inputUri
        val outUri = outputUri
        if (inUri == null || outUri == null) {
            appendLog("請先選擇「來源相簿資料夾」與「輸出資料夾」")
            return
        }

        lifecycleScope.launch {
            appendLog("準備模型檔案中...")
            val pairResult = withContext(Dispatchers.IO) {
                runCatching {
                    prepareModelsInPrivateDir(knownUri) ?: resolveModelFiles()
                }
            }
            val pair = pairResult.getOrNull()
            if (pair == null) {
                val reason = pairResult.exceptionOrNull()?.message
                appendLog("錯誤：無法準備模型檔案${if (reason != null) " ($reason)" else ""}")
                return@launch
            }

            appendLog("載入 ONNX Session 中...")
            val loadResult = withContext(Dispatchers.IO) {
                runCatching { engine.loadModelsFromFiles(pair.first, pair.second) }
            }
            if (loadResult.isFailure) {
                appendLog("模型載入失敗：${loadResult.exceptionOrNull()?.message}")
                return@launch
            }

            val inputDir = DocumentFile.fromTreeUri(this@MainActivity, inUri)
            val outputDir = DocumentFile.fromTreeUri(this@MainActivity, outUri)
            if (inputDir == null || outputDir == null) {
                appendLog("無法開啟 SAF 資料夾")
                return@launch
            }

            val imageFiles = withContext(Dispatchers.IO) {
                inputDir.listFiles().filter { f ->
                    f.isFile && (f.name?.lowercase()?.matches(Regex(".*\\.(jpg|jpeg|png|webp)$")) == true)
                }
            }
            appendLog("Session 載入成功！來源資料夾找到 ${imageFiles.size} 張圖片（下一步接 SCRFD 偵測輸出）")
			
			val knownDb = withContext(Dispatchers.IO) {
                buildKnownEmbeddings(knownUri)
            }
            appendLog("KnownFaces 建庫完成：${knownDb.size} 人")

            data class PhotoItem(val doc: DocumentFile, val emb: FloatArray?)
            val items = ArrayList<PhotoItem>()

            for ((idx, file) in imageFiles.withIndex()) {
                val bmp = withContext(Dispatchers.IO) { engine.decodeScaledBitmap(file.uri) }
                if (bmp == null) {
                    items.add(PhotoItem(file, null))
                    continue
                }
                val faces = withContext(Dispatchers.IO) { engine.detectFaces(bmp) }
                val bestEmb = withContext(Dispatchers.IO) {
                    val largest = faces.maxByOrNull { it.right - it.left }
                    largest?.let { engine.extractEmbedding(bmp, it) }
                }
                bmp.recycle()
                items.add(PhotoItem(file, bestEmb))
                if ((idx + 1) % 5 == 0 || idx == imageFiles.lastIndex) {
                    appendLog("已辨識 ${idx + 1}/${imageFiles.size}")
                }
            }

            // 未知人物收集並做連通分群（A..Z -> AA）
            val unknownIndices = ArrayList<Int>()
            val unknownEmbeddings = ArrayList<FloatArray>()
            val matchedFolders = Array(items.size) { LinkedHashSet<String>() }

            items.forEachIndexed { i, item ->
                val emb = item.emb
                if (emb == null) {
                    matchedFolders[i].add("No_Face")
                } else {
                    val hits = knownDb.filter { (_, refVec) -> engine.cosineSim(emb, refVec) >= 0.45f }
                    if (hits.isNotEmpty()) {
                        hits.forEach { (name, _) -> matchedFolders[i].add(name) }
                    } else {
                        unknownIndices.add(i)
                        unknownEmbeddings.add(emb)
                    }
                }
            }

            if (unknownEmbeddings.isNotEmpty()) {
                val clusterIds = engine.clusterUnknown(unknownEmbeddings, 0.48f)
                clusterIds.forEachIndexed { k, cid ->
                    val folderCode = engine.indexToCode(cid)
                    matchedFolders[unknownIndices[k]].add(folderCode)
                }
            }

            withContext(Dispatchers.IO) {
                items.forEachIndexed { i, item ->
                    for (folder in matchedFolders[i]) {
                        engine.copyFileToFolder(item.doc, outputDir, folder)
                    }
                }
            }
            appendLog("整理完成！共處理 ${imageFiles.size} 張照片")
        }
    }

    private fun appendLog(msg: String) {
        logText.append("$msg\n")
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
	
	private fun buildKnownEmbeddings(knownUri: Uri?): List<Pair<String, FloatArray>> {
        if (knownUri == null) return emptyList()
        val root = DocumentFile.fromTreeUri(this, knownUri) ?: return emptyList()
        val result = ArrayList<Pair<String, FloatArray>>()

        for (child in root.listFiles()) {
            if (!child.isDirectory) continue
            val personName = child.name ?: continue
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
	
    override fun onDestroy() {
        engine.close()
        super.onDestroy()
    }
}