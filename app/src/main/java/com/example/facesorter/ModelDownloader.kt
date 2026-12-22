package com.example.facesorter

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

data class ModelSpec(
    val fileName: String,
    val downloadUrl: String,
    val expectedSha256: String? = null // 建議填上小寫 hex，避免抓到損毀檔
)

class ModelDownloader(private val context: Context) {

    fun modelsDir(): File = File(context.filesDir, "models").apply { mkdirs() }

    fun isReady(specs: List<ModelSpec>): Boolean =
        specs.all { spec ->
            val f = File(modelsDir(), spec.fileName)
            f.exists() && f.length() > 0L && verifySha256(f, spec.expectedSha256)
        }

    suspend fun ensureModelsDownloaded(
        specs: List<ModelSpec>,
        onProgress: (fileName: String, downloadedBytes: Long, totalBytes: Long) -> Unit
    ): Map<String, File> = withContext(Dispatchers.IO) {
        val result = LinkedHashMap<String, File>()
        val dir = modelsDir()

        for (spec in specs) {
            val target = File(dir, spec.fileName)
            if (target.exists() && target.length() > 0L && verifySha256(target, spec.expectedSha256)) {
                onProgress(spec.fileName, target.length(), target.length())
                result[spec.fileName] = target
                continue
            }

            val temp = File(dir, "${spec.fileName}.download")
            if (temp.exists()) temp.delete()

            val conn = (URL(spec.downloadUrl).openConnection() as HttpURLConnection).apply {
                connectTimeout = 15_000
                readTimeout = 60_000
                instanceFollowRedirects = true
            }

            try {
                conn.connect()
                if (conn.responseCode !in 200..299) {
                    error("下載 ${spec.fileName} 失敗，HTTP ${conn.responseCode}")
                }

                val total = conn.contentLengthLong
                var downloaded = 0L

                conn.inputStream.use { input ->
                    FileOutputStream(temp).use { output ->
                        val buf = ByteArray(64 * 1024)
                        while (true) {
                            val read = input.read(buf)
                            if (read <= 0) break
                            output.write(buf, 0, read)
                            downloaded += read
                            onProgress(spec.fileName, downloaded, total)
                        }
                        output.fd.sync()
                    }
                }

                if (!verifySha256(temp, spec.expectedSha256)) {
                    temp.delete()
                    error("${spec.fileName} SHA-256 校驗失敗")
                }

                if (target.exists()) target.delete()
                if (!temp.renameTo(target)) {
                    error("無法寫入 ${target.absolutePath}")
                }
                result[spec.fileName] = target
            } finally {
                conn.disconnect()
                if (temp.exists()) temp.delete()
            }
        }
        result
    }

    private fun verifySha256(file: File, expectedHex: String?): Boolean {
        if (expectedHex.isNullOrBlank()) return true
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buf = ByteArray(64 * 1024)
            while (true) {
                val read = input.read(buf)
                if (read <= 0) break
                digest.update(buf, 0, read)
            }
        }
        val actual = digest.digest().joinToString("") { "%02x".format(it) }
        return actual.equals(expectedHex.trim(), ignoreCase = true)
    }
}