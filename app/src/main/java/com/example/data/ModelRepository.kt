package com.example.data

import android.content.Context
import android.net.Uri
import com.example.engine.AxmModel
import com.example.engine.AxmqCodec
import com.example.engine.DType
import com.example.engine.GgufCodec
import com.example.engine.TrainConfig
import com.example.engine.TrainResult
import com.example.engine.TrainStepLog
import com.example.engine.TransformerTrainer
import java.io.File
import java.security.DigestInputStream
import java.security.MessageDigest
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

data class StoredModelInfo(
    val fileName: String,
    val format: String,
    val sizeBytes: Long,
    val sha256Short: String,
    val path: String,
)

/**
 * Zero-permission app-internal neural model storage + SAF Document URI import/export.
 * Installs pre-trained from-scratch AXM-X1 neural weights from `assets/models/` on first launch.
 */
class ModelRepository(private val context: Context) {

    private val modelsDir: File
        get() = File(context.filesDir, "models").apply { mkdirs() }

    fun loadBundledCorpus(): String =
        context.assets.open("corpus_tech.txt").bufferedReader(Charsets.UTF_8).use { it.readText() }

    fun ensureBundledModelsInstalled(): List<StoredModelInfo> {
        val assetModels = runCatching { context.assets.list("models")?.toList().orEmpty() }
            .getOrDefault(emptyList())
            .filter { it.endsWith(".axmq") || it.endsWith(".gguf") || it.endsWith(".axmckpt") }

        val legacyCache = File(modelsDir, "axm-x1-neuron-10m-q4_0.axmq")
        if (legacyCache.exists() && !assetModels.contains("axm-x1-neuron-10m-q4_0.axmq")) {
            legacyCache.delete()
        }

        for (name in assetModels) {
            val dst = File(modelsDir, name)
            runCatching {
                context.assets.open("models/$name").use { input ->
                    val assetBytes = input.readBytes()
                    if (!dst.exists() || dst.length() != assetBytes.size.toLong()) {
                        dst.writeBytes(assetBytes)
                    }
                }
            }
        }
        return listSavedModels()
    }

    fun listSavedModels(): List<StoredModelInfo> {
        val files = modelsDir.listFiles { f ->
            f.isFile && (f.name.endsWith(".axmq") || f.name.endsWith(".axmckpt") || f.name.endsWith(".gguf"))
        }?.sortedByDescending { it.lastModified() } ?: return emptyList()
        return files.map { f ->
            val fmt = when {
                f.name.endsWith(".axmckpt") -> "AXMCKPT v2"
                f.name.endsWith(".axmq") -> "AXMQ v2"
                else -> "GGUF v3"
            }
            StoredModelInfo(
                fileName = f.name,
                format = fmt,
                sizeBytes = f.length(),
                sha256Short = sha256Short(f),
                path = f.absolutePath,
            )
        }
    }

    suspend fun saveModelBytes(fileName: String, bytes: ByteArray): File = withContext(Dispatchers.IO) {
        val safeName = fileName.replace(Regex("[^a-zA-Z0-9._-]"), "_")
        val target = File(modelsDir, safeName)
        target.writeBytes(bytes)
        target
    }

    suspend fun loadModelFile(path: String): AxmModel = withContext(Dispatchers.IO) {
        val bytes = File(path).readBytes()
        decodeAuto(bytes, path)
    }

    suspend fun importModelFromUri(uri: Uri, displayName: String?): Pair<File, AxmModel> = withContext(Dispatchers.IO) {
        val bytes = context.contentResolver.openInputStream(uri)?.use { it.readBytes() }
            ?: error("Could not open selected model document")
        val model = decodeAuto(bytes, displayName ?: "imported.axmq")
        val ext = if (model.sourceFormat.startsWith("GGUF")) "gguf" else "axmq"
        val cleanName = (displayName ?: "imported_${model.config.name}.$ext")
            .replace(Regex("[^a-zA-Z0-9._-]"), "_")
        val out = saveModelBytes(cleanName, bytes)
        out to model
    }

    suspend fun exportModelToUri(uri: Uri, bytes: ByteArray) = withContext(Dispatchers.IO) {
        context.contentResolver.openOutputStream(uri)?.use { it.write(bytes) }
            ?: error("Could not write to export destination")
    }

    suspend fun encodeModel(model: AxmModel, targetFormat: String, targetQuant: DType): ByteArray =
        withContext(Dispatchers.Default) {
            val requant = model.requantize(targetQuant)
            if (targetFormat.equals("GGUF", ignoreCase = true)) GgufCodec.encode(requant)
            else AxmqCodec.encode(requant)
        }

    suspend fun trainQuickStarter(
        corpus: String,
        cfg: TrainConfig,
        onProgress: (TrainStepLog) -> Unit,
        isCancelled: () -> Boolean,
    ): TrainResult = withContext(Dispatchers.Default) {
        TransformerTrainer.train(corpus, cfg, onProgress, isCancelled)
    }

    fun deleteModel(fileName: String) {
        val f = File(modelsDir, fileName)
        if (f.exists() && f.canonicalPath.startsWith(modelsDir.canonicalPath)) {
            f.delete()
        }
    }

    private fun decodeAuto(bytes: ByteArray, nameHint: String): AxmModel {
        val isAxmq = bytes.size >= 4 &&
            bytes[0] == 'A'.code.toByte() && bytes[1] == 'X'.code.toByte() &&
            bytes[2] == 'M'.code.toByte() && bytes[3] == 'Q'.code.toByte()
        val isGguf = bytes.size >= 4 &&
            bytes[0] == 'G'.code.toByte() && bytes[1] == 'G'.code.toByte() &&
            bytes[2] == 'U'.code.toByte() && bytes[3] == 'F'.code.toByte()
        return when {
            isAxmq -> AxmqCodec.decode(bytes)
            isGguf -> GgufCodec.decode(bytes)
            nameHint.endsWith(".gguf", ignoreCase = true) -> GgufCodec.decode(bytes)
            else -> AxmqCodec.decode(bytes)
        }
    }

    private fun sha256Short(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { fis ->
            val dis = DigestInputStream(fis, digest)
            val buf = ByteArray(8192)
            while (dis.read(buf) >= 0) {
                // streaming digest
            }
        }
        return digest.digest().take(6).joinToString("") { "%02x".format(it) }
    }
}
