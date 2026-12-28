package com.example.engine

import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest

/**
 * Transformer model configuration shared across .axmq / .axmckpt and .gguf v3 formats.
 */
data class ModelConfig(
    val name: String = "axm-x1-nano",
    val architecture: String = "llama",
    val vocabSize: Int,
    val dim: Int,
    val hiddenDim: Int,
    val nLayers: Int,
    val nHeads: Int,
    val nKvHeads: Int,
    val maxSeqLen: Int,
    val ropeTheta: Float = 10000f,
    val ropeLayout: RopeLayout = RopeLayout.SPLIT_HALF,
    val normEps: Float = 1e-5f,
    val quantType: DType = DType.F32,
) {
    val headDim: Int get() = dim / nHeads
    val kvDim: Int get() = nKvHeads * headDim
}

/**
 * Embedded BPE vocabulary & merge table stored inside .axmq / .axmckpt / .axmtok / .gguf.
 * Enforces exact special token IDs:
 *   0=<|pad|>, 1=<|bos|>, 2=<|eos|>, 3=<|user|>, 4=<|assistant|>
 */
data class BpeVocab(
    val tokens: List<String>,
    val scores: FloatArray,
    val merges: List<Pair<String, String>>,
    val padId: Int = BpeTokenizer.PAD_ID,
    val bosId: Int = BpeTokenizer.BOS_ID,
    val eosId: Int = BpeTokenizer.EOS_ID,
    val userId: Int = BpeTokenizer.USER_ID,
    val assistantId: Int = BpeTokenizer.ASSISTANT_ID,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is BpeVocab) return false
        return tokens == other.tokens &&
            scores.contentEquals(other.scores) &&
            merges == other.merges &&
            padId == other.padId &&
            bosId == other.bosId &&
            eosId == other.eosId &&
            userId == other.userId &&
            assistantId == other.assistantId
    }

    override fun hashCode(): Int {
        var r = tokens.hashCode()
        r = 31 * r + scores.contentHashCode()
        r = 31 * r + merges.hashCode()
        return r
    }
}

/**
 * Full in-memory Transformer model container independent of disk format.
 */
data class AxmModel(
    val config: ModelConfig,
    val vocab: BpeVocab,
    val tensors: List<AxmTensor>,
    val sourceFormat: String = "AXMQ",
    val sha256Hex: String = "",
    val fileSizeBytes: Long = 0L,
) {
    private val tensorMap: Map<String, AxmTensor> by lazy { tensors.associateBy { it.name } }

    fun tensor(name: String): AxmTensor = tensorMap[name]
        ?: error("Missing required tensor '$name' in model '${config.name}'")

    fun hasTensor(name: String): Boolean = tensorMap.containsKey(name)

    val totalParameters: Long get() = tensors.sumOf { it.elementCount.toLong() }
    val totalWeightBytes: Long get() = tensors.sumOf { it.byteSize.toLong() }

    fun estimatedRamMb(ctxLen: Int = config.maxSeqLen): Double {
        val kvBytes = 2.0 * config.nLayers * ctxLen * config.kvDim * 4.0
        val scratchBytes = 1024.0 * 1024.0 * 2.0
        return (totalWeightBytes + kvBytes + scratchBytes) / (1024.0 * 1024.0)
    }

    fun requantize(target: DType): AxmModel {
        val converted = tensors.map { t ->
            // Keep 1D RMSNorm weights in F32 for numerical stability; quantize 2D matrices
            val q = if (t.shape.size == 1 && target != DType.F16) DType.F32 else target
            t.requantize(q)
        }
        return copy(
            config = config.copy(quantType = target),
            tensors = converted,
        )
    }
}

/**
 * Native AXMQ / AXMCKPT binary codec (v2, backward-compatible with v1):
 *  - Magic "AXMQ" (4 bytes)
 *  - Version u32 (2)
 *  - Architecture config header (including ropeLayout flag)
 *  - Embedded BPE vocabulary & merge slab (including exact special IDs 0..4)
 *  - 64-byte aligned tensor directory & raw quantized tensor slab
 *  - Trailing 32-byte SHA-256 integrity checksum verified on every load
 */
object AxmqCodec {
    private val MAGIC = byteArrayOf('A'.code.toByte(), 'X'.code.toByte(), 'M'.code.toByte(), 'Q'.code.toByte())
    private const val VERSION_V1 = 1
    private const val VERSION_V2 = 2
    private const val ALIGNMENT = 64

    fun encode(model: AxmModel): ByteArray {
        val nameBytes = model.config.name.toByteArray(Charsets.UTF_8)
        val archBytes = model.config.architecture.toByteArray(Charsets.UTF_8)

        val body = ByteArrayOutputStream()
        fun writeBytes(b: ByteArray) = body.write(b)
        fun writeInt(v: Int) = body.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v).array())
        fun writeLong(v: Long) = body.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(v).array())
        fun writeFloat(v: Float) = body.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putFloat(v).array())
        fun writeStr(s: String) {
            val bytes = s.toByteArray(Charsets.UTF_8)
            writeInt(bytes.size)
            writeBytes(bytes)
        }
        fun align64() {
            val rem = body.size() % ALIGNMENT
            if (rem != 0) body.write(ByteArray(ALIGNMENT - rem))
        }

        // Magic + version
        writeBytes(MAGIC)
        writeInt(VERSION_V2)

        // Architecture config
        writeInt(nameBytes.size); writeBytes(nameBytes)
        writeInt(archBytes.size); writeBytes(archBytes)
        writeInt(model.config.vocabSize)
        writeInt(model.config.dim)
        writeInt(model.config.hiddenDim)
        writeInt(model.config.nLayers)
        writeInt(model.config.nHeads)
        writeInt(model.config.nKvHeads)
        writeInt(model.config.maxSeqLen)
        writeFloat(model.config.ropeTheta)
        writeInt(model.config.ropeLayout.id)
        writeFloat(model.config.normEps)
        writeInt(model.config.quantType.id)

        // Embedded BPE vocabulary slab
        writeInt(model.vocab.tokens.size)
        writeInt(model.vocab.padId)
        writeInt(model.vocab.bosId)
        writeInt(model.vocab.eosId)
        writeInt(model.vocab.userId)
        writeInt(model.vocab.assistantId)
        for (i in model.vocab.tokens.indices) {
            writeStr(model.vocab.tokens[i])
            writeFloat(model.vocab.scores.getOrElse(i) { 0f })
        }
        writeInt(model.vocab.merges.size)
        for ((a, b) in model.vocab.merges) {
            writeStr(a)
            writeStr(b)
        }

        // Tensor descriptor table
        writeInt(model.tensors.size)
        val dataOffsets = LongArray(model.tensors.size)
        var runningOffset = 0L
        for (i in model.tensors.indices) {
            val t = model.tensors[i]
            val pad = ((ALIGNMENT - (runningOffset % ALIGNMENT)) % ALIGNMENT)
            runningOffset += pad
            dataOffsets[i] = runningOffset
            writeStr(t.name)
            writeInt(t.dtype.id)
            writeInt(t.shape.size)
            for (d in t.shape) writeInt(d)
            writeLong(dataOffsets[i])
            writeLong(t.rawBytes.size.toLong())
            runningOffset += t.rawBytes.size.toLong()
        }

        // 64-byte aligned tensor payload slab
        align64()
        val slabStart = body.size()
        for (i in model.tensors.indices) {
            val targetPos = slabStart + dataOffsets[i].toInt()
            val cur = body.size()
            if (targetPos > cur) body.write(ByteArray(targetPos - cur))
            writeBytes(model.tensors[i].rawBytes)
        }

        val payload = body.toByteArray()
        val sha256 = MessageDigest.getInstance("SHA-256").digest(payload)
        return payload + sha256
    }

    fun decode(bytes: ByteArray): AxmModel {
        require(bytes.size > 40) { "Invalid AXMQ file: too small (${bytes.size} bytes)" }
        val payloadEnd = bytes.size - 32
        val payload = bytes.copyOfRange(0, payloadEnd)
        val expectedHash = bytes.copyOfRange(payloadEnd, bytes.size)
        val actualHash = MessageDigest.getInstance("SHA-256").digest(payload)
        require(expectedHash.contentEquals(actualHash)) {
            "AXMQ SHA-256 integrity check FAILED — file may be corrupted or tampered"
        }

        val buf = ByteBuffer.wrap(payload).order(ByteOrder.LITTLE_ENDIAN)
        val magic = ByteArray(4)
        buf.get(magic)
        require(magic.contentEquals(MAGIC)) { "Invalid AXMQ magic header" }
        val version = buf.int
        require(version == VERSION_V1 || version == VERSION_V2) { "Unsupported AXMQ version: $version" }

        fun readStr(): String {
            val len = buf.int
            require(len in 0..1_000_000) { "Invalid string length: $len" }
            val b = ByteArray(len)
            buf.get(b)
            return String(b, Charsets.UTF_8)
        }

        val name = readStr()
        val arch = readStr()
        val vocabSize = buf.int
        val dim = buf.int
        val hiddenDim = buf.int
        val nLayers = buf.int
        val nHeads = buf.int
        val nKvHeads = buf.int
        val maxSeqLen = buf.int
        val ropeTheta = buf.float
        val ropeLayout = if (version >= VERSION_V2) RopeLayout.fromId(buf.int) else RopeLayout.SPLIT_HALF
        val normEps = buf.float
        val quantType = DType.fromId(buf.int)

        val config = ModelConfig(
            name = name,
            architecture = arch,
            vocabSize = vocabSize,
            dim = dim,
            hiddenDim = hiddenDim,
            nLayers = nLayers,
            nHeads = nHeads,
            nKvHeads = nKvHeads,
            maxSeqLen = maxSeqLen,
            ropeTheta = ropeTheta,
            ropeLayout = ropeLayout,
            normEps = normEps,
            quantType = quantType,
        )

        val tokenCount = buf.int
        val padId: Int
        val bosId: Int
        val eosId: Int
        val userId: Int
        val assistantId: Int
        if (version >= VERSION_V2) {
            padId = buf.int
            bosId = buf.int
            eosId = buf.int
            userId = buf.int
            assistantId = buf.int
        } else {
            bosId = buf.int
            eosId = buf.int
            padId = buf.int
            userId = BpeTokenizer.USER_ID
            assistantId = BpeTokenizer.ASSISTANT_ID
        }

        val tokens = ArrayList<String>(tokenCount)
        val scores = FloatArray(tokenCount)
        for (i in 0 until tokenCount) {
            tokens.add(readStr())
            scores[i] = buf.float
        }
        val mergeCount = buf.int
        val merges = ArrayList<Pair<String, String>>(mergeCount)
        for (i in 0 until mergeCount) {
            merges.add(readStr() to readStr())
        }

        val tensorCount = buf.int
        data class Desc(val name: String, val dtype: DType, val shape: IntArray, val offset: Long, val size: Long)
        val descs = ArrayList<Desc>(tensorCount)
        for (i in 0 until tensorCount) {
            val tName = readStr()
            val dtype = DType.fromId(buf.int)
            val ndims = buf.int
            val shape = IntArray(ndims) { buf.int }
            val offset = buf.long
            val size = buf.long
            descs.add(Desc(tName, dtype, shape, offset, size))
        }

        val rem = buf.position() % ALIGNMENT
        if (rem != 0) buf.position(buf.position() + (ALIGNMENT - rem))
        val slabStart = buf.position()

        val tensors = descs.map { d ->
            val start = slabStart + d.offset.toInt()
            val end = start + d.size.toInt()
            AxmTensor(
                name = d.name,
                shape = d.shape,
                dtype = d.dtype,
                rawBytes = payload.copyOfRange(start, end),
            )
        }

        return AxmModel(
            config = config,
            vocab = BpeVocab(tokens, scores, merges, padId, bosId, eosId, userId, assistantId),
            tensors = tensors,
            sourceFormat = "AXMQ v$version",
            sha256Hex = actualHash.toHex(),
            fileSizeBytes = bytes.size.toLong(),
        )
    }

    fun ByteArray.toHex(): String = joinToString("") { "%02x".format(it) }
}
