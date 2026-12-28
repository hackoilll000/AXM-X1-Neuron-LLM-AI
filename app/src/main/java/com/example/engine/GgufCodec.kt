package com.example.engine

import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Full GGUF v3 binary Reader & Writer implemented in pure Kotlin with zero external libraries.
 * Auto-selects and persists RoPE layout (`$arch.rope.layout`) and special token IDs.
 */
object GgufCodec {
    private const val GGUF_MAGIC = 0x46554747 // "GGUF" little-endian
    private const val GGUF_VERSION = 3
    private const val ALIGNMENT = 32

    private const val TYPE_UINT8 = 0
    private const val TYPE_INT8 = 1
    private const val TYPE_UINT16 = 2
    private const val TYPE_INT16 = 3
    private const val TYPE_UINT32 = 4
    private const val TYPE_INT32 = 5
    private const val TYPE_FLOAT32 = 6
    private const val TYPE_BOOL = 7
    private const val TYPE_STRING = 8
    private const val TYPE_ARRAY = 9
    private const val TYPE_UINT64 = 10
    private const val TYPE_INT64 = 11
    private const val TYPE_FLOAT64 = 12

    fun encode(model: AxmModel): ByteArray {
        val out = ByteArrayOutputStream()
        fun u32(v: Int) = out.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v).array())
        fun u64(v: Long) = out.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(v).array())
        fun f32(v: Float) = out.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putFloat(v).array())
        fun str(s: String) {
            val b = s.toByteArray(Charsets.UTF_8)
            u64(b.size.toLong())
            out.write(b)
        }
        fun kvStr(k: String, v: String) { str(k); u32(TYPE_STRING); str(v) }
        fun kvU32(k: String, v: Int) { str(k); u32(TYPE_UINT32); u32(v) }
        fun kvF32(k: String, v: Float) { str(k); u32(TYPE_FLOAT32); f32(v) }
        fun kvStrArray(k: String, items: List<String>) {
            str(k); u32(TYPE_ARRAY); u32(TYPE_STRING); u64(items.size.toLong())
            for (s in items) str(s)
        }
        fun kvF32Array(k: String, items: FloatArray) {
            str(k); u32(TYPE_ARRAY); u32(TYPE_FLOAT32); u64(items.size.toLong())
            for (v in items) f32(v)
        }

        val c = model.config
        val arch = c.architecture
        val mergeStrings = model.vocab.merges.map { "${it.first} ${it.second}" }
        val kvCount = 21L

        // Header
        u32(GGUF_MAGIC)
        u32(GGUF_VERSION)
        u64(model.tensors.size.toLong())
        u64(kvCount)

        // Standard Llama/GGUF metadata KV pairs + RoPE layout & special token IDs
        kvStr("general.architecture", arch)
        kvStr("general.name", c.name)
        kvU32("general.file_type", c.quantType.ggufTypeId)
        kvU32("$arch.vocab_size", c.vocabSize)
        kvU32("$arch.context_length", c.maxSeqLen)
        kvU32("$arch.embedding_length", c.dim)
        kvU32("$arch.feed_forward_length", c.hiddenDim)
        kvU32("$arch.block_count", c.nLayers)
        kvU32("$arch.attention.head_count", c.nHeads)
        kvU32("$arch.attention.head_count_kv", c.nKvHeads)
        kvF32("$arch.rope.freq_base", c.ropeTheta)
        kvStr("$arch.rope.layout", if (c.ropeInterleaved) "interleaved" else "split_half")
        kvF32("$arch.attention.layer_norm_rms_epsilon", c.normEps)
        kvU32("tokenizer.ggml.padding_token_id", model.vocab.padId)
        kvU32("tokenizer.ggml.bos_token_id", model.vocab.bosId)
        kvU32("tokenizer.ggml.eos_token_id", model.vocab.eosId)
        kvU32("tokenizer.axm.user_token_id", model.vocab.userId)
        kvU32("tokenizer.axm.assistant_token_id", model.vocab.assistantId)
        kvStrArray("tokenizer.ggml.tokens", model.vocab.tokens)
        kvF32Array("tokenizer.ggml.scores", model.vocab.scores)
        kvStrArray("tokenizer.ggml.merges", mergeStrings)

        // Tensor info descriptors (32-byte aligned offsets relative to data start)
        val offsets = LongArray(model.tensors.size)
        var running = 0L
        for (i in model.tensors.indices) {
            val t = model.tensors[i]
            val pad = (ALIGNMENT - (running % ALIGNMENT)) % ALIGNMENT
            running += pad
            offsets[i] = running
            str(t.name)
            u32(t.shape.size)
            for (d in t.shape.reversed()) u64(d.toLong())
            u32(t.dtype.ggufTypeId)
            u64(offsets[i])
            running += t.rawBytes.size.toLong()
        }

        val headerPad = (ALIGNMENT - (out.size() % ALIGNMENT)) % ALIGNMENT
        if (headerPad > 0) out.write(ByteArray(headerPad))
        val dataStart = out.size()

        for (i in model.tensors.indices) {
            val target = dataStart + offsets[i].toInt()
            val cur = out.size()
            if (target > cur) out.write(ByteArray(target - cur))
            out.write(model.tensors[i].rawBytes)
        }

        return out.toByteArray()
    }

    fun decode(bytes: ByteArray): AxmModel {
        require(bytes.size >= 24) { "Invalid GGUF file: too small (${bytes.size} bytes)" }
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val magic = buf.int
        require(magic == GGUF_MAGIC) {
            "Invalid GGUF magic: 0x${magic.toUInt().toString(16)} (expected 0x46554747)"
        }
        val version = buf.int
        require(version == GGUF_VERSION) { "Unsupported GGUF version: $version (expected 3)" }
        val tensorCount = buf.long.toInt()
        val kvCount = buf.long.toInt()

        fun readStr(): String {
            val len = buf.long.toInt()
            require(len in 0..10_000_000) { "Invalid GGUF string length: $len" }
            val b = ByteArray(len)
            buf.get(b)
            return String(b, Charsets.UTF_8)
        }

        fun readValue(type: Int): Any = when (type) {
            TYPE_UINT8 -> buf.get().toInt() and 0xFF
            TYPE_INT8 -> buf.get().toInt()
            TYPE_UINT16 -> buf.short.toInt() and 0xFFFF
            TYPE_INT16 -> buf.short.toInt()
            TYPE_UINT32 -> buf.int
            TYPE_INT32 -> buf.int
            TYPE_FLOAT32 -> buf.float
            TYPE_BOOL -> buf.get().toInt() != 0
            TYPE_STRING -> readStr()
            TYPE_UINT64 -> buf.long
            TYPE_INT64 -> buf.long
            TYPE_FLOAT64 -> buf.double
            TYPE_ARRAY -> {
                val elemType = buf.int
                val count = buf.long.toInt()
                when (elemType) {
                    TYPE_STRING -> List(count) { readStr() }
                    TYPE_FLOAT32 -> FloatArray(count) { buf.float }
                    TYPE_INT32 -> IntArray(count) { buf.int }
                    TYPE_UINT32 -> IntArray(count) { buf.int }
                    else -> List(count) { readValue(elemType) }
                }
            }
            else -> error("Unsupported GGUF metadata type id: $type")
        }

        val kv = LinkedHashMap<String, Any>()
        for (i in 0 until kvCount) {
            val key = readStr()
            val vType = buf.int
            kv[key] = readValue(vType)
        }

        data class TDesc(val name: String, val shape: IntArray, val dtype: DType, val offset: Long)
        val descs = ArrayList<TDesc>(tensorCount)
        for (i in 0 until tensorCount) {
            val tName = readStr()
            val ndims = buf.int
            val reversed = LongArray(ndims) { buf.long }
            val shape = IntArray(ndims) { idx -> reversed[ndims - 1 - idx].toInt() }
            val dtype = DType.fromGgufTypeId(buf.int)
            val offset = buf.long
            descs.add(TDesc(tName, shape, dtype, offset))
        }

        if (tensorCount > 0) {
            val alignment = (kv["general.alignment"] as? Number)?.toInt() ?: ALIGNMENT
            val rem = buf.position() % alignment
            if (rem != 0) {
                val aligned = buf.position() + (alignment - rem)
                if (aligned <= bytes.size) buf.position(aligned)
            }
        }
        val dataStart = buf.position()

        val tensors = descs.map { d ->
            val elemCount = if (d.shape.isEmpty()) 0 else d.shape.fold(1) { a, b -> a * b }
            val byteSize = Quantization.storageBytes(elemCount, d.dtype)
            val start = dataStart + d.offset.toInt()
            AxmTensor(
                name = d.name,
                shape = d.shape,
                dtype = d.dtype,
                rawBytes = bytes.copyOfRange(start, start + byteSize),
            )
        }

        val arch = (kv["general.architecture"] as? String) ?: "llama"
        val archLower = arch.lowercase()
        val name = (kv["general.name"] as? String) ?: "axm-x1-gguf"
        val qId = (kv["general.file_type"] as? Number)?.toInt() ?: 0
        val quantType = runCatching { DType.fromGgufTypeId(qId) }.getOrElse {
            when (qId) {
                7 -> DType.Q8_0
                else -> tensors.firstOrNull { it.shape.size == 2 && it.name.contains("attn_q") }?.dtype ?: DType.F32
            }
        }
        val explicitRope = (kv["$arch.rope.layout"] as? String)?.lowercase()
        val ropeInterleaved = when {
            explicitRope == "interleaved" -> true
            explicitRope == "split_half" || explicitRope == "neox" -> false
            archLower.contains("qwen2") ||
                archLower.contains("gptneox") ||
                archLower.contains("phi3") ||
                archLower.contains("phi2") ||
                archLower.contains("smollm") ||
                archLower.contains("starcoder") -> false
            archLower.contains("llama") || archLower.contains("mistral") -> true
            else -> true
        }

        @Suppress("UNCHECKED_CAST")
        val tokens = (kv["tokenizer.ggml.tokens"] as? List<String>) ?: emptyList()
        val scores = (kv["tokenizer.ggml.scores"] as? FloatArray) ?: FloatArray(tokens.size)
        @Suppress("UNCHECKED_CAST")
        val rawMerges = (kv["tokenizer.ggml.merges"] as? List<String>) ?: emptyList()
        val merges = rawMerges.mapNotNull { line ->
            val sp = line.indexOf(' ')
            if (sp > 0 && sp < line.length - 1) line.substring(0, sp) to line.substring(sp + 1) else null
        }

        val nHeads = (kv["$arch.attention.head_count"] as? Number)?.toInt() ?: 4
        val nKvHeads = (kv["$arch.attention.head_count_kv"] as? Number)?.toInt() ?: nHeads
        val config = ModelConfig(
            name = name,
            architecture = arch,
            vocabSize = (kv["$arch.vocab_size"] as? Number)?.toInt() ?: tokens.size,
            dim = (kv["$arch.embedding_length"] as? Number)?.toInt() ?: 64,
            hiddenDim = (kv["$arch.feed_forward_length"] as? Number)?.toInt() ?: 128,
            nLayers = (kv["$arch.block_count"] as? Number)?.toInt() ?: 2,
            nHeads = nHeads,
            nKvHeads = nKvHeads,
            maxSeqLen = (kv["$arch.context_length"] as? Number)?.toInt() ?: 64,
            ropeTheta = (kv["$arch.rope.freq_base"] as? Number)?.toFloat() ?: 10000f,
            ropeInterleaved = ropeInterleaved,
            normEps = (kv["$arch.attention.layer_norm_rms_epsilon"] as? Number)?.toFloat() ?: 1e-5f,
            quantType = quantType,
        )

        val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
        val hex = digest.joinToString("") { "%02x".format(it) }

        val padId = (kv["tokenizer.ggml.padding_token_id"] as? Number)?.toInt()
            ?: tokens.indexOf(BpeTokenizer.PAD_TOKEN)
        val bosId = (kv["tokenizer.ggml.bos_token_id"] as? Number)?.toInt()
            ?: tokens.indexOf(BpeTokenizer.BOS_TOKEN).takeIf { it >= 0 }
            ?: tokens.indexOf("<s>").takeIf { it >= 0 }
            ?: tokens.indexOf("<bos>").takeIf { it >= 0 }
            ?: -1
        val eosId = (kv["tokenizer.ggml.eos_token_id"] as? Number)?.toInt()
            ?: tokens.indexOf(BpeTokenizer.EOS_TOKEN).takeIf { it >= 0 }
            ?: tokens.indexOf("<|im_end|>").takeIf { it >= 0 }
            ?: tokens.indexOf("<|eot_id|>").takeIf { it >= 0 }
            ?: tokens.indexOf("</s>").takeIf { it >= 0 }
            ?: tokens.indexOf("<|endoftext|>").takeIf { it >= 0 }
            ?: -1
        val userId = (kv["tokenizer.axm.user_token_id"] as? Number)?.toInt()
            ?: tokens.indexOf(BpeTokenizer.USER_TOKEN)
        val assistantId = (kv["tokenizer.axm.assistant_token_id"] as? Number)?.toInt()
            ?: tokens.indexOf(BpeTokenizer.ASSISTANT_TOKEN)

        return AxmModel(
            config = config,
            vocab = BpeVocab(
                tokens = tokens,
                scores = scores,
                merges = merges,
                padId = padId,
                bosId = bosId,
                eosId = eosId,
                userId = userId,
                assistantId = assistantId,
            ),
            tensors = tensors,
            sourceFormat = "GGUF v3",
            sha256Hex = hex,
            fileSizeBytes = bytes.size.toLong(),
        )
    }

    data class ParityReport(
        val tensorCount: Int,
        val maxAbsDiff: Float,
        val meanAbsDiff: Float,
        val minCosineSim: Float,
        val passed: Boolean,
        val threshold: Float,
        val worstTensorName: String,
    )

    fun compareParity(a: AxmModel, b: AxmModel, threshold: Float = 1e-2f): ParityReport {
        require(a.tensors.size == b.tensors.size) {
            "Tensor count mismatch: ${a.tensors.size} vs ${b.tensors.size}"
        }
        var maxDiff = 0f
        var sumDiff = 0.0
        var totalElems = 0L
        var minCos = 1f
        var worstName = ""

        for (ta in a.tensors) {
            val tb = b.tensor(ta.name)
            val fa = ta.toFloatArray()
            val fb = tb.toFloatArray()
            var dot = 0.0
            var na = 0.0
            var nb = 0.0
            for (i in fa.indices) {
                val d = abs(fa[i] - fb[i])
                if (d > maxDiff) {
                    maxDiff = d
                    worstName = ta.name
                }
                sumDiff += d
                dot += fa[i].toDouble() * fb[i].toDouble()
                na += fa[i].toDouble() * fa[i].toDouble()
                nb += fb[i].toDouble() * fb[i].toDouble()
            }
            val cos = if (na > 0.0 && nb > 0.0) (dot / (sqrt(na) * sqrt(nb))).toFloat() else 1f
            if (cos < minCos) minCos = cos
            totalElems += fa.size.toLong()
        }

        val meanDiff = if (totalElems > 0) (sumDiff / totalElems).toFloat() else 0f
        return ParityReport(
            tensorCount = a.tensors.size,
            maxAbsDiff = maxDiff,
            meanAbsDiff = meanDiff,
            minCosineSim = minCos,
            passed = maxDiff <= threshold,
            threshold = threshold,
            worstTensorName = worstName,
        )
    }
}
