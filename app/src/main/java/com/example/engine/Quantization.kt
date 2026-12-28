package com.example.engine

import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Native tensor data types matching GGUF v3 and AXMQ v1 specifications.
 */
enum class DType(val id: Int, val ggufTypeId: Int, val blockSize: Int, val blockBytes: Int, val label: String) {
    F32(id = 0, ggufTypeId = 0, blockSize = 1, blockBytes = 4, label = "F32"),
    F16(id = 1, ggufTypeId = 1, blockSize = 1, blockBytes = 2, label = "F16"),
    Q4_0(id = 2, ggufTypeId = 2, blockSize = 32, blockBytes = 18, label = "Q4_0"),
    Q8_0(id = 3, ggufTypeId = 8, blockSize = 32, blockBytes = 34, label = "Q8_0");

    companion object {
        fun fromId(id: Int): DType = entries.firstOrNull { it.id == id }
            ?: error("Unsupported AXMQ DType id: $id")

        fun fromGgufTypeId(typeId: Int): DType = entries.firstOrNull { it.ggufTypeId == typeId }
            ?: error("Unsupported GGUF tensor type id: $typeId")
    }
}

/**
 * Zero-copy tensor container holding quantized or floating-point weights.
 */
data class AxmTensor(
    val name: String,
    val shape: IntArray,
    val dtype: DType,
    val rawBytes: ByteArray,
) {
    val elementCount: Int
        get() = if (shape.isEmpty()) 0 else shape.fold(1) { acc, dim -> acc * dim }

    val byteSize: Int get() = rawBytes.size

    fun toFloatArray(): FloatArray = Quantization.dequantize(rawBytes, elementCount, dtype)

    fun requantize(target: DType): AxmTensor {
        if (target == dtype) return copy(shape = shape.copyOf(), rawBytes = rawBytes.copyOf())
        val floats = toFloatArray()
        return fromFloatArray(name, shape.copyOf(), floats, target)
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is AxmTensor) return false
        return name == other.name &&
            shape.contentEquals(other.shape) &&
            dtype == other.dtype &&
            rawBytes.contentEquals(other.rawBytes)
    }

    override fun hashCode(): Int {
        var result = name.hashCode()
        result = 31 * result + shape.contentHashCode()
        result = 31 * result + dtype.hashCode()
        result = 31 * result + rawBytes.contentHashCode()
        return result
    }

    companion object {
        fun fromFloatArray(name: String, shape: IntArray, data: FloatArray, dtype: DType): AxmTensor {
            val expected = if (shape.isEmpty()) 0 else shape.fold(1) { acc, dim -> acc * dim }
            require(data.size == expected) {
                "Tensor '$name' shape ${shape.contentToString()} expects $expected elements, got ${data.size}"
            }
            return AxmTensor(
                name = name,
                shape = shape.copyOf(),
                dtype = dtype,
                rawBytes = Quantization.quantize(data, dtype),
            )
        }
    }
}

/**
 * Pure Kotlin IEEE-754 F16 conversion and block-quantization kernels (Q8_0, Q4_0).
 * Block size = 32 weights per block, matching GGUF v3 and AXMQ v1 layouts exactly.
 */
object Quantization {
    const val BLOCK_SIZE = 32

    fun storageBytes(elementCount: Int, dtype: DType): Int = when (dtype) {
        DType.F32 -> elementCount * 4
        DType.F16 -> elementCount * 2
        DType.Q8_0 -> ((elementCount + BLOCK_SIZE - 1) / BLOCK_SIZE) * DType.Q8_0.blockBytes
        DType.Q4_0 -> ((elementCount + BLOCK_SIZE - 1) / BLOCK_SIZE) * DType.Q4_0.blockBytes
    }

    /**
     * Converts IEEE-754 float32 to binary16 (FP16) with round-to-nearest-even behavior.
     */
    fun floatToHalf(value: Float): Short {
        val bits = java.lang.Float.floatToRawIntBits(value)
        val sign = (bits ushr 16) and 0x8000
        var valBits = (bits and 0x7FFFFFFF) + 0x1000
        if (valBits >= 0x47800000) {
            return if ((bits and 0x7FFFFFFF) >= 0x47800000) {
                if (valBits < 0x7F800000) (sign or 0x7C00).toShort()
                else (sign or 0x7C00 or ((bits and 0x007FFFFF) ushr 13)).toShort()
            } else {
                (sign or 0x7BFF).toShort()
            }
        }
        if (valBits >= 0x38800000) {
            return (sign or ((valBits - 0x38000000) ushr 13)).toShort()
        }
        if (valBits < 0x33000000) {
            return sign.toShort()
        }
        valBits = (bits and 0x7FFFFFFF) ushr 23
        val mant = (bits and 0x007FFFFF) or 0x00800000
        val shifted = mant + (0x800000 ushr (valBits - 102))
        return (sign or (shifted ushr (126 - valBits))).toShort()
    }

    /**
     * Converts IEEE-754 binary16 (FP16) back to float32.
     */
    fun halfToFloat(half: Short): Float {
        val h = half.toInt() and 0xFFFF
        val sign = (h and 0x8000) shl 16
        val exp = (h ushr 10) and 0x1F
        val mant = h and 0x03FF
        val bits = when (exp) {
            0 -> {
                if (mant == 0) {
                    sign
                } else {
                    var m = mant
                    var e = 0
                    while ((m and 0x0400) == 0) {
                        m = m shl 1
                        e--
                    }
                    m = m and 0x03FF
                    sign or ((e + 127 - 14) shl 23) or (m shl 13)
                }
            }
            31 -> sign or 0x7F800000 or (mant shl 13)
            else -> sign or ((exp + 127 - 15) shl 23) or (mant shl 13)
        }
        return java.lang.Float.intBitsToFloat(bits)
    }

    fun quantize(src: FloatArray, dtype: DType): ByteArray = when (dtype) {
        DType.F32 -> quantizeF32(src)
        DType.F16 -> quantizeF16(src)
        DType.Q8_0 -> quantizeQ8_0(src)
        DType.Q4_0 -> quantizeQ4_0(src)
    }

    fun dequantize(raw: ByteArray, elementCount: Int, dtype: DType): FloatArray = when (dtype) {
        DType.F32 -> dequantizeF32(raw, elementCount)
        DType.F16 -> dequantizeF16(raw, elementCount)
        DType.Q8_0 -> dequantizeQ8_0(raw, elementCount)
        DType.Q4_0 -> dequantizeQ4_0(raw, elementCount)
    }

    private fun quantizeF32(src: FloatArray): ByteArray {
        val out = ByteArray(src.size * 4)
        var off = 0
        for (v in src) {
            val b = java.lang.Float.floatToRawIntBits(v)
            out[off] = (b and 0xFF).toByte()
            out[off + 1] = ((b ushr 8) and 0xFF).toByte()
            out[off + 2] = ((b ushr 16) and 0xFF).toByte()
            out[off + 3] = ((b ushr 24) and 0xFF).toByte()
            off += 4
        }
        return out
    }

    private fun dequantizeF32(raw: ByteArray, n: Int): FloatArray {
        val out = FloatArray(n)
        var off = 0
        for (i in 0 until n) {
            val b = (raw[off].toInt() and 0xFF) or
                ((raw[off + 1].toInt() and 0xFF) shl 8) or
                ((raw[off + 2].toInt() and 0xFF) shl 16) or
                ((raw[off + 3].toInt() and 0xFF) shl 24)
            out[i] = java.lang.Float.intBitsToFloat(b)
            off += 4
        }
        return out
    }

    private fun quantizeF16(src: FloatArray): ByteArray {
        val out = ByteArray(src.size * 2)
        var off = 0
        for (v in src) {
            val h = floatToHalf(v).toInt()
            out[off] = (h and 0xFF).toByte()
            out[off + 1] = ((h ushr 8) and 0xFF).toByte()
            off += 2
        }
        return out
    }

    private fun dequantizeF16(raw: ByteArray, n: Int): FloatArray {
        val out = FloatArray(n)
        var off = 0
        for (i in 0 until n) {
            val h = ((raw[off].toInt() and 0xFF) or ((raw[off + 1].toInt() and 0xFF) shl 8)).toShort()
            out[i] = halfToFloat(h)
            off += 2
        }
        return out
    }

    private fun quantizeQ8_0(src: FloatArray): ByteArray {
        val nBlocks = (src.size + BLOCK_SIZE - 1) / BLOCK_SIZE
        val out = ByteArray(nBlocks * 34)
        for (b in 0 until nBlocks) {
            val start = b * BLOCK_SIZE
            val end = minOf(start + BLOCK_SIZE, src.size)
            var amax = 0f
            for (i in start until end) {
                val a = abs(src[i])
                if (a > amax) amax = a
            }
            val scale = if (amax > 0f) amax / 127f else 0f
            val id = if (scale != 0f) 1f / scale else 0f
            val scaleHalf = floatToHalf(scale).toInt()
            val bo = b * 34
            out[bo] = (scaleHalf and 0xFF).toByte()
            out[bo + 1] = ((scaleHalf ushr 8) and 0xFF).toByte()
            for (j in 0 until BLOCK_SIZE) {
                val v = if (start + j < end) (src[start + j] * id).roundToInt().coerceIn(-127, 127) else 0
                out[bo + 2 + j] = v.toByte()
            }
        }
        return out
    }

    private fun dequantizeQ8_0(raw: ByteArray, n: Int): FloatArray {
        val out = FloatArray(n)
        val nBlocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE
        for (b in 0 until nBlocks) {
            val bo = b * 34
            val scaleHalf = ((raw[bo].toInt() and 0xFF) or ((raw[bo + 1].toInt() and 0xFF) shl 8)).toShort()
            val d = halfToFloat(scaleHalf)
            val start = b * BLOCK_SIZE
            val end = minOf(start + BLOCK_SIZE, n)
            for (j in 0 until (end - start)) {
                out[start + j] = raw[bo + 2 + j].toInt() * d
            }
        }
        return out
    }

    private fun quantizeQ4_0(src: FloatArray): ByteArray {
        val nBlocks = (src.size + BLOCK_SIZE - 1) / BLOCK_SIZE
        val out = ByteArray(nBlocks * 18)
        for (b in 0 until nBlocks) {
            val start = b * BLOCK_SIZE
            val end = minOf(start + BLOCK_SIZE, src.size)
            var amax = 0f
            var maxSigned = 0f
            for (i in start until end) {
                val a = abs(src[i])
                if (a > amax) {
                    amax = a
                    maxSigned = src[i]
                }
            }
            val scale = maxSigned / -8f
            val id = if (scale != 0f) 1f / scale else 0f
            val scaleHalf = floatToHalf(scale).toInt()
            val bo = b * 18
            out[bo] = (scaleHalf and 0xFF).toByte()
            out[bo + 1] = ((scaleHalf ushr 8) and 0xFF).toByte()
            // Pack low nibble = element j, high nibble = element j + 16 (standard GGUF Q4_0 layout)
            for (j in 0 until 16) {
                val x0 = if (start + j < end) src[start + j] * id else 0f
                val x1 = if (start + j + 16 < end) src[start + j + 16] * id else 0f
                val q0 = (x0 + 8.5f).toInt().coerceIn(0, 15)
                val q1 = (x1 + 8.5f).toInt().coerceIn(0, 15)
                out[bo + 2 + j] = (q0 or (q1 shl 4)).toByte()
            }
        }
        return out
    }

    private fun dequantizeQ4_0(raw: ByteArray, n: Int): FloatArray {
        val out = FloatArray(n)
        val nBlocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE
        for (b in 0 until nBlocks) {
            val bo = b * 18
            val scaleHalf = ((raw[bo].toInt() and 0xFF) or ((raw[bo + 1].toInt() and 0xFF) shl 8)).toShort()
            val d = halfToFloat(scaleHalf)
            val start = b * BLOCK_SIZE
            for (j in 0 until 16) {
                val packed = raw[bo + 2 + j].toInt() and 0xFF
                val q0 = (packed and 0x0F) - 8
                val q1 = ((packed ushr 4) and 0x0F) - 8
                if (start + j < n) out[start + j] = q0 * d
                if (start + j + 16 < n) out[start + j + 16] = q1 * d
            }
        }
        return out
    }
}
