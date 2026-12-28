package com.example.engine

import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Pure Kotlin Transformer compute kernels mirroring the AXM-LANG std/simd design:
 * RMSNorm, RoPE (with precomputed sin/cos tables), SwiGLU, numerically stable Softmax,
 * fused quantized matrix-vector multiply (F32, F16, Q8_0, Q4_0), and Grouped-Query Attention.
 */
object TensorOps {

    fun matmul(w: AxmTensor, x: FloatArray, out: FloatArray, outDim: Int, inDim: Int) {
        when (w.dtype) {
            DType.F32 -> matmulF32Bytes(w.rawBytes, x, out, outDim, inDim)
            DType.F16 -> matmulF16Bytes(w.rawBytes, x, out, outDim, inDim)
            DType.Q8_0 -> matmulQ8_0(w.rawBytes, x, out, outDim, inDim)
            DType.Q4_0 -> matmulQ4_0(w.rawBytes, x, out, outDim, inDim)
        }
    }

    fun matmulF32(w: FloatArray, x: FloatArray, out: FloatArray, outDim: Int, inDim: Int) {
        for (i in 0 until outDim) {
            var sum = 0f
            val rowOff = i * inDim
            var j = 0
            while (j + 3 < inDim) {
                sum += w[rowOff + j] * x[j] +
                    w[rowOff + j + 1] * x[j + 1] +
                    w[rowOff + j + 2] * x[j + 2] +
                    w[rowOff + j + 3] * x[j + 3]
                j += 4
            }
            while (j < inDim) {
                sum += w[rowOff + j] * x[j]
                j++
            }
            out[i] = sum
        }
    }

    private fun matmulF32Bytes(raw: ByteArray, x: FloatArray, out: FloatArray, outDim: Int, inDim: Int) {
        for (i in 0 until outDim) {
            var sum = 0f
            var bo = i * inDim * 4
            for (j in 0 until inDim) {
                val bits = (raw[bo].toInt() and 0xFF) or
                    ((raw[bo + 1].toInt() and 0xFF) shl 8) or
                    ((raw[bo + 2].toInt() and 0xFF) shl 16) or
                    ((raw[bo + 3].toInt() and 0xFF) shl 24)
                sum += java.lang.Float.intBitsToFloat(bits) * x[j]
                bo += 4
            }
            out[i] = sum
        }
    }

    private fun matmulF16Bytes(raw: ByteArray, x: FloatArray, out: FloatArray, outDim: Int, inDim: Int) {
        for (i in 0 until outDim) {
            var sum = 0f
            var bo = i * inDim * 2
            for (j in 0 until inDim) {
                val h = ((raw[bo].toInt() and 0xFF) or ((raw[bo + 1].toInt() and 0xFF) shl 8)).toShort()
                sum += Quantization.halfToFloat(h) * x[j]
                bo += 2
            }
            out[i] = sum
        }
    }

    /**
     * Fused Q8_0 quantized matrix-vector multiply — zero full dequantization buffer needed.
     */
    fun matmulQ8_0(raw: ByteArray, x: FloatArray, out: FloatArray, outDim: Int, inDim: Int) {
        val bs = Quantization.BLOCK_SIZE
        val blocksPerRow = (inDim + bs - 1) / bs
        val totalElements = outDim * inDim
        val globalBlockMode = (inDim % bs != 0)
        if (globalBlockMode) {
            // Sequential block stream fallback for non-multiple-of-32 row widths
            val w = Quantization.dequantize(raw, totalElements, DType.Q8_0)
            matmulF32(w, x, out, outDim, inDim)
            return
        }
        val rowStride = blocksPerRow * 34
        for (i in 0 until outDim) {
            var sum = 0f
            val rowOff = i * rowStride
            for (b in 0 until blocksPerRow) {
                val bo = rowOff + b * 34
                val d = Quantization.halfToFloat(
                    ((raw[bo].toInt() and 0xFF) or ((raw[bo + 1].toInt() and 0xFF) shl 8)).toShort()
                )
                var blockSum = 0f
                val xOff = b * bs
                for (j in 0 until bs) {
                    blockSum += raw[bo + 2 + j].toInt() * x[xOff + j]
                }
                sum += blockSum * d
            }
            out[i] = sum
        }
    }

    /**
     * Fused Q4_0 nibble-packed quantized matrix-vector multiply.
     */
    fun matmulQ4_0(raw: ByteArray, x: FloatArray, out: FloatArray, outDim: Int, inDim: Int) {
        val bs = Quantization.BLOCK_SIZE
        if (inDim % bs != 0) {
            val w = Quantization.dequantize(raw, outDim * inDim, DType.Q4_0)
            matmulF32(w, x, out, outDim, inDim)
            return
        }
        val blocksPerRow = inDim / bs
        val rowStride = blocksPerRow * 18
        for (i in 0 until outDim) {
            var sum = 0f
            val rowOff = i * rowStride
            for (b in 0 until blocksPerRow) {
                val bo = rowOff + b * 18
                val d = Quantization.halfToFloat(
                    ((raw[bo].toInt() and 0xFF) or ((raw[bo + 1].toInt() and 0xFF) shl 8)).toShort()
                )
                var blockSum = 0f
                val xOff = b * bs
                for (j in 0 until 16) {
                    val packed = raw[bo + 2 + j].toInt() and 0xFF
                    val q0 = (packed and 0x0F) - 8
                    val q1 = ((packed ushr 4) and 0x0F) - 8
                    blockSum += q0 * x[xOff + j] + q1 * x[xOff + j + 16]
                }
                sum += blockSum * d
            }
            out[i] = sum
        }
    }

    fun rmsNorm(x: FloatArray, weight: FloatArray, out: FloatArray, eps: Float = 1e-5f) {
        val n = x.size
        var ss = 0f
        for (i in 0 until n) ss += x[i] * x[i]
        val invRms = 1f / sqrt(ss / n + eps)
        for (i in 0 until n) out[i] = x[i] * invRms * weight[i]
    }

    fun silu(x: Float): Float = x / (1f + exp(-x))

    fun swiglu(gate: FloatArray, up: FloatArray, out: FloatArray) {
        for (i in out.indices) {
            out[i] = silu(gate[i]) * up[i]
        }
    }

    fun softmaxStable(x: FloatArray, offset: Int = 0, length: Int = x.size) {
        if (length <= 0) return
        var maxVal = x[offset]
        for (i in 1 until length) {
            val v = x[offset + i]
            if (v > maxVal) maxVal = v
        }
        var sum = 0f
        for (i in 0 until length) {
            val e = exp((x[offset + i] - maxVal).coerceIn(-88f, 0f))
            x[offset + i] = e
            sum += e
        }
        val inv = if (sum > 0f) 1f / sum else 0f
        for (i in 0 until length) x[offset + i] *= inv
    }

    fun gqaAttention(
        q: FloatArray,
        kvCache: KvCache,
        layer: Int,
        pos: Int,
        nHeads: Int,
        nKvHeads: Int,
        headDim: Int,
        attScratch: FloatArray,
        out: FloatArray,
    ) {
        val kvMul = nHeads / nKvHeads
        val scale = 1f / sqrt(headDim.toFloat())
        val kvDim = nKvHeads * headDim
        val seqLen = pos + 1

        for (h in 0 until nHeads) {
            val qOff = h * headDim
            val kvHead = h / kvMul
            val kvHeadOff = kvHead * headDim
            for (t in 0 until seqLen) {
                var score = 0f
                val kBase = kvCache.offset(layer, t) + kvHeadOff
                for (i in 0 until headDim) {
                    score += q[qOff + i] * kvCache.keys[kBase + i]
                }
                attScratch[t] = score * scale
            }
            softmaxStable(attScratch, 0, seqLen)
            for (i in 0 until headDim) out[qOff + i] = 0f
            for (t in 0 until seqLen) {
                val a = attScratch[t]
                val vBase = kvCache.offset(layer, t) + kvHeadOff
                for (i in 0 until headDim) {
                    out[qOff + i] += a * kvCache.values[vBase + i]
                }
            }
        }
        @Suppress("UNUSED_VARIABLE")
        val unused = kvDim
    }
}

/**
 * Precomputed Rotary Positional Embedding (RoPE) sin/cos tables.
 */
class RopeCache(
    val maxSeqLen: Int,
    val headDim: Int,
    val theta: Float = 10000f,
) {
    private val half = headDim / 2
    val cosTable = FloatArray(maxSeqLen * half)
    val sinTable = FloatArray(maxSeqLen * half)

    init {
        for (pos in 0 until maxSeqLen) {
            val base = pos * half
            for (i in 0 until half) {
                val freq = 1.0 / theta.toDouble().pow((2.0 * i) / headDim.toDouble())
                val angle = pos * freq
                cosTable[base + i] = cos(angle).toFloat()
                sinTable[base + i] = sin(angle).toFloat()
            }
        }
    }

    fun apply(q: FloatArray, k: FloatArray, pos: Int, nHeads: Int, nKvHeads: Int) {
        val safePos = pos.coerceIn(0, maxSeqLen - 1)
        val base = safePos * half
        for (h in 0 until nHeads) {
            val off = h * headDim
            for (i in 0 until half) {
                val c = cosTable[base + i]
                val s = sinTable[base + i]
                val q0 = q[off + i]
                val q1 = q[off + i + half]
                q[off + i] = q0 * c - q1 * s
                q[off + i + half] = q0 * s + q1 * c
            }
        }
        for (h in 0 until nKvHeads) {
            val off = h * headDim
            for (i in 0 until half) {
                val c = cosTable[base + i]
                val s = sinTable[base + i]
                val k0 = k[off + i]
                val k1 = k[off + i + half]
                k[off + i] = k0 * c - k1 * s
                k[off + i + half] = k0 * s + k1 * c
            }
        }
    }
}

/**
 * Contiguous zero-allocation KV cache across all Transformer layers.
 */
class KvCache(
    val nLayers: Int,
    val maxSeqLen: Int,
    val kvDim: Int,
) {
    val keys = FloatArray(nLayers * maxSeqLen * kvDim)
    val values = FloatArray(nLayers * maxSeqLen * kvDim)

    fun offset(layer: Int, pos: Int): Int = (layer * maxSeqLen + pos) * kvDim

    fun store(layer: Int, pos: Int, k: FloatArray, v: FloatArray) {
        val off = offset(layer, pos)
        System.arraycopy(k, 0, keys, off, kvDim)
        System.arraycopy(v, 0, values, off, kvDim)
    }

    fun clear() {
        keys.fill(0f)
        values.fill(0f)
    }

    val byteSize: Long get() = (keys.size.toLong() + values.size.toLong()) * 4L
}
