package com.example.engine

import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Standardized RoPE pairing layout stored directly in model header metadata.
 */
enum class RopeLayout(val id: Int, val label: String) {
    SPLIT_HALF(0, "split_half"),
    INTERLEAVED(1, "interleaved");

    companion object {
        fun fromId(id: Int): RopeLayout = entries.firstOrNull { it.id == id } ?: SPLIT_HALF
        fun fromLabel(label: String?): RopeLayout =
            entries.firstOrNull { it.label.equals(label, ignoreCase = true) } ?: SPLIT_HALF
    }
}

/**
 * Pure Kotlin Transformer compute kernels for AXM-X1: Neuron.
 * Enforces strict [M, K] x [K, N] -> [M, N] shape assertions with tensor/layer names,
 * NaN/Inf finiteness guards, standardized RoPE layout, and safe KV-cache bounds.
 */
object TensorOps {

    fun checkFinite(arr: FloatArray, label: String, offset: Int = 0, length: Int = arr.size) {
        val end = offset + length
        require(offset >= 0 && end <= arr.size) {
            "Bounds error in checkFinite($label): [$offset..$end) out of ${arr.size}"
        }
        for (i in offset until end) {
            if (!arr[i].isFinite()) {
                error("NaN/Inf detected in $label at index $i (value=${arr[i]})")
            }
        }
    }

    /**
     * Strict matrix-matrix multiply [M, K] x [K, N] -> [M, N] with dimension assertions.
     */
    fun matmul2D(
        a: FloatArray,
        b: FloatArray,
        out: FloatArray,
        m: Int,
        k: Int,
        n: Int,
        layerName: String = "matmul2D",
    ) {
        require(a.size == m * k) {
            "Matmul shape mismatch in '$layerName': left operand expected [$m, $k] (${m * k}), got ${a.size}"
        }
        require(b.size == k * n) {
            "Matmul shape mismatch in '$layerName': right operand expected [$k, $n] (${k * n}), got ${b.size}"
        }
        require(out.size == m * n) {
            "Matmul shape mismatch in '$layerName': output expected [$m, $n] (${m * n}), got ${out.size}"
        }
        for (row in 0 until m) {
            val aBase = row * k
            val oBase = row * n
            for (col in 0 until n) {
                var sum = 0f
                for (p in 0 until k) {
                    sum += a[aBase + p] * b[p * n + col]
                }
                out[oBase + col] = sum
            }
        }
    }

    /**
     * Strict matrix-vector multiply: weight [outDim, inDim] x vector [inDim] -> [outDim].
     */
    fun matmul(w: AxmTensor, x: FloatArray, out: FloatArray, outDim: Int, inDim: Int) {
        require(w.shape.size == 2) {
            "Matmul shape mismatch in '${w.name}': expected rank-2 [outDim=$outDim, inDim=$inDim], got shape ${w.shape.contentToString()}"
        }
        require(w.shape[0] == outDim && w.shape[1] == inDim) {
            "Matmul shape mismatch in '${w.name}': expected [${outDim}, ${inDim}], got ${w.shape.contentToString()}"
        }
        require(x.size >= inDim) {
            "Matmul input vector mismatch in '${w.name}': expected K=$inDim, got ${x.size}"
        }
        require(out.size >= outDim) {
            "Matmul output vector mismatch in '${w.name}': expected M=$outDim, got ${out.size}"
        }
        when (w.dtype) {
            DType.F32 -> matmulF32Bytes(w.rawBytes, x, out, outDim, inDim)
            DType.F16 -> matmulF16Bytes(w.rawBytes, x, out, outDim, inDim)
            DType.Q8_0 -> matmulQ8_0(w.rawBytes, x, out, outDim, inDim)
            DType.Q4_0 -> matmulQ4_0(w.rawBytes, x, out, outDim, inDim)
        }
    }

    fun matmulF32(w: FloatArray, x: FloatArray, out: FloatArray, outDim: Int, inDim: Int, layerName: String = "matmulF32") {
        require(w.size == outDim * inDim) {
            "Matmul shape mismatch in '$layerName': expected [$outDim, $inDim], got ${w.size} elements"
        }
        require(x.size >= inDim && out.size >= outDim) {
            "Matmul vector mismatch in '$layerName': x=${x.size} (need $inDim), out=${out.size} (need $outDim)"
        }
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
     * Fused Q8_0 quantized matrix-vector multiply.
     */
    fun matmulQ8_0(raw: ByteArray, x: FloatArray, out: FloatArray, outDim: Int, inDim: Int) {
        val bs = Quantization.BLOCK_SIZE
        if (inDim % bs != 0) {
            val w = Quantization.dequantize(raw, outDim * inDim, DType.Q8_0)
            matmulF32(w, x, out, outDim, inDim, "matmulQ8_0_fallback")
            return
        }
        val blocksPerRow = inDim / bs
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
            matmulF32(w, x, out, outDim, inDim, "matmulQ4_0_fallback")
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

    fun rmsNorm(x: FloatArray, weight: FloatArray, out: FloatArray, eps: Float = 1e-5f, label: String = "rmsNorm") {
        val n = x.size
        require(weight.size == n && out.size == n) {
            "RMSNorm shape mismatch in '$label': x=$n, weight=${weight.size}, out=${out.size}"
        }
        var ss = 0f
        for (i in 0 until n) ss += x[i] * x[i]
        val invRms = 1f / sqrt(ss / n + eps)
        check(invRms.isFinite()) { "NaN/Inf invRms in '$label': ss=$ss" }
        for (i in 0 until n) out[i] = x[i] * invRms * weight[i]
        checkFinite(out, label)
    }

    fun silu(x: Float): Float = x / (1f + exp(-x.coerceIn(-88f, 88f)))

    fun swiglu(gate: FloatArray, up: FloatArray, out: FloatArray) {
        require(gate.size == up.size && gate.size == out.size) {
            "SwiGLU shape mismatch: gate=${gate.size}, up=${up.size}, out=${out.size}"
        }
        for (i in out.indices) {
            out[i] = silu(gate[i]) * up[i]
        }
    }

    fun softmaxStable(x: FloatArray, offset: Int = 0, length: Int = x.size, label: String = "softmax") {
        if (length <= 0) return
        var maxVal = Float.NEGATIVE_INFINITY
        for (i in 0 until length) {
            val v = x[offset + i]
            check(v.isFinite()) { "NaN/Inf input to $label at index ${offset + i}: $v" }
            if (v > maxVal) maxVal = v
        }
        var sum = 0f
        for (i in 0 until length) {
            val e = exp((x[offset + i] - maxVal).coerceIn(-88f, 0f))
            x[offset + i] = e
            sum += e
        }
        check(sum.isFinite() && sum > 0f) { "NaN/Inf softmax sum in $label: $sum" }
        val inv = 1f / sum
        for (i in 0 until length) x[offset + i] *= inv
        checkFinite(x, label, offset, length)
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
        require(!kvCache.isReleased) { "Cannot run gqaAttention on a freed KvCache" }
        require(pos in 0 until kvCache.maxSeqLen) { "Attention pos=$pos out of KvCache bounds [0, ${kvCache.maxSeqLen})" }
        require(nHeads % nKvHeads == 0) { "nHeads=$nHeads must be divisible by nKvHeads=$nKvHeads" }
        val kvMul = nHeads / nKvHeads
        val scale = 1f / sqrt(headDim.toFloat())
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
            softmaxStable(attScratch, 0, seqLen, "layer.$layer.head.$h.attn_softmax")
            for (i in 0 until headDim) out[qOff + i] = 0f
            for (t in 0 until seqLen) {
                val a = attScratch[t]
                val vBase = kvCache.offset(layer, t) + kvHeadOff
                for (i in 0 until headDim) {
                    out[qOff + i] += a * kvCache.values[vBase + i]
                }
            }
        }
    }
}

/**
 * Single standardized Rotary Positional Embedding (RoPE) helper for forward & backward passes.
 * Supports both SPLIT_HALF ([i, i + headDim/2]) and INTERLEAVED ([2*i, 2*i + 1]) layouts.
 */
class RopeCache(
    val maxSeqLen: Int,
    val headDim: Int,
    val theta: Float = 10000f,
    val layout: RopeLayout = RopeLayout.SPLIT_HALF,
) {
    private val half = headDim / 2
    val cosTable = FloatArray(maxSeqLen * half)
    val sinTable = FloatArray(maxSeqLen * half)

    init {
        require(headDim % 2 == 0 && headDim > 0) { "RoPE headDim must be positive and even, got $headDim" }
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

    fun apply(
        q: FloatArray,
        k: FloatArray,
        pos: Int,
        nHeads: Int,
        nKvHeads: Int,
        qOffset: Int = 0,
        kOffset: Int = 0,
    ) {
        val safePos = pos.coerceIn(0, maxSeqLen - 1)
        val base = safePos * half
        rotateForward(q, qOffset, nHeads, base)
        rotateForward(k, kOffset, nKvHeads, base)
    }

    fun applyBackward(
        dQ: FloatArray,
        dK: FloatArray,
        pos: Int,
        nHeads: Int,
        nKvHeads: Int,
        qOffset: Int = 0,
        kOffset: Int = 0,
    ) {
        val safePos = pos.coerceIn(0, maxSeqLen - 1)
        val base = safePos * half
        rotateBackward(dQ, qOffset, nHeads, base)
        rotateBackward(dK, kOffset, nKvHeads, base)
    }

    private fun rotateForward(vec: FloatArray, vecOffset: Int, heads: Int, trigBase: Int) {
        when (layout) {
            RopeLayout.SPLIT_HALF -> {
                for (h in 0 until heads) {
                    val off = vecOffset + h * headDim
                    for (i in 0 until half) {
                        val c = cosTable[trigBase + i]
                        val s = sinTable[trigBase + i]
                        val v0 = vec[off + i]
                        val v1 = vec[off + i + half]
                        vec[off + i] = v0 * c - v1 * s
                        vec[off + i + half] = v0 * s + v1 * c
                    }
                }
            }
            RopeLayout.INTERLEAVED -> {
                for (h in 0 until heads) {
                    val off = vecOffset + h * headDim
                    for (i in 0 until half) {
                        val c = cosTable[trigBase + i]
                        val s = sinTable[trigBase + i]
                        val idx0 = off + 2 * i
                        val idx1 = idx0 + 1
                        val v0 = vec[idx0]
                        val v1 = vec[idx1]
                        vec[idx0] = v0 * c - v1 * s
                        vec[idx1] = v0 * s + v1 * c
                    }
                }
            }
        }
    }

    private fun rotateBackward(grad: FloatArray, vecOffset: Int, heads: Int, trigBase: Int) {
        when (layout) {
            RopeLayout.SPLIT_HALF -> {
                for (h in 0 until heads) {
                    val off = vecOffset + h * headDim
                    for (i in 0 until half) {
                        val c = cosTable[trigBase + i]
                        val s = sinTable[trigBase + i]
                        val g0 = grad[off + i]
                        val g1 = grad[off + i + half]
                        grad[off + i] = g0 * c + g1 * s
                        grad[off + i + half] = -g0 * s + g1 * c
                    }
                }
            }
            RopeLayout.INTERLEAVED -> {
                for (h in 0 until heads) {
                    val off = vecOffset + h * headDim
                    for (i in 0 until half) {
                        val c = cosTable[trigBase + i]
                        val s = sinTable[trigBase + i]
                        val idx0 = off + 2 * i
                        val idx1 = idx0 + 1
                        val g0 = grad[idx0]
                        val g1 = grad[idx1]
                        grad[idx0] = g0 * c + g1 * s
                        grad[idx1] = -g0 * s + g1 * c
                    }
                }
            }
        }
    }
}

/**
 * Contiguous KV cache with explicit lifecycle tracking so freed/unloaded buffers cannot be reused.
 */
class KvCache(
    val nLayers: Int,
    val maxSeqLen: Int,
    val kvDim: Int,
) {
    var keys = FloatArray(nLayers * maxSeqLen * kvDim)
        private set
    var values = FloatArray(nLayers * maxSeqLen * kvDim)
        private set
    @Volatile
    var isReleased: Boolean = false
        private set

    fun offset(layer: Int, pos: Int): Int {
        check(!isReleased) { "KvCache accessed after release()" }
        require(layer in 0 until nLayers) { "KvCache layer $layer out of [0, $nLayers)" }
        require(pos in 0 until maxSeqLen) { "KvCache pos $pos out of [0, $maxSeqLen)" }
        return (layer * maxSeqLen + pos) * kvDim
    }

    fun store(layer: Int, pos: Int, k: FloatArray, v: FloatArray) {
        val off = offset(layer, pos)
        require(k.size >= kvDim && v.size >= kvDim) {
            "KvCache store size mismatch: k=${k.size}, v=${v.size}, expected kvDim=$kvDim"
        }
        System.arraycopy(k, 0, keys, off, kvDim)
        System.arraycopy(v, 0, values, off, kvDim)
    }

    fun clear() {
        check(!isReleased) { "Cannot clear a released KvCache" }
        keys.fill(0f)
        values.fill(0f)
    }

    fun release() {
        if (!isReleased) {
            isReleased = true
            keys.fill(0f)
            values.fill(0f)
            keys = FloatArray(0)
            values = FloatArray(0)
        }
    }

    val byteSize: Long get() = (keys.size.toLong() + values.size.toLong()) * 4L
}
