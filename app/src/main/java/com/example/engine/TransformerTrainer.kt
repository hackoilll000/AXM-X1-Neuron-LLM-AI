package com.example.engine

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt

enum class LrSchedule {
    COSINE,
    WSD, // Warmup-Stable-Decay
}

/**
 * Training hyperparameters for the AXM-X1: Neuron pure Kotlin Transformer trainer.
 */
data class TrainConfig(
    val modelName: String = "axm-x1-nano",
    val dim: Int = 64,
    val hiddenDim: Int = 128,
    val nLayers: Int = 2,
    val nHeads: Int = 4,
    val nKvHeads: Int = 4,
    val seqLen: Int = 32,
    val vocabTarget: Int = 320,
    val steps: Int = 300,
    val learningRate: Float = 8e-3f,
    val weightDecay: Float = 0.01f,
    val beta1: Float = 0.9f,
    val beta2: Float = 0.95f,
    val adamEps: Float = 1e-8f,
    val gradClip: Float = 1.0f,
    val lrSchedule: LrSchedule = LrSchedule.WSD,
    val ropeLayout: RopeLayout = RopeLayout.SPLIT_HALF,
    val seed: Long = 1337L,
    val exportQuant: DType = DType.Q8_0,
    val logEvery: Int = 25,
)

data class TrainStepLog(
    val step: Int,
    val totalSteps: Int,
    val loss: Float,
    val learningRate: Float,
    val elapsedMs: Long,
    val tokensPerSec: Float,
)

data class TrainResult(
    val model: AxmModel,
    val initialLoss: Float,
    val finalLoss: Float,
    val logs: List<TrainStepLog>,
    val totalElapsedMs: Long,
    val axmqBytes: ByteArray,
    val ggufBytes: ByteArray,
    val axmtokBytes: ByteArray,
)

/**
 * From-scratch Transformer trainer with analytical backpropagation, AdamW (0.9/0.95/1e-8),
 * global gradient clipping (max_norm=1.0), WSD/Cosine LR schedule, standardized RoPE helper,
 * and NaN/Inf guards after RMSNorm, Attention softmax, and Cross-Entropy Loss.
 */
object TransformerTrainer {

    private class Param(val name: String, val shape: IntArray, val data: FloatArray) {
        val grad = FloatArray(data.size)
        val m = FloatArray(data.size)
        val v = FloatArray(data.size)
        fun zeroGrad() = grad.fill(0f)
    }

    private class LayerParams(
        layer: Int,
        dim: Int,
        kvDim: Int,
        hiddenDim: Int,
        rng: TokenSampler,
        scale: Float,
    ) {
        val attnNorm = Param("blk.$layer.attn_norm.weight", intArrayOf(dim), FloatArray(dim) { 1f })
        val wq = Param("blk.$layer.attn_q.weight", intArrayOf(dim, dim), initMat(dim * dim, rng, scale))
        val wk = Param("blk.$layer.attn_k.weight", intArrayOf(kvDim, dim), initMat(kvDim * dim, rng, scale))
        val wv = Param("blk.$layer.attn_v.weight", intArrayOf(kvDim, dim), initMat(kvDim * dim, rng, scale))
        val wo = Param("blk.$layer.attn_output.weight", intArrayOf(dim, dim), initMat(dim * dim, rng, scale * 0.7f))
        val ffnNorm = Param("blk.$layer.ffn_norm.weight", intArrayOf(dim), FloatArray(dim) { 1f })
        val wGate = Param("blk.$layer.ffn_gate.weight", intArrayOf(hiddenDim, dim), initMat(hiddenDim * dim, rng, scale))
        val wUp = Param("blk.$layer.ffn_up.weight", intArrayOf(hiddenDim, dim), initMat(hiddenDim * dim, rng, scale))
        val wDown = Param("blk.$layer.ffn_down.weight", intArrayOf(dim, hiddenDim), initMat(dim * hiddenDim, rng, scale * 0.7f))

        fun all() = listOf(attnNorm, wq, wk, wv, wo, ffnNorm, wGate, wUp, wDown)
    }

    private fun initMat(size: Int, rng: TokenSampler, std: Float): FloatArray {
        val arr = FloatArray(size)
        var i = 0
        while (i < size) {
            val u1 = rng.nextFloat().coerceAtLeast(1e-6f)
            val u2 = rng.nextFloat()
            val mag = sqrt(-2f * ln(u1)) * std
            val z0 = mag * cos((2.0 * PI * u2).toFloat())
            val z1 = mag * kotlin.math.sin((2.0 * PI * u2).toFloat())
            arr[i] = z0
            if (i + 1 < size) arr[i + 1] = z1
            i += 2
        }
        return arr
    }

    fun computeLr(step: Int, totalSteps: Int, baseLr: Float, schedule: LrSchedule): Float {
        val warmupSteps = (totalSteps / 10).coerceAtLeast(1)
        val minLr = baseLr * 0.1f
        if (step < warmupSteps) {
            return baseLr * ((step + 1).toFloat() / warmupSteps)
        }
        return when (schedule) {
            LrSchedule.COSINE -> {
                val progress = ((step - warmupSteps).toFloat() / (totalSteps - warmupSteps).coerceAtLeast(1)).coerceIn(0f, 1f)
                minLr + 0.5f * (baseLr - minLr) * (1f + cos(PI.toFloat() * progress))
            }
            LrSchedule.WSD -> {
                val decayStart = (totalSteps * 0.75f).toInt().coerceAtLeast(warmupSteps + 1)
                if (step < decayStart) {
                    baseLr
                } else {
                    val progress = ((step - decayStart).toFloat() / (totalSteps - decayStart).coerceAtLeast(1)).coerceIn(0f, 1f)
                    minLr + (baseLr - minLr) * (1f - progress)
                }
            }
        }
    }

    fun train(
        corpus: String,
        cfg: TrainConfig,
        onProgress: (TrainStepLog) -> Unit = {},
        isCancelled: () -> Boolean = { false },
    ): TrainResult {
        require(corpus.length >= 16) { "Training corpus too short (need >= 16 characters)" }
        require(cfg.dim % cfg.nHeads == 0) { "dim=${cfg.dim} must be divisible by nHeads=${cfg.nHeads}" }
        require(cfg.nHeads % cfg.nKvHeads == 0) { "nHeads=${cfg.nHeads} must be divisible by nKvHeads=${cfg.nKvHeads}" }

        val vocab = BpeTokenizer.trainBpeVocab(corpus, cfg.vocabTarget)
        val tokenizer = BpeTokenizer(vocab)
        val encoded = tokenizer.encode(corpus, addBos = true)
        val tokens = if (encoded.size < 4) {
            // Ensure at least 4 tokens for sequence training
            intArrayOf(vocab.bosId, *encoded, vocab.eosId, vocab.eosId)
        } else {
            encoded
        }
        val seqLen = cfg.seqLen.coerceAtMost((tokens.size - 1).coerceAtLeast(2))
        val vSize = vocab.tokens.size
        val dim = cfg.dim
        val hidden = cfg.hiddenDim
        val nLayers = cfg.nLayers
        val nHeads = cfg.nHeads
        val nKvHeads = cfg.nKvHeads
        val headDim = dim / nHeads
        val kvDim = nKvHeads * headDim
        val kvMul = nHeads / nKvHeads
        val eps = 1e-5f
        val rope = RopeCache(seqLen, headDim, 10000f, cfg.ropeLayout)
        val rng = TokenSampler(cfg.seed)
        val initStd = 1f / sqrt(dim.toFloat()) * 0.5f

        val tokEmb = Param("token_embd.weight", intArrayOf(vSize, dim), initMat(vSize * dim, rng, initStd))
        val layers = List(nLayers) { l -> LayerParams(l, dim, kvDim, hidden, rng, initStd) }
        val finalNorm = Param("output_norm.weight", intArrayOf(dim), FloatArray(dim) { 1f })
        val lmHead = Param("output.weight", intArrayOf(vSize, dim), initMat(vSize * dim, rng, initStd))
        val allParams = buildList {
            add(tokEmb)
            layers.forEach { addAll(it.all()) }
            add(finalNorm)
            add(lmHead)
        }

        // Sequence activation buffers
        val x0 = FloatArray(seqLen * dim)
        val xLayers = Array(nLayers + 1) { FloatArray(seqLen * dim) }
        val xnAttn = Array(nLayers) { FloatArray(seqLen * dim) }
        val rmsAttn = Array(nLayers) { FloatArray(seqLen) }
        val qBuf = Array(nLayers) { FloatArray(seqLen * dim) }
        val kBuf = Array(nLayers) { FloatArray(seqLen * kvDim) }
        val vBuf = Array(nLayers) { FloatArray(seqLen * kvDim) }
        val attProbs = Array(nLayers) { FloatArray(nHeads * seqLen * seqLen) }
        val attOut = Array(nLayers) { FloatArray(seqLen * dim) }
        val midX = Array(nLayers) { FloatArray(seqLen * dim) }
        val xnFfn = Array(nLayers) { FloatArray(seqLen * dim) }
        val rmsFfn = Array(nLayers) { FloatArray(seqLen) }
        val gatePre = Array(nLayers) { FloatArray(seqLen * hidden) }
        val upVal = Array(nLayers) { FloatArray(seqLen * hidden) }
        val siluGate = Array(nLayers) { FloatArray(seqLen * hidden) }
        val ffnAct = Array(nLayers) { FloatArray(seqLen * hidden) }
        val finalNormOut = FloatArray(seqLen * dim)
        val rmsFinal = FloatArray(seqLen)
        val logits = FloatArray(seqLen * vSize)
        val dLogits = FloatArray(seqLen * vSize)
        val dX = FloatArray(seqLen * dim)
        val dXPrev = FloatArray(seqLen * dim)
        val dTmp = FloatArray(seqLen * maxOf(dim, hidden))
        val dGate = FloatArray(seqLen * hidden)
        val dUp = FloatArray(seqLen * hidden)
        val dAttOut = FloatArray(seqLen * dim)
        val dQ = FloatArray(seqLen * dim)
        val dK = FloatArray(seqLen * kvDim)
        val dV = FloatArray(seqLen * kvDim)
        val dScores = FloatArray(seqLen)
        val dProbs = FloatArray(seqLen)

        val logs = ArrayList<TrainStepLog>()
        var initialLoss = 0f
        var finalLoss = 0f
        val startNs = System.nanoTime()
        val maxStart = (tokens.size - seqLen - 1).coerceAtLeast(1)
        val invSqrtHead = 1f / sqrt(headDim.toFloat())
        val invSeq = 1f / seqLen.toFloat()

        var step = 0
        while (step < cfg.steps && !isCancelled()) {
            allParams.forEach { it.zeroGrad() }
            val startPos = if (maxStart == 1) 0 else (step * 17 + (rng.nextFloat() * 7).toInt()) % maxStart

            // 1. Embedding lookup
            for (t in 0 until seqLen) {
                val id = tokens[startPos + t].coerceIn(0, vSize - 1)
                System.arraycopy(tokEmb.data, id * dim, xLayers[0], t * dim, dim)
            }

            // 2. Forward pass across modern Llama-style blocks
            for (l in 0 until nLayers) {
                val lp = layers[l]
                val xIn = xLayers[l]
                val xOut = xLayers[l + 1]
                val xna = xnAttn[l]
                val q = qBuf[l]
                val k = kBuf[l]
                val v = vBuf[l]
                val ao = attOut[l]
                val mx = midX[l]

                // Pre-RMSNorm
                for (t in 0 until seqLen) {
                    val to = t * dim
                    var ss = 0f
                    for (i in 0 until dim) { val a = xIn[to + i]; ss += a * a }
                    val invR = 1f / sqrt(ss / dim + eps)
                    check(invR.isFinite()) { "NaN/Inf invR in train layer $l attn_norm" }
                    rmsAttn[l][t] = invR
                    for (i in 0 until dim) xna[to + i] = xIn[to + i] * invR * lp.attnNorm.data[i]
                }
                TensorOps.checkFinite(xna, "train.blk.$l.attn_norm")

                linearForward(lp.wq.data, xna, q, seqLen, dim, dim, lp.wq.name)
                linearForward(lp.wk.data, xna, k, seqLen, dim, kvDim, lp.wk.name)
                linearForward(lp.wv.data, xna, v, seqLen, dim, kvDim, lp.wv.name)

                // Standardized RoPE forward helper
                for (t in 0 until seqLen) {
                    rope.apply(q, k, t, nHeads, nKvHeads, qOffset = t * dim, kOffset = t * kvDim)
                }

                // Causal GQA attention + numerically stable softmax
                val probs = attProbs[l]
                for (h in 0 until nHeads) {
                    val kvh = h / kvMul
                    for (t in 0 until seqLen) {
                        val pBase = (h * seqLen + t) * seqLen
                        val qOff = t * dim + h * headDim
                        var maxS = Float.NEGATIVE_INFINITY
                        for (s in 0..t) {
                            val kOff = s * kvDim + kvh * headDim
                            var dot = 0f
                            for (i in 0 until headDim) dot += q[qOff + i] * k[kOff + i]
                            val sc = dot * invSqrtHead
                            probs[pBase + s] = sc
                            if (sc > maxS) maxS = sc
                        }
                        var pSum = 0f
                        for (s in 0..t) {
                            val e = exp((probs[pBase + s] - maxS).coerceIn(-88f, 0f))
                            probs[pBase + s] = e
                            pSum += e
                        }
                        check(pSum.isFinite() && pSum > 0f) { "NaN/Inf attention softmax sum at layer $l step $step" }
                        val invP = 1f / pSum
                        for (s in 0..t) probs[pBase + s] *= invP
                        for (s in (t + 1) until seqLen) probs[pBase + s] = 0f

                        val aoOff = t * dim + h * headDim
                        for (i in 0 until headDim) {
                            var acc = 0f
                            for (s in 0..t) {
                                acc += probs[pBase + s] * v[s * kvDim + kvh * headDim + i]
                            }
                            ao[aoOff + i] = acc
                        }
                    }
                }

                // Output projection + Residual Add
                linearForward(lp.wo.data, ao, mx, seqLen, dim, dim, lp.wo.name)
                for (i in mx.indices) mx[i] += xIn[i]

                // Pre-FFN RMSNorm
                val xnf = xnFfn[l]
                for (t in 0 until seqLen) {
                    val to = t * dim
                    var ss = 0f
                    for (i in 0 until dim) { val a = mx[to + i]; ss += a * a }
                    val invR = 1f / sqrt(ss / dim + eps)
                    check(invR.isFinite()) { "NaN/Inf invR in train layer $l ffn_norm" }
                    rmsFfn[l][t] = invR
                    for (i in 0 until dim) xnf[to + i] = mx[to + i] * invR * lp.ffnNorm.data[i]
                }
                TensorOps.checkFinite(xnf, "train.blk.$l.ffn_norm")

                // SwiGLU MLP + Residual Add
                linearForward(lp.wGate.data, xnf, gatePre[l], seqLen, dim, hidden, lp.wGate.name)
                linearForward(lp.wUp.data, xnf, upVal[l], seqLen, dim, hidden, lp.wUp.name)
                for (i in gatePre[l].indices) {
                    val g = gatePre[l][i]
                    val sg = g / (1f + exp(-g.coerceIn(-88f, 88f)))
                    siluGate[l][i] = sg
                    ffnAct[l][i] = sg * upVal[l][i]
                }
                linearForward(lp.wDown.data, ffnAct[l], xOut, seqLen, hidden, dim, lp.wDown.name)
                for (i in xOut.indices) xOut[i] += mx[i]
            }

            // Final RMSNorm + LM head
            val lastX = xLayers[nLayers]
            for (t in 0 until seqLen) {
                val to = t * dim
                var ss = 0f
                for (i in 0 until dim) { val a = lastX[to + i]; ss += a * a }
                val invR = 1f / sqrt(ss / dim + eps)
                rmsFinal[t] = invR
                for (i in 0 until dim) finalNormOut[to + i] = lastX[to + i] * invR * finalNorm.data[i]
            }
            TensorOps.checkFinite(finalNormOut, "train.output_norm")
            linearForward(lmHead.data, finalNormOut, logits, seqLen, dim, vSize, lmHead.name)

            // 3. Cross-Entropy Loss + dLogits (with NaN/Inf guard)
            var loss = 0f
            for (t in 0 until seqLen) {
                val target = tokens[startPos + t + 1].coerceIn(0, vSize - 1)
                val lo = t * vSize
                var maxL = logits[lo]
                for (i in 1 until vSize) if (logits[lo + i] > maxL) maxL = logits[lo + i]
                var sumExp = 0f
                for (i in 0 until vSize) {
                    val e = exp((logits[lo + i] - maxL).coerceIn(-88f, 0f))
                    dLogits[lo + i] = e
                    sumExp += e
                }
                check(sumExp.isFinite() && sumExp > 0f) { "NaN/Inf softmax denominator in loss at step $step" }
                val invS = 1f / sumExp
                for (i in 0 until vSize) dLogits[lo + i] *= invS
                val pTarget = dLogits[lo + target].coerceAtLeast(1e-9f)
                loss -= ln(pTarget)
                dLogits[lo + target] -= 1f
                for (i in 0 until vSize) dLogits[lo + i] *= invSeq
            }
            loss *= invSeq
            check(loss.isFinite()) { "NaN/Inf cross-entropy loss at step $step: $loss" }
            if (step == 0) initialLoss = loss
            finalLoss = loss

            // 4. Backward pass: LM Head & Final RMSNorm
            dX.fill(0f)
            linearBackward(lmHead.data, lmHead.grad, finalNormOut, dLogits, dTmp, seqLen, dim, vSize)
            rmsNormBackward(lastX, finalNorm.data, rmsFinal, dTmp, dX, finalNorm.grad, seqLen, dim)

            // 5. Backward across Transformer layers
            for (l in nLayers - 1 downTo 0) {
                val lp = layers[l]
                val mx = midX[l]

                linearBackward(lp.wDown.data, lp.wDown.grad, ffnAct[l], dX, dTmp, seqLen, hidden, dim)
                for (i in gatePre[l].indices) {
                    val df = dTmp[i]
                    val g = gatePre[l][i]
                    val sig = 1f / (1f + exp(-g.coerceIn(-88f, 88f)))
                    val dSilu = sig * (1f + g * (1f - sig))
                    dUp[i] = df * siluGate[l][i]
                    dGate[i] = df * upVal[l][i] * dSilu
                }
                dXPrev.fill(0f)
                linearBackward(lp.wGate.data, lp.wGate.grad, xnFfn[l], dGate, dXPrev, seqLen, dim, hidden)
                linearBackwardAccum(lp.wUp.data, lp.wUp.grad, xnFfn[l], dUp, dXPrev, seqLen, dim, hidden)

                val dMid = x0
                System.arraycopy(dX, 0, dMid, 0, seqLen * dim)
                rmsNormBackward(mx, lp.ffnNorm.data, rmsFfn[l], dXPrev, dMid, lp.ffnNorm.grad, seqLen, dim)

                linearBackward(lp.wo.data, lp.wo.grad, attOut[l], dMid, dAttOut, seqLen, dim, dim)

                dQ.fill(0f); dK.fill(0f); dV.fill(0f)
                val probs = attProbs[l]
                val q = qBuf[l]; val k = kBuf[l]; val v = vBuf[l]
                for (h in 0 until nHeads) {
                    val kvh = h / kvMul
                    for (t in 0 until seqLen) {
                        val pBase = (h * seqLen + t) * seqLen
                        val aoOff = t * dim + h * headDim
                        var dotP = 0f
                        for (s in 0..t) {
                            var dvAcc = 0f
                            val vOff = s * kvDim + kvh * headDim
                            for (i in 0 until headDim) {
                                dvAcc += dAttOut[aoOff + i] * v[vOff + i]
                                dV[vOff + i] += probs[pBase + s] * dAttOut[aoOff + i]
                            }
                            dProbs[s] = dvAcc
                            dotP += probs[pBase + s] * dvAcc
                        }
                        for (s in 0..t) {
                            dScores[s] = probs[pBase + s] * (dProbs[s] - dotP) * invSqrtHead
                        }
                        val qOff = t * dim + h * headDim
                        for (s in 0..t) {
                            val ds = dScores[s]
                            val kOff = s * kvDim + kvh * headDim
                            for (i in 0 until headDim) {
                                dQ[qOff + i] += ds * k[kOff + i]
                                dK[kOff + i] += ds * q[qOff + i]
                            }
                        }
                    }
                }

                // Standardized RoPE inverse helper
                for (t in 0 until seqLen) {
                    rope.applyBackward(dQ, dK, t, nHeads, nKvHeads, qOffset = t * dim, kOffset = t * kvDim)
                }

                dXPrev.fill(0f)
                linearBackward(lp.wq.data, lp.wq.grad, xnAttn[l], dQ, dXPrev, seqLen, dim, dim)
                linearBackwardAccum(lp.wk.data, lp.wk.grad, xnAttn[l], dK, dXPrev, seqLen, dim, kvDim)
                linearBackwardAccum(lp.wv.data, lp.wv.grad, xnAttn[l], dV, dXPrev, seqLen, dim, kvDim)

                System.arraycopy(dMid, 0, dX, 0, seqLen * dim)
                rmsNormBackward(xLayers[l], lp.attnNorm.data, rmsAttn[l], dXPrev, dX, lp.attnNorm.grad, seqLen, dim)
            }

            // Embedding backward
            for (t in 0 until seqLen) {
                val id = tokens[startPos + t].coerceIn(0, vSize - 1)
                val eo = id * dim
                val to = t * dim
                for (i in 0 until dim) tokEmb.grad[eo + i] += dX[to + i]
            }

            // Global gradient clipping (max_norm = 1.0)
            var gradNormSq = 0.0
            for (p in allParams) {
                for (g in p.grad) gradNormSq += g.toDouble() * g.toDouble()
            }
            val gradNorm = sqrt(gradNormSq).toFloat()
            val clipScale = if (gradNorm > cfg.gradClip) cfg.gradClip / gradNorm else 1f

            val lr = computeLr(step, cfg.steps, cfg.learningRate, cfg.lrSchedule)

            // AdamW update (beta1=0.9, beta2=0.95, eps=1e-8, decoupled weight decay)
            val tStep = (step + 1).toDouble()
            val bc1 = (1.0 - Math.pow(cfg.beta1.toDouble(), tStep)).toFloat()
            val bc2 = (1.0 - Math.pow(cfg.beta2.toDouble(), tStep)).toFloat()
            for (p in allParams) {
                val isMatrix = p.shape.size == 2
                val d = p.data; val gArr = p.grad; val m = p.m; val v = p.v
                for (i in d.indices) {
                    val g = gArr[i] * clipScale
                    m[i] = cfg.beta1 * m[i] + (1f - cfg.beta1) * g
                    v[i] = cfg.beta2 * v[i] + (1f - cfg.beta2) * g * g
                    val mHat = m[i] / bc1
                    val vHat = v[i] / bc2
                    val wd = if (isMatrix) cfg.weightDecay * d[i] else 0f
                    d[i] -= lr * (mHat / (sqrt(vHat) + cfg.adamEps) + wd)
                }
            }

            if (step == 0 || (step + 1) % cfg.logEvery == 0 || step == cfg.steps - 1) {
                val elapsed = (System.nanoTime() - startNs) / 1_000_000L
                val totalToks = (step + 1) * seqLen
                val tps = if (elapsed > 0) totalToks * 1000f / elapsed else 0f
                val entry = TrainStepLog(step + 1, cfg.steps, loss, lr, elapsed, tps)
                logs.add(entry)
                onProgress(entry)
            }
            step++
        }

        val totalMs = (System.nanoTime() - startNs) / 1_000_000L
        val config = ModelConfig(
            name = cfg.modelName,
            architecture = "llama",
            vocabSize = vSize,
            dim = dim,
            hiddenDim = hidden,
            nLayers = nLayers,
            nHeads = nHeads,
            nKvHeads = nKvHeads,
            maxSeqLen = seqLen.coerceAtLeast(64),
            ropeTheta = 10000f,
            ropeLayout = cfg.ropeLayout,
            normEps = eps,
            quantType = cfg.exportQuant,
        )

        val f32Tensors = allParams.map { p ->
            AxmTensor.fromFloatArray(p.name, p.shape, p.data, DType.F32)
        }
        val f32Model = AxmModel(config.copy(quantType = DType.F32), vocab, f32Tensors, sourceFormat = "AXMQ v2")
        val exported = if (cfg.exportQuant == DType.F32) f32Model else f32Model.requantize(cfg.exportQuant)
        val axmqBytes = AxmqCodec.encode(exported)
        val ggufBytes = GgufCodec.encode(exported)
        val axmtokBytes = AxmtokCodec.encode(vocab)
        val verifiedModel = AxmqCodec.decode(axmqBytes)

        return TrainResult(
            model = verifiedModel,
            initialLoss = initialLoss,
            finalLoss = finalLoss,
            logs = logs,
            totalElapsedMs = totalMs,
            axmqBytes = axmqBytes,
            ggufBytes = ggufBytes,
            axmtokBytes = axmtokBytes,
        )
    }

    private fun linearForward(
        w: FloatArray,
        x: FloatArray,
        out: FloatArray,
        seq: Int,
        inDim: Int,
        outDim: Int,
        layerName: String,
    ) {
        require(w.size == outDim * inDim) {
            "Trainer linearForward mismatch in '$layerName': w=${w.size}, expected [$outDim, $inDim]"
        }
        require(x.size >= seq * inDim && out.size >= seq * outDim) {
            "Trainer buffer mismatch in '$layerName': seq=$seq in=$inDim out=$outDim"
        }
        for (t in 0 until seq) {
            val xo = t * inDim
            val oo = t * outDim
            for (i in 0 until outDim) {
                val wo = i * inDim
                var sum = 0f
                for (j in 0 until inDim) sum += w[wo + j] * x[xo + j]
                out[oo + i] = sum
            }
        }
    }

    private fun linearBackward(
        w: FloatArray,
        dw: FloatArray,
        x: FloatArray,
        dy: FloatArray,
        dx: FloatArray,
        seq: Int,
        inDim: Int,
        outDim: Int,
    ) {
        dx.fill(0f, 0, seq * inDim)
        linearBackwardAccum(w, dw, x, dy, dx, seq, inDim, outDim)
    }

    private fun linearBackwardAccum(
        w: FloatArray,
        dw: FloatArray,
        x: FloatArray,
        dy: FloatArray,
        dx: FloatArray,
        seq: Int,
        inDim: Int,
        outDim: Int,
    ) {
        for (t in 0 until seq) {
            val xo = t * inDim
            val yo = t * outDim
            for (i in 0 until outDim) {
                val g = dy[yo + i]
                if (g == 0f) continue
                val wo = i * inDim
                for (j in 0 until inDim) {
                    dw[wo + j] += g * x[xo + j]
                    dx[xo + j] += g * w[wo + j]
                }
            }
        }
    }

    private fun rmsNormBackward(
        x: FloatArray,
        w: FloatArray,
        invRms: FloatArray,
        dy: FloatArray,
        dx: FloatArray,
        dw: FloatArray,
        seq: Int,
        dim: Int,
    ) {
        for (t in 0 until seq) {
            val to = t * dim
            val invR = invRms[t]
            val invR3 = invR * invR * invR / dim
            var dot = 0f
            for (i in 0 until dim) {
                val g = dy[to + i]
                dw[i] += g * x[to + i] * invR
                dot += g * w[i] * x[to + i]
            }
            for (i in 0 until dim) {
                dx[to + i] += dy[to + i] * w[i] * invR - x[to + i] * dot * invR3
            }
        }
    }
}
