package com.example.engine

import java.util.stream.IntStream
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
    val seqLen: Int = 64,
    val vocabTarget: Int = 512,
    val steps: Int = 200,
    val learningRate: Float = 8e-3f,
    val weightDecay: Float = 0.01f,
    val beta1: Float = 0.9f,
    val beta2: Float = 0.95f,
    val adamEps: Float = 1e-8f,
    val gradClip: Float = 1.0f,
    val lrSchedule: LrSchedule = LrSchedule.WSD,
    val ropeInterleaved: Boolean = true,
    val tieEmbeddings: Boolean = false,
    val sftPromptWeight: Float = 0.25f,
    val gradAccumSteps: Int = 1,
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

    private fun loadOrInit(from: AxmModel?, name: String, fallback: () -> FloatArray): FloatArray =
        if (from != null && from.hasTensor(name)) from.tensor(name).toFloatArray() else fallback()

    private class LayerParams(
        layer: Int,
        dim: Int,
        kvDim: Int,
        hiddenDim: Int,
        rng: TokenSampler,
        scale: Float,
        initFrom: AxmModel? = null,
    ) {
        val attnNorm = Param("blk.$layer.attn_norm.weight", intArrayOf(dim), loadOrInit(initFrom, "blk.$layer.attn_norm.weight") { FloatArray(dim) { 1f } })
        val wq = Param("blk.$layer.attn_q.weight", intArrayOf(dim, dim), loadOrInit(initFrom, "blk.$layer.attn_q.weight") { initMat(dim * dim, rng, scale) })
        val wk = Param("blk.$layer.attn_k.weight", intArrayOf(kvDim, dim), loadOrInit(initFrom, "blk.$layer.attn_k.weight") { initMat(kvDim * dim, rng, scale) })
        val wv = Param("blk.$layer.attn_v.weight", intArrayOf(kvDim, dim), loadOrInit(initFrom, "blk.$layer.attn_v.weight") { initMat(kvDim * dim, rng, scale) })
        val wo = Param("blk.$layer.attn_output.weight", intArrayOf(dim, dim), loadOrInit(initFrom, "blk.$layer.attn_output.weight") { initMat(dim * dim, rng, scale * 0.7f) })
        val ffnNorm = Param("blk.$layer.ffn_norm.weight", intArrayOf(dim), loadOrInit(initFrom, "blk.$layer.ffn_norm.weight") { FloatArray(dim) { 1f } })
        val wGate = Param("blk.$layer.ffn_gate.weight", intArrayOf(hiddenDim, dim), loadOrInit(initFrom, "blk.$layer.ffn_gate.weight") { initMat(hiddenDim * dim, rng, scale) })
        val wUp = Param("blk.$layer.ffn_up.weight", intArrayOf(hiddenDim, dim), loadOrInit(initFrom, "blk.$layer.ffn_up.weight") { initMat(hiddenDim * dim, rng, scale) })
        val wDown = Param("blk.$layer.ffn_down.weight", intArrayOf(dim, hiddenDim), loadOrInit(initFrom, "blk.$layer.ffn_down.weight") { initMat(dim * hiddenDim, rng, scale * 0.7f) })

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

    private data class TrainingSample(
        val inputIds: IntArray,
        val targetIds: IntArray,
        val weights: FloatArray,
    )

    private fun buildSftSamples(
        corpus: String,
        tokenizer: BpeTokenizer,
        vocab: BpeVocab,
        seqLen: Int,
        promptWeight: Float,
    ): List<TrainingSample>? {
        if (!corpus.contains("<|eos|>")) return null
        val blocks = corpus.split("<|eos|>")
            .map { it.trim() }
            .filter { it.isNotEmpty() && (it.contains("<|assistant|>") || it.contains("\nA: ")) }
        if (blocks.isEmpty()) return null

        val samples = ArrayList<TrainingSample>(blocks.size)
        for (block in blocks) {
            val splitMarker = if (block.contains("<|assistant|>")) "<|assistant|>\n" else "\nA: "
            val markerIdx = block.indexOf(splitMarker)
            val promptPart = if (markerIdx >= 0) block.substring(0, markerIdx + splitMarker.length) else ""
            val fullText = "$block<|eos|>"

            val encodedFull = tokenizer.encode(fullText, addBos = true)
            if (encodedFull.size < 3) continue
            val encodedPromptLen = if (promptPart.isNotEmpty()) {
                tokenizer.encode(promptPart, addBos = true).size
            } else {
                1
            }

            val inputIds = IntArray(seqLen) { vocab.padId }
            val targetIds = IntArray(seqLen) { vocab.padId }
            val weights = FloatArray(seqLen) { 0f }

            val usable = (encodedFull.size - 1).coerceAtMost(seqLen)
            var activeWeightSum = 0f
            for (t in 0 until usable) {
                inputIds[t] = encodedFull[t].coerceIn(0, vocab.tokens.size - 1)
                targetIds[t] = encodedFull[t + 1].coerceIn(0, vocab.tokens.size - 1)
                val w = if (t + 1 < encodedPromptLen) promptWeight else 1.0f
                weights[t] = w
                activeWeightSum += w
            }
            if (activeWeightSum > 0f) {
                val norm = 1.0f / activeWeightSum
                for (t in 0 until usable) weights[t] *= norm
                samples.add(TrainingSample(inputIds, targetIds, weights))
            }
        }
        return samples.takeIf { it.isNotEmpty() }
    }

    fun train(
        corpus: String,
        cfg: TrainConfig,
        onProgress: (TrainStepLog) -> Unit = {},
        isCancelled: () -> Boolean = { false },
        initialModel: AxmModel? = null,
    ): TrainResult {
        require(corpus.length >= 16) { "Training corpus too short (need >= 16 characters)" }
        require(cfg.dim % cfg.nHeads == 0) { "dim=${cfg.dim} must be divisible by nHeads=${cfg.nHeads}" }
        require(cfg.nHeads % cfg.nKvHeads == 0) { "nHeads=${cfg.nHeads} must be divisible by nKvHeads=${cfg.nKvHeads}" }

        val vocab = initialModel?.vocab ?: BpeTokenizer.trainBpeVocab(corpus, cfg.vocabTarget)
        val tokenizer = BpeTokenizer(vocab)
        val encoded = tokenizer.encode(corpus, addBos = true)
        val tokens = if (encoded.size < 4) {
            // Ensure at least 4 tokens for sequence training
            intArrayOf(vocab.bosId, *encoded, vocab.eosId, vocab.eosId)
        } else {
            encoded
        }
        val sftSamples = buildSftSamples(corpus, tokenizer, vocab, cfg.seqLen, cfg.sftPromptWeight)
        val seqLen = if (sftSamples != null) cfg.seqLen else cfg.seqLen.coerceAtMost((tokens.size - 1).coerceAtLeast(2))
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
        val rope = RopeCache(seqLen, headDim, 10000f, cfg.ropeInterleaved)
        val rng = TokenSampler(cfg.seed)
        val initStd = 1f / sqrt(dim.toFloat()) * 0.5f

        val tokEmb = Param("token_embd.weight", intArrayOf(vSize, dim), loadOrInit(initialModel, "token_embd.weight") { initMat(vSize * dim, rng, initStd) })
        val layers = List(nLayers) { l -> LayerParams(l, dim, kvDim, hidden, rng, initStd, initialModel) }
        val finalNorm = Param("output_norm.weight", intArrayOf(dim), loadOrInit(initialModel, "output_norm.weight") { FloatArray(dim) { 1f } })
        val lmHead = if (cfg.tieEmbeddings) tokEmb else Param("output.weight", intArrayOf(vSize, dim), loadOrInit(initialModel, "output.weight") { initMat(vSize * dim, rng, initStd) })
        val allParams = buildList {
            add(tokEmb)
            layers.forEach { addAll(it.all()) }
            add(finalNorm)
            if (!cfg.tieEmbeddings) add(lmHead)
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
        val stepTargets = IntArray(seqLen)
        val stepWeights = FloatArray(seqLen) { invSeq }
        val stepInputs = IntArray(seqLen)

        // Epoch-shuffled indices for SFT samples
        val sftOrder = sftSamples?.indices?.toMutableList()
        val accumSteps = cfg.gradAccumSteps.coerceAtLeast(1)
        var microIdx = 0

        var step = 0
        while (step < cfg.steps && !isCancelled()) {
            allParams.parallelStream().forEach { it.zeroGrad() }
            var accumLoss = 0f

            for (accum in 0 until accumSteps) {
                val activeSeq: Int
                if (sftSamples != null && sftOrder != null) {
                    val epochIdx = microIdx % sftSamples.size
                    if (epochIdx == 0 && microIdx > 0) {
                        for (idx in sftOrder.lastIndex downTo 1) {
                            val j = (rng.nextFloat() * (idx + 1)).toInt().coerceIn(0, idx)
                            val tmp = sftOrder[idx]
                            sftOrder[idx] = sftOrder[j]
                            sftOrder[j] = tmp
                        }
                    }
                    val s = sftSamples[sftOrder[epochIdx]]
                    System.arraycopy(s.inputIds, 0, stepInputs, 0, seqLen)
                    System.arraycopy(s.targetIds, 0, stepTargets, 0, seqLen)
                    System.arraycopy(s.weights, 0, stepWeights, 0, seqLen)
                    var lastActive = 1
                    for (t in seqLen - 1 downTo 0) {
                        if (stepWeights[t] > 0f) {
                            lastActive = t + 1
                            break
                        }
                    }
                    activeSeq = lastActive.coerceIn(2, seqLen)
                } else {
                    val startPos = if (maxStart == 1) 0 else (microIdx * 17 + (rng.nextFloat() * 7).toInt()) % maxStart
                    for (t in 0 until seqLen) {
                        stepInputs[t] = tokens[startPos + t].coerceIn(0, vSize - 1)
                        stepTargets[t] = tokens[startPos + t + 1].coerceIn(0, vSize - 1)
                        stepWeights[t] = invSeq
                    }
                    activeSeq = seqLen
                }
                microIdx++
                val activeDim = activeSeq * dim
                val activeHidden = activeSeq * hidden

                // 1. Embedding lookup
                for (t in 0 until activeSeq) {
                    val id = stepInputs[t]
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
                    for (t in 0 until activeSeq) {
                        val to = t * dim
                        var ss = 0f
                        for (i in 0 until dim) { val a = xIn[to + i]; ss += a * a }
                        val invR = 1f / sqrt(ss / dim + eps)
                        check(invR.isFinite()) { "NaN/Inf invR in train layer $l attn_norm" }
                        rmsAttn[l][t] = invR
                        for (i in 0 until dim) xna[to + i] = xIn[to + i] * invR * lp.attnNorm.data[i]
                    }
                    TensorOps.checkFinite(xna, "train.blk.$l.attn_norm", 0, activeDim)

                    linearForward(lp.wq.data, xna, q, activeSeq, dim, dim, lp.wq.name)
                    linearForward(lp.wk.data, xna, k, activeSeq, dim, kvDim, lp.wk.name)
                    linearForward(lp.wv.data, xna, v, activeSeq, dim, kvDim, lp.wv.name)

                    // Standardized RoPE forward helper
                    for (t in 0 until activeSeq) {
                        rope.apply(q, k, t, nHeads, nKvHeads, qOffset = t * dim, kOffset = t * kvDim)
                    }

                    // Causal GQA attention + numerically stable softmax
                    val probs = attProbs[l]
                    for (h in 0 until nHeads) {
                        val kvh = h / kvMul
                        for (t in 0 until activeSeq) {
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
                            for (s in (t + 1) until activeSeq) probs[pBase + s] = 0f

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
                    linearForward(lp.wo.data, ao, mx, activeSeq, dim, dim, lp.wo.name)
                    for (i in 0 until activeDim) mx[i] += xIn[i]

                    // Pre-FFN RMSNorm
                    val xnf = xnFfn[l]
                    for (t in 0 until activeSeq) {
                        val to = t * dim
                        var ss = 0f
                        for (i in 0 until dim) { val a = mx[to + i]; ss += a * a }
                        val invR = 1f / sqrt(ss / dim + eps)
                        check(invR.isFinite()) { "NaN/Inf invR in train layer $l ffn_norm" }
                        rmsFfn[l][t] = invR
                        for (i in 0 until dim) xnf[to + i] = mx[to + i] * invR * lp.ffnNorm.data[i]
                    }
                    TensorOps.checkFinite(xnf, "train.blk.$l.ffn_norm", 0, activeDim)

                    // SwiGLU MLP + Residual Add
                    linearForward(lp.wGate.data, xnf, gatePre[l], activeSeq, dim, hidden, lp.wGate.name)
                    linearForward(lp.wUp.data, xnf, upVal[l], activeSeq, dim, hidden, lp.wUp.name)
                    for (i in 0 until activeHidden) {
                        val g = gatePre[l][i]
                        val sg = g / (1f + exp(-g.coerceIn(-88f, 88f)))
                        siluGate[l][i] = sg
                        ffnAct[l][i] = sg * upVal[l][i]
                    }
                    linearForward(lp.wDown.data, ffnAct[l], xOut, activeSeq, hidden, dim, lp.wDown.name)
                    for (i in 0 until activeDim) xOut[i] += mx[i]
                }

                // Final RMSNorm + LM head (compute logits only for active non-zero weight tokens)
                val lastX = xLayers[nLayers]
                var firstLossPos = activeSeq
                for (t in 0 until activeSeq) {
                    if (stepWeights[t] > 0f && firstLossPos == activeSeq) firstLossPos = t
                    val to = t * dim
                    var ss = 0f
                    for (i in 0 until dim) { val a = lastX[to + i]; ss += a * a }
                    val invR = 1f / sqrt(ss / dim + eps)
                    rmsFinal[t] = invR
                    for (i in 0 until dim) finalNormOut[to + i] = lastX[to + i] * invR * finalNorm.data[i]
                }
                TensorOps.checkFinite(finalNormOut, "train.output_norm", 0, activeDim)
                val lmLossTokens = (activeSeq - firstLossPos).coerceAtLeast(1)
                linearForwardSlice(lmHead.data, finalNormOut, logits, firstLossPos, activeSeq, dim, vSize, lmHead.name)

                // 3. Cross-Entropy Loss + dLogits (with SFT token weighting & NaN/Inf guard)
                var loss = 0f
                if (firstLossPos > 0) dLogits.fill(0f, 0, firstLossPos * vSize)
                for (t in firstLossPos until activeSeq) {
                    val w = stepWeights[t]
                    val lo = t * vSize
                    if (w <= 0f) {
                        dLogits.fill(0f, lo, lo + vSize)
                        continue
                    }
                    val target = stepTargets[t]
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
                    loss -= w * ln(pTarget)
                    dLogits[lo + target] -= 1f
                    for (i in 0 until vSize) dLogits[lo + i] *= w
                }
                check(loss.isFinite()) { "NaN/Inf cross-entropy loss at step $step: $loss" }
                accumLoss += loss

                // 4. Backward pass: LM Head & Final RMSNorm
                dX.fill(0f, 0, activeDim)
                dTmp.fill(0f, 0, activeDim)
                linearBackwardSlice(lmHead.data, lmHead.grad, finalNormOut, dLogits, dTmp, firstLossPos, activeSeq, dim, vSize)
                rmsNormBackward(lastX, finalNorm.data, rmsFinal, dTmp, dX, finalNorm.grad, activeSeq, dim)

                // 5. Backward across Transformer layers
                for (l in nLayers - 1 downTo 0) {
                    val lp = layers[l]
                    val mx = midX[l]

                    linearBackward(lp.wDown.data, lp.wDown.grad, ffnAct[l], dX, dTmp, activeSeq, hidden, dim)
                    for (i in 0 until activeHidden) {
                        val df = dTmp[i]
                        val g = gatePre[l][i]
                        val sig = 1f / (1f + exp(-g.coerceIn(-88f, 88f)))
                        val dSilu = sig * (1f + g * (1f - sig))
                        dUp[i] = df * siluGate[l][i]
                        dGate[i] = df * upVal[l][i] * dSilu
                    }
                    dXPrev.fill(0f, 0, activeDim)
                    linearBackward(lp.wGate.data, lp.wGate.grad, xnFfn[l], dGate, dXPrev, activeSeq, dim, hidden)
                    linearBackwardAccum(lp.wUp.data, lp.wUp.grad, xnFfn[l], dUp, dXPrev, activeSeq, dim, hidden)

                    val dMid = x0
                    System.arraycopy(dX, 0, dMid, 0, activeDim)
                    rmsNormBackward(mx, lp.ffnNorm.data, rmsFfn[l], dXPrev, dMid, lp.ffnNorm.grad, activeSeq, dim)

                    linearBackward(lp.wo.data, lp.wo.grad, attOut[l], dMid, dAttOut, activeSeq, dim, dim)

                    dQ.fill(0f, 0, activeDim)
                    dK.fill(0f, 0, activeSeq * kvDim)
                    dV.fill(0f, 0, activeSeq * kvDim)
                    val probs = attProbs[l]
                    val q = qBuf[l]; val k = kBuf[l]; val v = vBuf[l]
                    for (h in 0 until nHeads) {
                        val kvh = h / kvMul
                        for (t in 0 until activeSeq) {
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
                    for (t in 0 until activeSeq) {
                        rope.applyBackward(dQ, dK, t, nHeads, nKvHeads, qOffset = t * dim, kOffset = t * kvDim)
                    }

                    dXPrev.fill(0f, 0, activeDim)
                    linearBackward(lp.wq.data, lp.wq.grad, xnAttn[l], dQ, dXPrev, activeSeq, dim, dim)
                    linearBackwardAccum(lp.wk.data, lp.wk.grad, xnAttn[l], dK, dXPrev, activeSeq, dim, kvDim)
                    linearBackwardAccum(lp.wv.data, lp.wv.grad, xnAttn[l], dV, dXPrev, activeSeq, dim, kvDim)

                    System.arraycopy(dMid, 0, dX, 0, activeDim)
                    rmsNormBackward(xLayers[l], lp.attnNorm.data, rmsAttn[l], dXPrev, dX, lp.attnNorm.grad, activeSeq, dim)
                }

                // Embedding backward
                for (t in 0 until activeSeq) {
                    val id = stepInputs[t]
                    val eo = id * dim
                    val to = t * dim
                    for (i in 0 until dim) tokEmb.grad[eo + i] += dX[to + i]
                }
            }

            val stepLoss = accumLoss / accumSteps.toFloat()
            if (step == 0) initialLoss = stepLoss
            finalLoss = stepLoss

            if (accumSteps > 1) {
                val invAccum = 1f / accumSteps.toFloat()
                allParams.parallelStream().forEach { p ->
                    val gArr = p.grad
                    for (i in gArr.indices) gArr[i] *= invAccum
                }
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
            allParams.parallelStream().forEach { p ->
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
                val totalToks = (step + 1) * accumSteps * seqLen
                val tps = if (elapsed > 0) totalToks * 1000f / elapsed else 0f
                val entry = TrainStepLog(step + 1, cfg.steps, stepLoss, lr, elapsed, tps)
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
            maxSeqLen = seqLen,
            ropeTheta = 10000f,
            ropeInterleaved = cfg.ropeInterleaved,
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

    private fun linearForwardSlice(
        w: FloatArray,
        x: FloatArray,
        out: FloatArray,
        startSeq: Int,
        endSeq: Int,
        inDim: Int,
        outDim: Int,
        layerName: String,
    ) {
        require(w.size == outDim * inDim) {
            "Trainer linearForwardSlice mismatch in '$layerName': w=${w.size}, expected [$outDim, $inDim]"
        }
        val count = (endSeq - startSeq).coerceAtLeast(0)
        if (count == 0) return
        fun computeToken(t: Int) {
            val xo = t * inDim
            val oo = t * outDim
            for (i in 0 until outDim) {
                val wo = i * inDim
                var sum0 = 0f
                var sum1 = 0f
                var j = 0
                while (j + 3 < inDim) {
                    sum0 += w[wo + j] * x[xo + j] + w[wo + j + 1] * x[xo + j + 1]
                    sum1 += w[wo + j + 2] * x[xo + j + 2] + w[wo + j + 3] * x[xo + j + 3]
                    j += 4
                }
                var sum = sum0 + sum1
                while (j < inDim) {
                    sum += w[wo + j] * x[xo + j]
                    j++
                }
                out[oo + i] = sum
            }
        }
        if (count >= 4 && count.toLong() * outDim * inDim >= 65536L) {
            IntStream.range(startSeq, endSeq).parallel().forEach { computeToken(it) }
        } else {
            for (t in startSeq until endSeq) computeToken(t)
        }
    }

    private fun linearBackwardSlice(
        w: FloatArray,
        dw: FloatArray,
        x: FloatArray,
        dy: FloatArray,
        dx: FloatArray,
        startSeq: Int,
        endSeq: Int,
        inDim: Int,
        outDim: Int,
    ) {
        val count = (endSeq - startSeq).coerceAtLeast(0)
        if (count == 0) return
        val parallelWork = count.toLong() * outDim * inDim >= 65536L
        fun accumDxToken(t: Int) {
            val xo = t * inDim
            val yo = t * outDim
            for (i in 0 until outDim) {
                val g = dy[yo + i]
                if (g == 0f) continue
                val wo = i * inDim
                var j = 0
                while (j + 3 < inDim) {
                    dx[xo + j] += g * w[wo + j]
                    dx[xo + j + 1] += g * w[wo + j + 1]
                    dx[xo + j + 2] += g * w[wo + j + 2]
                    dx[xo + j + 3] += g * w[wo + j + 3]
                    j += 4
                }
                while (j < inDim) {
                    dx[xo + j] += g * w[wo + j]
                    j++
                }
            }
        }
        fun accumDwRow(i: Int) {
            val wo = i * inDim
            for (t in startSeq until endSeq) {
                val g = dy[t * outDim + i]
                if (g == 0f) continue
                val xo = t * inDim
                var j = 0
                while (j + 3 < inDim) {
                    dw[wo + j] += g * x[xo + j]
                    dw[wo + j + 1] += g * x[xo + j + 1]
                    dw[wo + j + 2] += g * x[xo + j + 2]
                    dw[wo + j + 3] += g * x[xo + j + 3]
                    j += 4
                }
                while (j < inDim) {
                    dw[wo + j] += g * x[xo + j]
                    j++
                }
            }
        }
        if (parallelWork && count >= 4) {
            IntStream.range(startSeq, endSeq).parallel().forEach { accumDxToken(it) }
        } else {
            for (t in startSeq until endSeq) accumDxToken(t)
        }
        if (parallelWork && outDim >= 8) {
            IntStream.range(0, outDim).parallel().forEach { accumDwRow(it) }
        } else {
            for (i in 0 until outDim) accumDwRow(i)
        }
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
        fun computeToken(t: Int) {
            val xo = t * inDim
            val oo = t * outDim
            for (i in 0 until outDim) {
                val wo = i * inDim
                var sum0 = 0f
                var sum1 = 0f
                var j = 0
                while (j + 3 < inDim) {
                    sum0 += w[wo + j] * x[xo + j] + w[wo + j + 1] * x[xo + j + 1]
                    sum1 += w[wo + j + 2] * x[xo + j + 2] + w[wo + j + 3] * x[xo + j + 3]
                    j += 4
                }
                var sum = sum0 + sum1
                while (j < inDim) {
                    sum += w[wo + j] * x[xo + j]
                    j++
                }
                out[oo + i] = sum
            }
        }
        if (seq >= 4 && seq.toLong() * outDim * inDim >= 65536L) {
            IntStream.range(0, seq).parallel().forEach { computeToken(it) }
        } else {
            for (t in 0 until seq) computeToken(t)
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
        val parallelWork = seq.toLong() * outDim * inDim >= 65536L
        // 1. dx[t, j] += sum_i dy[t, i] * w[i, j] — disjoint across token t
        fun accumDxToken(t: Int) {
            val xo = t * inDim
            val yo = t * outDim
            for (i in 0 until outDim) {
                val g = dy[yo + i]
                if (g == 0f) continue
                val wo = i * inDim
                var j = 0
                while (j + 3 < inDim) {
                    dx[xo + j] += g * w[wo + j]
                    dx[xo + j + 1] += g * w[wo + j + 1]
                    dx[xo + j + 2] += g * w[wo + j + 2]
                    dx[xo + j + 3] += g * w[wo + j + 3]
                    j += 4
                }
                while (j < inDim) {
                    dx[xo + j] += g * w[wo + j]
                    j++
                }
            }
        }
        // 2. dw[i, j] += sum_t dy[t, i] * x[t, j] — disjoint across row i
        fun accumDwRow(i: Int) {
            val wo = i * inDim
            for (t in 0 until seq) {
                val g = dy[t * outDim + i]
                if (g == 0f) continue
                val xo = t * inDim
                var j = 0
                while (j + 3 < inDim) {
                    dw[wo + j] += g * x[xo + j]
                    dw[wo + j + 1] += g * x[xo + j + 1]
                    dw[wo + j + 2] += g * x[xo + j + 2]
                    dw[wo + j + 3] += g * x[xo + j + 3]
                    j += 4
                }
                while (j < inDim) {
                    dw[wo + j] += g * x[xo + j]
                    j++
                }
            }
        }

        if (parallelWork && seq >= 4) {
            IntStream.range(0, seq).parallel().forEach { accumDxToken(it) }
        } else {
            for (t in 0 until seq) accumDxToken(t)
        }
        if (parallelWork && outDim >= 8) {
            IntStream.range(0, outDim).parallel().forEach { accumDwRow(it) }
        } else {
            for (i in 0 until outDim) accumDwRow(i)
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

    /**
     * Exact function-preserving Net2WiderNet (widthFactor x) + Llama-Pro zero-init residual layer
     * expansion for progressive scaling of a converged Transformer core to a larger parameter budget.
     */
    fun expandModelProgressive(
        source: AxmModel,
        targetName: String,
        widthFactor: Int = 3,
        extraZeroLayers: Int = 1,
        seed: Long = 2026L,
    ): AxmModel {
        require(widthFactor >= 1)
        val sc = source.config
        val tieEmb = !source.hasTensor("output.weight")
        val d1 = sc.dim
        val h1 = sc.hiddenDim
        val kv1 = sc.kvDim
        val vSize = sc.vocabSize
        val d2 = d1 * widthFactor
        val h2 = h1 * widthFactor
        val kv2 = kv1 * widthFactor
        val nLayers2 = sc.nLayers + extraZeroLayers
        val rng = TokenSampler(seed)
        val invK = 1f / widthFactor.toFloat()

        fun expandMatrix(src: FloatArray, r1: Int, c1: Int, r2: Int, c2: Int, scaleByInvK: Boolean): FloatArray {
            val out = FloatArray(r2 * c2)
            val s = if (scaleByInvK) invK else 1f
            val rReps = r2 / r1
            val cReps = c2 / c1
            for (cr in 0 until rReps) {
                for (r in 0 until r1) {
                    val dstRow = (cr * r1 + r) * c2
                    val srcRow = r * c1
                    for (cc in 0 until cReps) {
                        val dstCol = dstRow + cc * c1
                        for (c in 0 until c1) {
                            out[dstCol + c] = src[srcRow + c] * s
                        }
                    }
                }
            }
            return out
        }

        fun expandVec(src: FloatArray, n1: Int, reps: Int, scale: Float = 1f): FloatArray {
            val out = FloatArray(n1 * reps)
            for (c in 0 until reps) {
                val off = c * n1
                for (i in 0 until n1) out[off + i] = src[i] * scale
            }
            return out
        }

        val tensors = ArrayList<AxmTensor>()
        val tokSrc = source.tensor("token_embd.weight").toFloatArray()
        tensors.add(AxmTensor.fromFloatArray("token_embd.weight", intArrayOf(vSize, d2), expandMatrix(tokSrc, vSize, d1, vSize, d2, scaleByInvK = false), DType.F32))

        for (l in 0 until sc.nLayers) {
            tensors.add(AxmTensor.fromFloatArray("blk.$l.attn_norm.weight", intArrayOf(d2), expandVec(source.tensor("blk.$l.attn_norm.weight").toFloatArray(), d1, widthFactor), DType.F32))
            tensors.add(AxmTensor.fromFloatArray("blk.$l.attn_q.weight", intArrayOf(d2, d2), expandMatrix(source.tensor("blk.$l.attn_q.weight").toFloatArray(), d1, d1, d2, d2, true), DType.F32))
            tensors.add(AxmTensor.fromFloatArray("blk.$l.attn_k.weight", intArrayOf(kv2, d2), expandMatrix(source.tensor("blk.$l.attn_k.weight").toFloatArray(), kv1, d1, kv2, d2, true), DType.F32))
            tensors.add(AxmTensor.fromFloatArray("blk.$l.attn_v.weight", intArrayOf(kv2, d2), expandMatrix(source.tensor("blk.$l.attn_v.weight").toFloatArray(), kv1, d1, kv2, d2, true), DType.F32))
            tensors.add(AxmTensor.fromFloatArray("blk.$l.attn_output.weight", intArrayOf(d2, d2), expandMatrix(source.tensor("blk.$l.attn_output.weight").toFloatArray(), d1, d1, d2, d2, true), DType.F32))
            tensors.add(AxmTensor.fromFloatArray("blk.$l.ffn_norm.weight", intArrayOf(d2), expandVec(source.tensor("blk.$l.ffn_norm.weight").toFloatArray(), d1, widthFactor), DType.F32))
            tensors.add(AxmTensor.fromFloatArray("blk.$l.ffn_gate.weight", intArrayOf(h2, d2), expandMatrix(source.tensor("blk.$l.ffn_gate.weight").toFloatArray(), h1, d1, h2, d2, true), DType.F32))
            tensors.add(AxmTensor.fromFloatArray("blk.$l.ffn_up.weight", intArrayOf(h2, d2), expandMatrix(source.tensor("blk.$l.ffn_up.weight").toFloatArray(), h1, d1, h2, d2, true), DType.F32))
            tensors.add(AxmTensor.fromFloatArray("blk.$l.ffn_down.weight", intArrayOf(d2, h2), expandMatrix(source.tensor("blk.$l.ffn_down.weight").toFloatArray(), d1, h1, d2, h2, true), DType.F32))
        }

        val std = 1f / sqrt(d2.toFloat()) * 0.5f
        for (l in sc.nLayers until nLayers2) {
            tensors.add(AxmTensor.fromFloatArray("blk.$l.attn_norm.weight", intArrayOf(d2), FloatArray(d2) { 1f }, DType.F32))
            tensors.add(AxmTensor.fromFloatArray("blk.$l.attn_q.weight", intArrayOf(d2, d2), initMat(d2 * d2, rng, std), DType.F32))
            tensors.add(AxmTensor.fromFloatArray("blk.$l.attn_k.weight", intArrayOf(kv2, d2), initMat(kv2 * d2, rng, std), DType.F32))
            tensors.add(AxmTensor.fromFloatArray("blk.$l.attn_v.weight", intArrayOf(kv2, d2), initMat(kv2 * d2, rng, std), DType.F32))
            tensors.add(AxmTensor.fromFloatArray("blk.$l.attn_output.weight", intArrayOf(d2, d2), FloatArray(d2 * d2), DType.F32))
            tensors.add(AxmTensor.fromFloatArray("blk.$l.ffn_norm.weight", intArrayOf(d2), FloatArray(d2) { 1f }, DType.F32))
            tensors.add(AxmTensor.fromFloatArray("blk.$l.ffn_gate.weight", intArrayOf(h2, d2), initMat(h2 * d2, rng, std), DType.F32))
            tensors.add(AxmTensor.fromFloatArray("blk.$l.ffn_up.weight", intArrayOf(h2, d2), initMat(h2 * d2, rng, std), DType.F32))
            tensors.add(AxmTensor.fromFloatArray("blk.$l.ffn_down.weight", intArrayOf(d2, h2), FloatArray(d2 * h2), DType.F32))
        }

        // If tied embeddings, scale output_norm by 1/widthFactor so the 3x summed logit dot product matches exact logits
        val outNormScale = if (tieEmb) invK else 1f
        tensors.add(AxmTensor.fromFloatArray("output_norm.weight", intArrayOf(d2), expandVec(source.tensor("output_norm.weight").toFloatArray(), d1, widthFactor, outNormScale), DType.F32))
        if (!tieEmb) {
            val outSrc = source.tensor("output.weight").toFloatArray()
            tensors.add(AxmTensor.fromFloatArray("output.weight", intArrayOf(vSize, d2), expandMatrix(outSrc, vSize, d1, vSize, d2, scaleByInvK = true), DType.F32))
        }

        val newCfg = sc.copy(
            name = targetName,
            dim = d2,
            hiddenDim = h2,
            nLayers = nLayers2,
            nHeads = sc.nHeads * widthFactor,
            nKvHeads = sc.nKvHeads * widthFactor,
            quantType = DType.F32,
        )
        return AxmModel(newCfg, source.vocab, tensors, sourceFormat = "AXMQ v2")
    }
}
