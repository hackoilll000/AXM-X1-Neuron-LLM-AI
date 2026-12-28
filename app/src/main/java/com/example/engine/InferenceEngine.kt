package com.example.engine

import kotlin.coroutines.coroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow

/**
 * Live inference telemetry emitted alongside streamed tokens.
 */
data class InferenceTelemetry(
    val promptTokens: Int,
    val generatedTokens: Int,
    val ttftMs: Double,
    val prefillTokPerSec: Double,
    val decodeTokPerSec: Double,
    val peakHeapMb: Double,
    val formatLabel: String,
    val quantLabel: String,
)

sealed interface StreamEvent {
    data class Token(val text: String, val tokenId: Int, val telemetry: InferenceTelemetry) : StreamEvent
    data class Done(val fullText: String, val telemetry: InferenceTelemetry) : StreamEvent
}

/**
 * Pure Kotlin autoregressive streaming inference runtime for AXM-X1: Neuron.
 * Implements modern Llama-style Pre-RMSNorm blocks, standardized RoPE layout,
 * single-row quantized embedding lookup, strict shape assertions, NaN/Inf guards,
 * streaming UTF-8 decoding, and safe KV-cache release on unload.
 */
class InferenceEngine(val model: AxmModel) {
    private val cfg = model.config
    val tokenizer = BpeTokenizer(model.vocab)
    private val rope = RopeCache(cfg.maxSeqLen, cfg.headDim, cfg.ropeTheta, cfg.ropeInterleaved)
    private val kvCache = KvCache(cfg.nLayers, cfg.maxSeqLen, cfg.kvDim)

    @Volatile
    var isReleased: Boolean = false
        private set

    // Pre-allocated single-token activation scratch buffers
    private val x = FloatArray(cfg.dim)
    private val xb = FloatArray(cfg.dim)
    private val xb2 = FloatArray(cfg.dim)
    private val q = FloatArray(cfg.dim)
    private val k = FloatArray(cfg.kvDim)
    private val v = FloatArray(cfg.kvDim)
    private val attOut = FloatArray(cfg.dim)
    private val attScratch = FloatArray(cfg.maxSeqLen)
    private val hb = FloatArray(cfg.hiddenDim)
    private val hb2 = FloatArray(cfg.hiddenDim)
    private val logits = FloatArray(cfg.vocabSize)

    private val tokEmb = model.tensor("token_embd.weight")
    private val finalNorm = model.tensor("output_norm.weight").toFloatArray()
    private val lmHead = if (model.hasTensor("output.weight")) model.tensor("output.weight") else tokEmb
    private val attnNorms = Array(cfg.nLayers) { l -> model.tensor("blk.$l.attn_norm.weight").toFloatArray() }
    private val wq = Array(cfg.nLayers) { l -> model.tensor("blk.$l.attn_q.weight") }
    private val wk = Array(cfg.nLayers) { l -> model.tensor("blk.$l.attn_k.weight") }
    private val wv = Array(cfg.nLayers) { l -> model.tensor("blk.$l.attn_v.weight") }
    private val wo = Array(cfg.nLayers) { l -> model.tensor("blk.$l.attn_output.weight") }
    private val ffnNorms = Array(cfg.nLayers) { l -> model.tensor("blk.$l.ffn_norm.weight").toFloatArray() }
    private val wGate = Array(cfg.nLayers) { l -> model.tensor("blk.$l.ffn_gate.weight") }
    private val wUp = Array(cfg.nLayers) { l -> model.tensor("blk.$l.ffn_up.weight") }
    private val wDown = Array(cfg.nLayers) { l -> model.tensor("blk.$l.ffn_down.weight") }

    init {
        require(tokEmb.shape.size == 2 && tokEmb.shape[0] == cfg.vocabSize && tokEmb.shape[1] == cfg.dim) {
            "Embedding shape mismatch in '${tokEmb.name}': expected [${cfg.vocabSize}, ${cfg.dim}], got ${tokEmb.shape.contentToString()}"
        }
        require(finalNorm.size == cfg.dim) {
            "Final norm mismatch in 'output_norm.weight': expected [${cfg.dim}], got [${finalNorm.size}]"
        }
    }

    /**
     * Releases KV cache and zeros scratch buffers when unloading a model.
     */
    fun release() {
        if (!isReleased) {
            isReleased = true
            kvCache.release()
            x.fill(0f); xb.fill(0f); xb2.fill(0f)
            q.fill(0f); k.fill(0f); v.fill(0f)
            attOut.fill(0f); attScratch.fill(0f)
            hb.fill(0f); hb2.fill(0f); logits.fill(0f)
        }
    }

    /**
     * Single-row embedding lookup — avoids dequantizing the whole vocab table on each step.
     */
    private fun embedLookup(tokenId: Int, dst: FloatArray) {
        val id = tokenId.coerceIn(0, cfg.vocabSize - 1)
        val dim = cfg.dim
        val raw = tokEmb.rawBytes
        when (tokEmb.dtype) {
            DType.F32 -> {
                var bo = id * dim * 4
                for (i in 0 until dim) {
                    val bits = (raw[bo].toInt() and 0xFF) or
                        ((raw[bo + 1].toInt() and 0xFF) shl 8) or
                        ((raw[bo + 2].toInt() and 0xFF) shl 16) or
                        ((raw[bo + 3].toInt() and 0xFF) shl 24)
                    dst[i] = java.lang.Float.intBitsToFloat(bits)
                    bo += 4
                }
            }
            DType.F16 -> {
                var bo = id * dim * 2
                for (i in 0 until dim) {
                    val h = ((raw[bo].toInt() and 0xFF) or ((raw[bo + 1].toInt() and 0xFF) shl 8)).toShort()
                    dst[i] = Quantization.halfToFloat(h)
                    bo += 2
                }
            }
            DType.Q8_0 -> {
                val bs = Quantization.BLOCK_SIZE
                val rowElemStart = id * dim
                if (dim % bs == 0) {
                    val blocksPerRow = dim / bs
                    val startBlock = rowElemStart / bs
                    for (b in 0 until blocksPerRow) {
                        val bo = (startBlock + b) * 34
                        val d = Quantization.halfToFloat(
                            ((raw[bo].toInt() and 0xFF) or ((raw[bo + 1].toInt() and 0xFF) shl 8)).toShort()
                        )
                        val outBase = b * bs
                        for (j in 0 until bs) {
                            dst[outBase + j] = raw[bo + 2 + j].toInt() * d
                        }
                    }
                } else {
                    for (i in 0 until dim) {
                        val elemIdx = rowElemStart + i
                        val blockIdx = elemIdx / bs
                        val inBlock = elemIdx % bs
                        val bo = blockIdx * 34
                        val d = Quantization.halfToFloat(
                            ((raw[bo].toInt() and 0xFF) or ((raw[bo + 1].toInt() and 0xFF) shl 8)).toShort()
                        )
                        dst[i] = raw[bo + 2 + inBlock].toInt() * d
                    }
                }
            }
            DType.Q4_0 -> {
                val bs = Quantization.BLOCK_SIZE
                val rowElemStart = id * dim
                if (dim % bs == 0) {
                    val blocksPerRow = dim / bs
                    val startBlock = rowElemStart / bs
                    for (b in 0 until blocksPerRow) {
                        val bo = (startBlock + b) * 18
                        val d = Quantization.halfToFloat(
                            ((raw[bo].toInt() and 0xFF) or ((raw[bo + 1].toInt() and 0xFF) shl 8)).toShort()
                        )
                        val outBase = b * bs
                        for (j in 0 until 16) {
                            val packed = raw[bo + 2 + j].toInt() and 0xFF
                            dst[outBase + j] = ((packed and 0x0F) - 8) * d
                            dst[outBase + j + 16] = (((packed ushr 4) and 0x0F) - 8) * d
                        }
                    }
                } else {
                    for (i in 0 until dim) {
                        val elemIdx = rowElemStart + i
                        val blockIdx = elemIdx / bs
                        val inBlock = elemIdx % bs
                        val bo = blockIdx * 18
                        val d = Quantization.halfToFloat(
                            ((raw[bo].toInt() and 0xFF) or ((raw[bo + 1].toInt() and 0xFF) shl 8)).toShort()
                        )
                        val packedByte = if (inBlock < 16) raw[bo + 2 + inBlock].toInt() and 0xFF
                        else raw[bo + 2 + (inBlock - 16)].toInt() and 0xFF
                        val qVal = if (inBlock < 16) (packedByte and 0x0F) - 8 else ((packedByte ushr 4) and 0x0F) - 8
                        dst[i] = qVal * d
                    }
                }
            }
        }
        TensorOps.checkFinite(dst, "embedLookup(token=$id)")
    }

    fun forwardToken(tokenId: Int, pos: Int): FloatArray {
        check(!isReleased) { "InferenceEngine.forwardToken() called after release()" }
        require(pos in 0 until cfg.maxSeqLen) { "pos=$pos exceeds maxSeqLen=${cfg.maxSeqLen}" }

        embedLookup(tokenId, x)

        for (l in 0 until cfg.nLayers) {
            // Pre-RMSNorm -> QKV -> RoPE -> Causal GQA -> Wo -> Residual Add
            TensorOps.rmsNorm(x, attnNorms[l], xb, cfg.normEps, "blk.$l.attn_norm")
            TensorOps.matmul(wq[l], xb, q, cfg.dim, cfg.dim)
            TensorOps.matmul(wk[l], xb, k, cfg.kvDim, cfg.dim)
            TensorOps.matmul(wv[l], xb, v, cfg.kvDim, cfg.dim)

            rope.apply(q, k, pos, cfg.nHeads, cfg.nKvHeads)
            kvCache.store(l, pos, k, v)

            TensorOps.gqaAttention(
                q = q,
                kvCache = kvCache,
                layer = l,
                pos = pos,
                nHeads = cfg.nHeads,
                nKvHeads = cfg.nKvHeads,
                headDim = cfg.headDim,
                attScratch = attScratch,
                out = attOut,
            )

            TensorOps.matmul(wo[l], attOut, xb2, cfg.dim, cfg.dim)
            for (i in 0 until cfg.dim) x[i] += xb2[i]

            // Pre-RMSNorm -> SwiGLU MLP -> Residual Add
            TensorOps.rmsNorm(x, ffnNorms[l], xb, cfg.normEps, "blk.$l.ffn_norm")
            TensorOps.matmul(wGate[l], xb, hb, cfg.hiddenDim, cfg.dim)
            TensorOps.matmul(wUp[l], xb, hb2, cfg.hiddenDim, cfg.dim)
            TensorOps.swiglu(hb, hb2, hb)
            TensorOps.matmul(wDown[l], hb, xb2, cfg.dim, cfg.hiddenDim)
            for (i in 0 until cfg.dim) x[i] += xb2[i]
        }

        // Final RMSNorm -> LM Head
        TensorOps.rmsNorm(x, finalNorm, xb, cfg.normEps, "output_norm")
        TensorOps.matmul(lmHead, xb, logits, cfg.vocabSize, cfg.dim)
        TensorOps.checkFinite(logits, "lm_head.logits")
        return logits
    }

    /**
     * Evaluates a token sequence cleanly and returns a copy of the final position logits.
     */
    fun evalLogits(tokenIds: IntArray): FloatArray {
        check(!isReleased) { "InferenceEngine.evalLogits() called after release()" }
        require(tokenIds.isNotEmpty() && tokenIds.size <= cfg.maxSeqLen) {
            "Sequence length ${tokenIds.size} out of bounds [1, ${cfg.maxSeqLen}]"
        }
        kvCache.clear()
        var out = logits
        for (pos in tokenIds.indices) {
            out = forwardToken(tokenIds[pos], pos)
        }
        return out.copyOf()
    }

    private fun preparePromptIds(
        rawPrompt: String,
        systemPrompt: String,
        template: ChatTemplate,
        addBos: Boolean,
    ): IntArray {
        val maxCtx = cfg.maxSeqLen.coerceAtLeast(2)
        val budget = (maxCtx - 16).coerceAtLeast(1)
        var promptIds = tokenizer.encode(
            tokenizer.formatPrompt(rawPrompt, systemPrompt, template),
            addBos = addBos,
        )
        if (promptIds.size > budget && systemPrompt.isNotBlank()) {
            promptIds = tokenizer.encode(
                tokenizer.formatPrompt(rawPrompt, "", template),
                addBos = addBos,
            )
        }
        val hardLimit = (maxCtx - 1).coerceAtLeast(1)
        if (promptIds.size > hardLimit) {
            val hasBosPrefix = addBos &&
                model.vocab.bosId in 0 until cfg.vocabSize &&
                promptIds.isNotEmpty() &&
                promptIds[0] == model.vocab.bosId &&
                hardLimit >= 2
            promptIds = if (hasBosPrefix) {
                val keepTail = hardLimit - 1
                intArrayOf(model.vocab.bosId) + promptIds.copyOfRange(promptIds.size - keepTail, promptIds.size)
            } else {
                promptIds.copyOfRange(promptIds.size - hardLimit, promptIds.size)
            }
        }
        return promptIds
    }

    private fun findStopStringIndex(text: CharSequence): Int {
        var earliest = -1
        for (stop in STOP_STRINGS) {
            val idx = text.indexOf(stop)
            if (idx >= 0 && (earliest < 0 || idx < earliest)) {
                earliest = idx
            }
        }
        return earliest
    }

    fun generateStream(
        secretPrompt: Secret<String>,
        systemPrompt: String = "",
        template: ChatTemplate = ChatTemplate.AXM_CHAT,
        maxTokens: Int = 64,
        samplerConfig: SamplerConfig = SamplerConfig(),
    ): Flow<StreamEvent> = flow {
        check(!isReleased) { "InferenceEngine.generateStream() called after release()" }
        val effectivePrompt = secretPrompt.withLocalOfflineScope { raw ->
            preparePromptIds(raw, systemPrompt, template, addBos = true)
        }
        kvCache.clear()

        val maxCtx = cfg.maxSeqLen
        val sampler = TokenSampler(samplerConfig.seed)
        val recent = IntArray(maxTokens + effectivePrompt.size)
        var recentCount = 0
        for (id in effectivePrompt) {
            if (recentCount < recent.size) recent[recentCount++] = id
        }

        val tStart = System.nanoTime()
        var lastLogits = logits
        for (pos in effectivePrompt.indices) {
            coroutineContext.ensureActive()
            lastLogits = forwardToken(effectivePrompt[pos], pos)
        }
        val tPrefillEnd = System.nanoTime()
        val prefillMs = (tPrefillEnd - tStart) / 1_000_000.0
        val prefillTps = if (prefillMs > 0.0) effectivePrompt.size * 1000.0 / prefillMs else 0.0

        val utf8Stream = Utf8StreamDecoder()
        val outText = StringBuilder()
        val generatedIds = ArrayList<Int>(maxTokens)
        var ttftMs = prefillMs
        var pos = effectivePrompt.size
        val decodeStart = System.nanoTime()
        var peakHeap = usedHeapMb()

        val steps = maxTokens.coerceAtMost((maxCtx - pos).coerceAtLeast(0))
        for (i in 0 until steps) {
            coroutineContext.ensureActive()
            val nextId = sampler.sample(lastLogits, recent, recentCount, samplerConfig)
            if (tokenizer.isStopToken(nextId)) break

            val prevLen = outText.length
            val piece = utf8Stream.push(tokenizer.tokenBytes(nextId))
            outText.append(piece)

            val stopIdx = findStopStringIndex(outText)
            if (stopIdx >= 0) {
                val cleanEmit = if (stopIdx > prevLen) outText.substring(prevLen, stopIdx) else ""
                outText.setLength(stopIdx)
                if (cleanEmit.isNotEmpty()) {
                    val now = System.nanoTime()
                    val telemetry = InferenceTelemetry(
                        promptTokens = effectivePrompt.size,
                        generatedTokens = generatedIds.size + 1,
                        ttftMs = if (i == 0) (now - tStart) / 1_000_000.0 else ttftMs,
                        prefillTokPerSec = prefillTps,
                        decodeTokPerSec = ((now - decodeStart) / 1_000_000.0).let { if (it > 0.0) (generatedIds.size + 1) * 1000.0 / it else 0.0 },
                        peakHeapMb = usedHeapMb().coerceAtLeast(peakHeap),
                        formatLabel = model.sourceFormat,
                        quantLabel = cfg.quantType.label,
                    )
                    emit(StreamEvent.Token(cleanEmit, nextId, telemetry))
                }
                break
            }

            generatedIds.add(nextId)
            if (recentCount < recent.size) recent[recentCount++] = nextId

            val now = System.nanoTime()
            if (i == 0) ttftMs = (now - tStart) / 1_000_000.0
            val decodeMs = (now - decodeStart) / 1_000_000.0
            val decodeTps = if (decodeMs > 0.0) generatedIds.size * 1000.0 / decodeMs else 0.0
            val heap = usedHeapMb()
            if (heap > peakHeap) peakHeap = heap

            val telemetry = InferenceTelemetry(
                promptTokens = effectivePrompt.size,
                generatedTokens = generatedIds.size,
                ttftMs = ttftMs,
                prefillTokPerSec = prefillTps,
                decodeTokPerSec = decodeTps,
                peakHeapMb = peakHeap,
                formatLabel = model.sourceFormat,
                quantLabel = cfg.quantType.label,
            )
            emit(StreamEvent.Token(piece, nextId, telemetry))

            if (pos < maxCtx - 1) {
                lastLogits = forwardToken(nextId, pos)
                pos++
            } else {
                break
            }
        }

        val tail = utf8Stream.flush()
        if (tail.isNotEmpty()) {
            outText.append(tail)
            val stopIdx = findStopStringIndex(outText)
            if (stopIdx >= 0) outText.setLength(stopIdx)
        }

        val decodeMs = (System.nanoTime() - decodeStart) / 1_000_000.0
        val finalTelemetry = InferenceTelemetry(
            promptTokens = effectivePrompt.size,
            generatedTokens = generatedIds.size,
            ttftMs = ttftMs,
            prefillTokPerSec = prefillTps,
            decodeTokPerSec = if (decodeMs > 0.0) generatedIds.size * 1000.0 / decodeMs else 0.0,
            peakHeapMb = peakHeap,
            formatLabel = model.sourceFormat,
            quantLabel = cfg.quantType.label,
        )
        emit(StreamEvent.Done(outText.toString().trim(), finalTelemetry))
    }

    /**
     * Synchronous deterministic generation helper for unit tests and CLI benchmarks.
     */
    fun generateBlocking(
        prompt: String,
        maxTokens: Int = 32,
        samplerConfig: SamplerConfig = SamplerConfig(),
        template: ChatTemplate = ChatTemplate.RAW,
        addBos: Boolean = true,
        systemPrompt: String = "",
    ): Pair<String, InferenceTelemetry> {
        check(!isReleased) { "InferenceEngine.generateBlocking() called after release()" }
        val secret = Secret.wrap(prompt)
        val eff = secret.withLocalOfflineScope { raw ->
            preparePromptIds(raw, systemPrompt, template, addBos = addBos)
        }
        kvCache.clear()

        val maxCtx = cfg.maxSeqLen
        val sampler = TokenSampler(samplerConfig.seed)
        val recent = IntArray(maxTokens + eff.size)
        var recentCount = 0
        for (id in eff) if (recentCount < recent.size) recent[recentCount++] = id

        val t0 = System.nanoTime()
        var lastLogits = logits
        for (p in eff.indices) lastLogits = forwardToken(eff[p], p)
        val t1 = System.nanoTime()
        val prefillMs = (t1 - t0) / 1_000_000.0

        val utf8Stream = Utf8StreamDecoder()
        val sb = StringBuilder()
        var ttftMs = prefillMs
        var gen = 0
        var pos = eff.size
        val td0 = System.nanoTime()
        val limit = maxTokens.coerceAtMost((maxCtx - pos).coerceAtLeast(0))
        for (i in 0 until limit) {
            val next = sampler.sample(lastLogits, recent, recentCount, samplerConfig)
            if (tokenizer.isStopToken(next)) break
            sb.append(utf8Stream.push(tokenizer.tokenBytes(next)))
            val stopIdx = findStopStringIndex(sb)
            if (stopIdx >= 0) {
                sb.setLength(stopIdx)
                break
            }
            gen++
            if (recentCount < recent.size) recent[recentCount++] = next
            if (i == 0) ttftMs = (System.nanoTime() - t0) / 1_000_000.0
            if (pos < maxCtx - 1) {
                lastLogits = forwardToken(next, pos)
                pos++
            } else {
                break
            }
        }
        sb.append(utf8Stream.flush())
        val stopIdx = findStopStringIndex(sb)
        if (stopIdx >= 0) sb.setLength(stopIdx)

        val tdMs = (System.nanoTime() - td0) / 1_000_000.0
        val tel = InferenceTelemetry(
            promptTokens = eff.size,
            generatedTokens = gen,
            ttftMs = ttftMs,
            prefillTokPerSec = if (prefillMs > 0.0) eff.size * 1000.0 / prefillMs else 0.0,
            decodeTokPerSec = if (tdMs > 0.0) gen * 1000.0 / tdMs else 0.0,
            peakHeapMb = usedHeapMb(),
            formatLabel = model.sourceFormat,
            quantLabel = cfg.quantType.label,
        )
        return sb.toString().trim() to tel
    }

    private fun usedHeapMb(): Double {
        val rt = Runtime.getRuntime()
        return (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)
    }

    companion object {
        private val STOP_STRINGS = listOf("<|im_end|>", "<|eot_id|>", "<|user|>", "<|eos|>", "<eos>", "\nQ:")
    }
}
