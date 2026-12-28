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
 * Pure Kotlin autoregressive streaming inference runtime with contiguous KvCache,
 * precomputed RoPE tables, and AXM-SEC-201 style Secret<String> zero-trust isolation.
 */
class InferenceEngine(val model: AxmModel) {
    private val cfg = model.config
    private val tokenizer = BpeTokenizer(model.vocab)
    private val rope = RopeCache(cfg.maxSeqLen, cfg.headDim, cfg.ropeTheta)
    private val kvCache = KvCache(cfg.nLayers, cfg.maxSeqLen, cfg.kvDim)

    // Pre-allocated single-token activation scratch buffers (zero GC churn during decode)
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

    private fun embedLookup(tokenId: Int, dst: FloatArray) {
        val id = tokenId.coerceIn(0, cfg.vocabSize - 1)
        when (tokEmb.dtype) {
            DType.F32 -> {
                var bo = id * cfg.dim * 4
                val raw = tokEmb.rawBytes
                for (i in 0 until cfg.dim) {
                    val bits = (raw[bo].toInt() and 0xFF) or
                        ((raw[bo + 1].toInt() and 0xFF) shl 8) or
                        ((raw[bo + 2].toInt() and 0xFF) shl 16) or
                        ((raw[bo + 3].toInt() and 0xFF) shl 24)
                    dst[i] = java.lang.Float.intBitsToFloat(bits)
                    bo += 4
                }
            }
            else -> {
                val all = tokEmb.toFloatArray()
                System.arraycopy(all, id * cfg.dim, dst, 0, cfg.dim)
            }
        }
    }

    fun forwardToken(tokenId: Int, pos: Int): FloatArray {
        embedLookup(tokenId, x)

        for (l in 0 until cfg.nLayers) {
            TensorOps.rmsNorm(x, attnNorms[l], xb, cfg.normEps)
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

            TensorOps.rmsNorm(x, ffnNorms[l], xb, cfg.normEps)
            TensorOps.matmul(wGate[l], xb, hb, cfg.hiddenDim, cfg.dim)
            TensorOps.matmul(wUp[l], xb, hb2, cfg.hiddenDim, cfg.dim)
            TensorOps.swiglu(hb, hb2, hb)
            TensorOps.matmul(wDown[l], hb, xb2, cfg.dim, cfg.hiddenDim)
            for (i in 0 until cfg.dim) x[i] += xb2[i]
        }

        TensorOps.rmsNorm(x, finalNorm, xb, cfg.normEps)
        TensorOps.matmul(lmHead, xb, logits, cfg.vocabSize, cfg.dim)
        return logits
    }

    /**
     * Streams tokens from a zero-trust wrapped `Secret<String>` prompt.
     */
    fun generateStream(
        secretPrompt: Secret<String>,
        systemPrompt: String = "",
        template: ChatTemplate = ChatTemplate.AXM_CHAT,
        maxTokens: Int = 64,
        samplerConfig: SamplerConfig = SamplerConfig(),
    ): Flow<StreamEvent> = flow {
        val promptText = secretPrompt.withLocalOfflineScope { raw ->
            tokenizer.formatPrompt(raw, systemPrompt, template)
        }
        val promptIds = tokenizer.encode(promptText, addBos = true)
        kvCache.clear()

        val maxCtx = cfg.maxSeqLen
        val effectivePrompt = if (promptIds.size >= maxCtx - 2) {
            promptIds.copyOfRange(promptIds.size - (maxCtx - 2), promptIds.size)
        } else {
            promptIds
        }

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

        val outText = StringBuilder()
        val generatedIds = ArrayList<Int>(maxTokens)
        var ttftMs = prefillMs
        var pos = effectivePrompt.size
        val decodeStart = System.nanoTime()
        var peakHeap = usedHeapMb()

        val steps = maxTokens.coerceAtMost(maxCtx - pos)
        for (i in 0 until steps) {
            coroutineContext.ensureActive()
            val nextId = sampler.sample(lastLogits, recent, recentCount, samplerConfig)
            if (nextId == model.vocab.eosId && i > 2) break

            val piece = tokenizer.decodeToken(nextId)
            generatedIds.add(nextId)
            outText.append(piece)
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
            }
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
        emit(StreamEvent.Done(outText.toString(), finalTelemetry))
    }

    /**
     * Synchronous generation helper for unit tests and CLI-style benchmarks.
     */
    fun generateBlocking(
        prompt: String,
        maxTokens: Int = 32,
        samplerConfig: SamplerConfig = SamplerConfig(),
    ): Pair<String, InferenceTelemetry> {
        val secret = Secret.wrap(prompt)
        val promptIds = secret.withLocalOfflineScope { tokenizer.encode(it, addBos = true) }
        kvCache.clear()
        val maxCtx = cfg.maxSeqLen
        val eff = if (promptIds.size >= maxCtx - 2) promptIds.copyOfRange(promptIds.size - (maxCtx - 2), promptIds.size) else promptIds
        val sampler = TokenSampler(samplerConfig.seed)
        val recent = IntArray(maxTokens + eff.size)
        var recentCount = 0
        for (id in eff) if (recentCount < recent.size) recent[recentCount++] = id

        val t0 = System.nanoTime()
        var lastLogits = logits
        for (p in eff.indices) lastLogits = forwardToken(eff[p], p)
        val t1 = System.nanoTime()
        val prefillMs = (t1 - t0) / 1_000_000.0

        val sb = StringBuilder()
        var ttftMs = prefillMs
        var gen = 0
        var pos = eff.size
        val td0 = System.nanoTime()
        val limit = maxTokens.coerceAtMost(maxCtx - pos)
        for (i in 0 until limit) {
            val next = sampler.sample(lastLogits, recent, recentCount, samplerConfig)
            if (next == model.vocab.eosId && i > 2) break
            sb.append(tokenizer.decodeToken(next))
            gen++
            if (recentCount < recent.size) recent[recentCount++] = next
            if (i == 0) ttftMs = (System.nanoTime() - t0) / 1_000_000.0
            if (pos < maxCtx - 1) {
                lastLogits = forwardToken(next, pos)
                pos++
            }
        }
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
        return sb.toString() to tel
    }

    private fun usedHeapMb(): Double {
        val rt = Runtime.getRuntime()
        return (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)
    }
}
