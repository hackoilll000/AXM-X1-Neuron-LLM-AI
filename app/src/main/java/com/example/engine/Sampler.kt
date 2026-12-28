package com.example.engine

import kotlin.math.exp

/**
 * Deterministic sampling configuration for autoregressive decoding in AXM-X1: Neuron.
 */
data class SamplerConfig(
    val temperature: Float = 0.7f,
    val topK: Int = 40,
    val topP: Float = 0.9f,
    val minP: Float = 0.05f,
    val repetitionPenalty: Float = 1.1f,
    val seed: Long = 42L,
)

/**
 * Deterministic SplitMix64 PRNG + Strict Argmax (temp <= 0.0) + Top-K / Top-P / Min-P sampler.
 */
class TokenSampler(private var state: Long) {

    private fun nextULong(): Long {
        state += -0x61c8864680b583ebL
        var z = state
        z = (z xor (z ushr 30)) * -0x40a7b892e31b1a47L
        z = (z xor (z ushr 27)) * -0x6b2fb644ecceee15L
        return z xor (z ushr 31)
    }

    fun nextFloat(): Float = ((nextULong() ushr 40).toLong() / 16777216.0f)

    fun sample(logits: FloatArray, recentTokens: IntArray, recentCount: Int, cfg: SamplerConfig): Int {
        require(logits.isNotEmpty()) { "Logits array must not be empty" }
        val n = logits.size

        // Strict greedy argmax when temperature <= 0.0:
        // Zero PRNG consumption, zero repetition-penalty distortion, deterministic lowest-index tie-break.
        if (cfg.temperature <= 0.0f) {
            var bestIdx = -1
            var bestVal = Float.NEGATIVE_INFINITY
            for (i in 0 until n) {
                val v = logits[i]
                if (!v.isFinite()) continue
                if (bestIdx == -1 || v > bestVal) {
                    bestVal = v
                    bestIdx = i
                }
            }
            check(bestIdx >= 0) { "All logits are NaN/Inf during greedy argmax" }
            return bestIdx
        }

        val work = logits.copyOf()
        for (i in 0 until n) {
            check(work[i].isFinite()) { "Non-finite logit at token $i: ${work[i]}" }
        }

        // Repetition penalty (applied only during stochastic sampling)
        if (cfg.repetitionPenalty != 1.0f && recentCount > 0) {
            val penalty = cfg.repetitionPenalty
            for (i in 0 until recentCount) {
                val id = recentTokens[i]
                if (id in 0 until n) {
                    work[id] = if (work[id] > 0f) work[id] / penalty else work[id] * penalty
                }
            }
        }

        // Temperature scaling + numerically stable softmax
        val invTemp = 1f / cfg.temperature
        var maxLogit = Float.NEGATIVE_INFINITY
        for (i in 0 until n) {
            val v = work[i] * invTemp
            work[i] = v
            if (v > maxLogit) maxLogit = v
        }

        val probs = FloatArray(n)
        var sum = 0f
        var maxProb = 0f
        for (i in 0 until n) {
            val p = exp((work[i] - maxLogit).coerceIn(-88f, 0f))
            probs[i] = p
            sum += p
        }
        check(sum.isFinite() && sum > 0f) { "Non-finite softmax denominator in TokenSampler: $sum" }
        val invSum = 1f / sum
        for (i in 0 until n) {
            probs[i] *= invSum
            if (probs[i] > maxProb) maxProb = probs[i]
        }

        // Min-P filter
        val minThreshold = maxProb * cfg.minP.coerceIn(0f, 1f)
        val candidates = ArrayList<Pair<Int, Float>>(n.coerceAtMost(256))
        for (i in 0 until n) {
            if (probs[i] >= minThreshold && probs[i] > 0f) {
                candidates.add(i to probs[i])
            }
        }
        if (candidates.isEmpty()) return 0

        candidates.sortByDescending { it.second }

        // Top-K truncation
        val kLimit = if (cfg.topK in 1 until candidates.size) cfg.topK else candidates.size
        // Top-P (nucleus) truncation
        var cumulative = 0f
        var cutoff = 0
        val topP = cfg.topP.coerceIn(0.01f, 1f)
        while (cutoff < kLimit) {
            cumulative += candidates[cutoff].second
            cutoff++
            if (cumulative >= topP) break
        }

        val r = nextFloat() * cumulative
        var acc = 0f
        for (i in 0 until cutoff) {
            acc += candidates[i].second
            if (r <= acc) return candidates[i].first
        }
        return candidates[cutoff - 1].first
    }
}
