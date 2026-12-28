package com.example.engine

import kotlin.math.exp

/**
 * Deterministic sampling configuration for autoregressive decoding.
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
 * Deterministic SplitMix64 PRNG + Temperature / Top-K / Top-P (Nucleus) / Min-P / Repetition Penalty sampler.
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
        val n = logits.size
        val work = logits.copyOf()

        // Repetition penalty
        if (cfg.repetitionPenalty != 1.0f && recentCount > 0) {
            val penalty = cfg.repetitionPenalty
            for (i in 0 until recentCount) {
                val id = recentTokens[i]
                if (id in 0 until n) {
                    work[id] = if (work[id] > 0f) work[id] / penalty else work[id] * penalty
                }
            }
        }

        // Greedy decode
        if (cfg.temperature <= 0.0f) {
            var bestIdx = 0
            var bestVal = work[0]
            for (i in 1 until n) {
                if (work[i] > bestVal) {
                    bestVal = work[i]
                    bestIdx = i
                }
            }
            return bestIdx
        }

        // Temperature scaling + stable softmax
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
        val invSum = if (sum > 0f) 1f / sum else 1f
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
