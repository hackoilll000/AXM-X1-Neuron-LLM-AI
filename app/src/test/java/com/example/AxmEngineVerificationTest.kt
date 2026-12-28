package com.example

import com.example.engine.AxmModel
import com.example.engine.AxmTensor
import com.example.engine.AxmqCodec
import com.example.engine.AxmtokCodec
import com.example.engine.BpeTokenizer
import com.example.engine.ChatTemplate
import com.example.engine.DType
import com.example.engine.GgufCodec
import com.example.engine.InferenceEngine
import com.example.engine.LrSchedule
import com.example.engine.ModelConfig
import com.example.engine.Quantization
import com.example.engine.RopeCache
import com.example.engine.RopeLayout
import com.example.engine.SamplerConfig
import com.example.engine.Secret
import com.example.engine.TensorOps
import com.example.engine.TokenSampler
import com.example.engine.TrainConfig
import com.example.engine.TransformerTrainer
import java.io.File
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * AXM-X1: Neuron mandatory 6-check verification suite (`axm-x1 test`).
 */
class AxmEngineVerificationTest {

    private fun buildTinyModel(
        quant: DType = DType.F32,
        ropeLayout: RopeLayout = RopeLayout.SPLIT_HALF,
        seed: Long = 77L,
    ): AxmModel {
        val vocab = BpeTokenizer.trainBpeVocab("Hi! AXM-X1 Neuron offline test.", 270)
        val vSize = vocab.tokens.size
        val dim = 32
        val hidden = 64
        val nLayers = 2
        val nHeads = 4
        val nKvHeads = 4
        val kvDim = dim
        val rng = TokenSampler(seed)
        fun randTensor(name: String, rows: Int, cols: Int): AxmTensor {
            val data = FloatArray(rows * cols) { (rng.nextFloat() - 0.5f) * 0.2f }
            return AxmTensor.fromFloatArray(name, intArrayOf(rows, cols), data, quant)
        }
        fun ones(name: String, n: Int) =
            AxmTensor.fromFloatArray(name, intArrayOf(n), FloatArray(n) { 1f }, DType.F32)

        val tensors = buildList {
            add(randTensor("token_embd.weight", vSize, dim))
            for (l in 0 until nLayers) {
                add(ones("blk.$l.attn_norm.weight", dim))
                add(randTensor("blk.$l.attn_q.weight", dim, dim))
                add(randTensor("blk.$l.attn_k.weight", kvDim, dim))
                add(randTensor("blk.$l.attn_v.weight", kvDim, dim))
                add(randTensor("blk.$l.attn_output.weight", dim, dim))
                add(ones("blk.$l.ffn_norm.weight", dim))
                add(randTensor("blk.$l.ffn_gate.weight", hidden, dim))
                add(randTensor("blk.$l.ffn_up.weight", hidden, dim))
                add(randTensor("blk.$l.ffn_down.weight", dim, hidden))
            }
            add(ones("output_norm.weight", dim))
            add(randTensor("output.weight", vSize, dim))
        }
        val cfg = ModelConfig(
            name = "axm-x1-test",
            architecture = "llama",
            vocabSize = vSize,
            dim = dim,
            hiddenDim = hidden,
            nLayers = nLayers,
            nHeads = nHeads,
            nKvHeads = nKvHeads,
            maxSeqLen = 64,
            ropeTheta = 10000f,
            ropeLayout = ropeLayout,
            normEps = 1e-5f,
            quantType = quant,
        )
        return AxmModel(cfg, vocab, tensors, sourceFormat = "AXMQ v2")
    }

    @Test
    fun check1_tokenizerRoundTripAndSpecialIds() {
        val sampleCorpus = "fn main() -> i32 { return 42; } // AXM-X1: Neuron UTF-8 café naïve 🚀"
        val vocab = BpeTokenizer.trainBpeVocab(sampleCorpus, 280)
        // Exact special token ID assertions
        assertEquals(0, vocab.padId)
        assertEquals(1, vocab.bosId)
        assertEquals(2, vocab.eosId)
        assertEquals(3, vocab.userId)
        assertEquals(4, vocab.assistantId)
        assertEquals("<|pad|>", vocab.tokens[0])
        assertEquals("<|bos|>", vocab.tokens[1])
        assertEquals("<|eos|>", vocab.tokens[2])
        assertEquals("<|user|>", vocab.tokens[3])
        assertEquals("<|assistant|>", vocab.tokens[4])

        // Persist and reload .axmtok token shard
        val tokBytes = AxmtokCodec.encode(vocab)
        val reloadedVocab = AxmtokCodec.decode(tokBytes)
        val tok = BpeTokenizer(reloadedVocab)

        val cases = listOf(
            "Hi",
            "Hello, world! 1234567890 ~!@#\$%^&*()_+-=[]{}|;':\",./<>?",
            "fn matmul(a: *f32, b: *f32) -> f32 { return a[0] * b[0]; }\n\t// tab+newline",
            "UTF-8 multilingual: café, naïve, Ω≈ç√∫, 日本語, 🧠⚡",
        )
        for (c in cases) {
            val encoded = tok.encode(c, addBos = false)
            val decoded = tok.decode(encoded, skipSpecialTokens = true)
            assertEquals("Round-trip failed for: $c", c, decoded)
        }
        // Verify chat template maps to exact special token IDs
        val chatPrompt = tok.formatPrompt("Hi", "", ChatTemplate.AXM_CHAT)
        val chatIds = tok.encode(chatPrompt, addBos = true)
        assertEquals(BpeTokenizer.BOS_ID, chatIds[0])
        assertEquals(BpeTokenizer.USER_ID, chatIds[1])
        assertTrue(chatIds.contains(BpeTokenizer.EOS_ID))
        assertEquals(BpeTokenizer.ASSISTANT_ID, chatIds.last())

        println("[PASS] Tokenizer round-trip (ASCII, punctuation, code, UTF-8)")
    }

    @Test
    fun check2_singleLayerMathQuantAndShapeAssertions() {
        val n = 16
        val eps = 1e-5f
        val x = FloatArray(n) { i -> (i - 7.5f) * 0.37f }
        val w = FloatArray(n) { i -> 0.8f + i * 0.03f }

        // 1. RMSNorm reference
        val outNorm = FloatArray(n)
        TensorOps.rmsNorm(x, w, outNorm, eps, "test_rms")
        var ss = 0.0
        for (v in x) ss += v * v
        val invRms = 1.0 / sqrt(ss / n + eps)
        var maxErrRms = 0.0
        for (i in 0 until n) {
            val ref = x[i] * invRms * w[i]
            maxErrRms = maxOf(maxErrRms, abs(outNorm[i] - ref))
        }
        assertTrue("RMSNorm err=$maxErrRms", maxErrRms < 1e-5)

        // 2. Softmax reference
        val logits = FloatArray(n) { i -> (i * 0.7f) - 4.0f }
        val sm = logits.copyOf()
        TensorOps.softmaxStable(sm, 0, n, "test_softmax")
        val maxL = logits.maxOrNull()!!.toDouble()
        val exps = DoubleArray(n) { i -> exp(logits[i] - maxL) }
        val sumExp = exps.sum()
        var maxErrSm = 0.0
        for (i in 0 until n) {
            maxErrSm = maxOf(maxErrSm, abs(sm[i] - exps[i] / sumExp))
        }
        assertTrue("Softmax err=$maxErrSm", maxErrSm < 1e-5)

        // 3. SwiGLU reference
        val gate = FloatArray(n) { i -> (i - 8) * 0.45f }
        val up = FloatArray(n) { i -> (i - 4) * 0.3f }
        val sw = FloatArray(n)
        TensorOps.swiglu(gate, up, sw)
        var maxErrSw = 0.0
        for (i in 0 until n) {
            val g = gate[i].toDouble()
            val ref = (g / (1.0 + exp(-g))) * up[i].toDouble()
            maxErrSw = maxOf(maxErrSw, abs(sw[i] - ref))
        }
        assertTrue("SwiGLU err=$maxErrSw", maxErrSw < 1e-5)

        // 4. RoPE reference (both split_half and interleaved)
        val headDim = 8
        val theta = 10000f
        val pos = 5
        for (layout in RopeLayout.entries) {
            val rope = RopeCache(16, headDim, theta, layout)
            val q = FloatArray(headDim) { i -> (i + 1) * 0.25f }
            val k = FloatArray(headDim) { i -> (i + 2) * 0.15f }
            val qOrig = q.copyOf()
            rope.apply(q, k, pos, 1, 1)
            val half = headDim / 2
            var maxErrRope = 0.0
            for (i in 0 until half) {
                val freq = 1.0 / theta.toDouble().pow((2.0 * i) / headDim.toDouble())
                val ang = pos * freq
                val c = cos(ang); val s = sin(ang)
                val i0 = if (layout == RopeLayout.INTERLEAVED) 2 * i else i
                val i1 = if (layout == RopeLayout.INTERLEAVED) 2 * i + 1 else i + half
                val r0 = qOrig[i0] * c - qOrig[i1] * s
                val r1 = qOrig[i0] * s + qOrig[i1] * c
                maxErrRope = maxOf(maxErrRope, abs(q[i0] - r0), abs(q[i1] - r1))
            }
            assertTrue("RoPE($layout) err=$maxErrRope", maxErrRope < 1e-5)
            // Verify inverse RoPE recovers original vector
            rope.applyBackward(q, k, pos, 1, 1)
            val invErr = q.indices.maxOf { abs(q[it] - qOrig[it]) }
            assertTrue("RoPE inverse($layout) err=$invErr", invErr < 1e-5f)
        }

        // 5. Quantization Q8_0 & Q4_0 vs F32 single-tensor check + strict shape mismatch check
        val vec = FloatArray(64) { i -> ((i - 32) / 32f) * 0.5f }
        val q8Err = vec.indices.maxOf { abs(vec[it] - Quantization.dequantize(Quantization.quantize(vec, DType.Q8_0), 64, DType.Q8_0)[it]) }
        val q4Err = vec.indices.maxOf { abs(vec[it] - Quantization.dequantize(Quantization.quantize(vec, DType.Q4_0), 64, DType.Q4_0)[it]) }
        assertTrue("Q8_0 err=$q8Err", q8Err < 0.01f)
        assertTrue("Q4_0 err=$q4Err", q4Err < 0.08f)

        val badW = AxmTensor.fromFloatArray("blk.0.attn_q.weight", intArrayOf(4, 8), FloatArray(32), DType.F32)
        val mismatchThrown = runCatching {
            TensorOps.matmul(badW, FloatArray(4), FloatArray(4), outDim = 4, inDim = 4)
        }.exceptionOrNull()?.message?.contains("blk.0.attn_q.weight") == true
        assertTrue("Matmul must assert shape with tensor/layer name", mismatchThrown)

        println("[PASS] Single-layer math check (RMSNorm, RoPE, Softmax, SwiGLU vs reference, error < 1e-5)")
    }

    @Test
    fun check3_causalMaskFutureTokenIsolation() {
        val model = buildTinyModel(quant = DType.F32, seed = 101L)
        val engineA = InferenceEngine(model)
        val engineB = InferenceEngine(model)

        // Prefix tokens at positions 0, 1, 2
        val prefix = intArrayOf(1, 35, 72)
        var logitsAtTA = FloatArray(0)
        for (pos in prefix.indices) {
            logitsAtTA = engineA.forwardToken(prefix[pos], pos).copyOf()
        }
        // Feed future token 99 at t+1 on engineA — logits at t were already computed before t+1!
        // Also evaluate prefix on engineB, then feed a DIFFERENT future token 180 at t+1, and check
        // both prefix logits at t AND verify causal invariance when re-running prefix before different tails.
        val logitsPrefixOnly = engineB.evalLogits(prefix)
        assertArrayEquals(logitsAtTA, logitsPrefixOnly, 0.0f)

        // Re-verify step-by-step: at pos=2 (t), changing token at pos=3 (t+1) cannot affect pos=2 logits
        val seq1 = intArrayOf(1, 35, 72, 99)
        val seq2 = intArrayOf(1, 35, 72, 180)
        val eng1 = InferenceEngine(model)
        val eng2 = InferenceEngine(model)
        for (p in 0..2) {
            val l1 = eng1.forwardToken(seq1[p], p).copyOf()
            val l2 = eng2.forwardToken(seq2[p], p).copyOf()
            val diff = l1.indices.maxOf { abs(l1[it] - l2[it]) }
            assertEquals("Causal violation at pos=$p: diff=$diff", 0.0f, diff, 0.0f)
        }
        // Feed different t+1 tokens; confirm future step logits diverge as expected
        val lNext1 = eng1.forwardToken(seq1[3], 3).copyOf()
        val lNext2 = eng2.forwardToken(seq2[3], 3).copyOf()
        val diffFuture = lNext1.indices.maxOf { abs(lNext1[it] - lNext2[it]) }
        assertTrue("Expected distinct logits for distinct t+1 tokens", diffFuture > 1e-4f)

        eng1.release(); eng2.release(); engineA.release(); engineB.release()
        println("[PASS] Causal mask check (changing future token t+1 does NOT alter logits at token t)")
    }

    @Test
    fun check4_determinismTempZeroOnHi() {
        val model = buildTinyModel(quant = DType.Q8_0, seed = 2025L)
        val engine = InferenceEngine(model)
        val greedy = SamplerConfig(temperature = 0.0f, repetitionPenalty = 1.3f, seed = 999L)

        val (out1, tel1) = engine.generateBlocking("Hi", maxTokens = 24, samplerConfig = greedy, template = ChatTemplate.AXM_CHAT)
        val (out2, tel2) = engine.generateBlocking("Hi", maxTokens = 24, samplerConfig = greedy, template = ChatTemplate.AXM_CHAT)

        assertTrue("Expected generated tokens > 0", tel1.generatedTokens > 0)
        assertEquals(tel1.generatedTokens, tel2.generatedTokens)
        assertEquals("Bit-identical deterministic output failed at temp=0.0", out1, out2)

        // Also confirm TokenSampler strict argmax ignores repetitionPenalty & PRNG when temp == 0.0
        val samplerA = TokenSampler(1L)
        val samplerB = TokenSampler(99999L)
        val testLogits = floatArrayOf(-1.0f, 3.5f, 2.0f, 3.5f, 0.5f)
        val recent = intArrayOf(1, 1, 1)
        val idA = samplerA.sample(testLogits, recent, recent.size, greedy)
        val idB = samplerB.sample(testLogits, IntArray(0), 0, greedy)
        assertEquals(1, idA)
        assertEquals(idA, idB)

        // Confirm Secret<T> privacy wrapper redacts raw prompt
        val sec = Secret.wrap("Hi")
        assertFalse(sec.toString().contains("Hi"))
        engine.release()
        println("[PASS] Determinism check (temp=0 twice on \"Hi\" gives bit-identical output)")
    }

    @Test
    fun check5_tinyOverfitSanityTest200Steps() {
        val paragraph = "AXM-X1 Neuron is an offline transformer engine running locally without network access."
        val cfg = TrainConfig(
            modelName = "axm-x1-nano-overfit",
            dim = 64,
            hiddenDim = 128,
            nLayers = 2,
            nHeads = 4,
            nKvHeads = 4,
            seqLen = 40,
            vocabTarget = 290,
            steps = 200,
            learningRate = 2.0e-2f,
            weightDecay = 0.0f,
            lrSchedule = LrSchedule.WSD,
            ropeLayout = RopeLayout.SPLIT_HALF,
            seed = 42L,
            exportQuant = DType.F32,
            logEvery = 50,
        )
        val result = TransformerTrainer.train(paragraph, cfg)
        assertTrue(
            "Overfit loss must drop below 0.2, got ${result.finalLoss} (initial=${result.initialLoss})",
            result.finalLoss < 0.2f,
        )

        val engine = InferenceEngine(result.model)
        val prefix = "AXM-X1 Neuron is an offline "
        val (gen, _) = engine.generateBlocking(
            prompt = prefix,
            maxTokens = 32,
            samplerConfig = SamplerConfig(temperature = 0.0f),
            template = ChatTemplate.RAW,
            addBos = true,
        )
        assertTrue(
            "Expected greedy generation to reproduce paragraph continuation, got: '$gen'",
            gen.contains("transformer engine"),
        )
        engine.release()
        println("[PASS] Tiny overfit sanity test (nano preset on 1 short paragraph for 200 steps; loss < 0.2 and reproduces text) [loss=${"%.4f".format(result.initialLoss)}->${"%.4f".format(result.finalLoss)}]")
    }

    @Test
    fun check6_saveFreeReloadIdenticalLogits() {
        val model = buildTinyModel(quant = DType.Q8_0, ropeLayout = RopeLayout.INTERLEAVED, seed = 555L)
        val probe = intArrayOf(1, 3, 75, 110, 4)

        // 1. Evaluate logits before save & free
        val eng1 = InferenceEngine(model)
        val logitsBefore = eng1.evalLogits(probe)

        // 2. Save .axmq / .axmckpt + .axmtok + .gguf
        val axmqBytes = AxmqCodec.encode(model)
        val ggufBytes = GgufCodec.encode(model)
        val axmtokBytes = AxmtokCodec.encode(model.vocab)

        // 3. Free engine & verify freed KV cache cannot be reused
        eng1.release()
        assertTrue(eng1.isReleased)
        val freedRejected = runCatching { eng1.forwardToken(1, 0) }.isFailure
        assertTrue("Freed engine MUST reject forwardToken()", freedRejected)

        // 4. Reload from .axmq and .gguf and verify bit-identical logits & ropeLayout
        val reloadedAxmq = AxmqCodec.decode(axmqBytes)
        val reloadedGguf = GgufCodec.decode(ggufBytes)
        val reloadedTok = AxmtokCodec.decode(axmtokBytes)
        assertEquals(RopeLayout.INTERLEAVED, reloadedAxmq.config.ropeLayout)
        assertEquals(RopeLayout.INTERLEAVED, reloadedGguf.config.ropeLayout)
        assertEquals(model.vocab, reloadedTok)

        val eng2 = InferenceEngine(reloadedAxmq)
        val eng3 = InferenceEngine(reloadedGguf)
        val logitsAfterAxmq = eng2.evalLogits(probe)
        val logitsAfterGguf = eng3.evalLogits(probe)

        val diffAxmq = logitsBefore.indices.maxOf { abs(logitsBefore[it] - logitsAfterAxmq[it]) }
        val diffGguf = logitsBefore.indices.maxOf { abs(logitsBefore[it] - logitsAfterGguf[it]) }
        assertEquals(0.0f, diffAxmq, 0.0f)
        assertEquals(0.0f, diffGguf, 0.0f)

        // Verify SHA-256 tamper rejection
        val tampered = axmqBytes.copyOf()
        tampered[tampered.size / 2] = (tampered[tampered.size / 2].toInt() xor 0x55).toByte()
        assertTrue(runCatching { AxmqCodec.decode(tampered) }.isFailure)

        eng2.release(); eng3.release()
        println("[PASS] Save -> free -> reload -> identical logits check")
    }

    @Test
    fun check7_bundledCorpusFilePresent() {
        val candidates = listOf(
            File("src/main/assets/corpus_tech.txt"),
            File("app/src/main/assets/corpus_tech.txt"),
        )
        val file = candidates.firstOrNull { it.exists() }
            ?: error("Missing corpus_tech.txt")
        assertTrue(file.length() >= 50_000L)
    }
}
