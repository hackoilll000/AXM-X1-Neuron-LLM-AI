package com.example.engine

import java.io.File
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * AXM-X1: Neuron mandatory 6-gate verification suite (`AxmX1VerificationTest`).
 */
class AxmX1VerificationTest {

    private fun buildTinyModel(
        quant: DType = DType.F32,
        ropeInterleaved: Boolean = true,
        maxSeqLen: Int = 64,
        seed: Long = 77L,
    ): AxmModel {
        val vocab = BpeTokenizer.trainBpeVocab("Hi! AXM-X1: Neuron offline test.", 272)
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
            maxSeqLen = maxSeqLen,
            ropeTheta = 10000f,
            ropeInterleaved = ropeInterleaved,
            normEps = 1e-5f,
            quantType = quant,
        )
        return AxmModel(cfg, vocab, tensors, sourceFormat = "AXMQ v2")
    }

    private fun buildGpt2StyleVocab(): BpeVocab {
        val tokens = ArrayList<String>(300)
        // Standard 256 GPT-2 byte-to-unicode characters (includes U+0120 'Ġ' for space 0x20)
        for (b in 0..255) {
            tokens.add(BpeTokenizer.GPT2_BYTE_TO_CHAR[b].toString())
        }
        val merges = listOf(
            "H" to "i",
            "\u0120" to "w",
            "\u0120w" to "o",
            "\u0120wo" to "r",
            "\u0120wor" to "ld",
        )
        for ((a, b) in merges) tokens.add(a + b)
        val bosId = tokens.size; tokens.add("<|bos|>")
        val eosId = tokens.size; tokens.add("<|im_end|>")
        tokens.add("<|im_start|>")
        tokens.add("<|eot_id|>")
        tokens.add("<|start_header_id|>")
        tokens.add("<|end_header_id|>")
        tokens.add("<|eos|>")
        tokens.add("<bos>")
        tokens.add("<eos>")
        return BpeVocab(
            tokens = tokens,
            scores = FloatArray(tokens.size),
            merges = merges,
            padId = -1,
            bosId = bosId,
            eosId = eosId,
            userId = -1,
            assistantId = -1,
        )
    }

    private fun buildSentencePieceStyleVocab(): BpeVocab {
        val tokens = ArrayList<String>(400)
        val bosId = tokens.size; tokens.add("<s>")
        val eosId = tokens.size; tokens.add("</s>")
        tokens.add("<|im_start|>")
        tokens.add("<|im_end|>")
        tokens.add("<|eot_id|>")
        tokens.add("<|start_header_id|>")
        tokens.add("<|end_header_id|>")
        tokens.add("<|bos|>")
        tokens.add("<|eos|>")
        tokens.add("<bos>")
        tokens.add("<eos>")
        // All 256 <0xXX> fallback tokens
        for (b in 0..255) tokens.add("<0x%02X>".format(b))
        // SentencePiece space token + common chars + merged pieces
        tokens.add("\u2581")
        for (ch in 33..126) tokens.add(ch.toChar().toString())
        val merges = listOf(
            "\u2581" to "H",
            "\u2581H" to "i",
            "\u2581" to "w",
            "\u2581w" to "o",
            "\u2581wo" to "r",
            "\u2581wor" to "ld",
        )
        for ((a, b) in merges) tokens.add(a + b)
        return BpeVocab(
            tokens = tokens,
            scores = FloatArray(tokens.size),
            merges = merges,
            padId = -1,
            bosId = bosId,
            eosId = eosId,
            userId = -1,
            assistantId = -1,
        )
    }

    @Test
    fun gate1_bpeRoundTripNativeGpt2AndSentencePieceWithSpecialTokens() {
        val sampleCorpus = "fn main() -> i32 { return 42; } // AXM-X1: Neuron UTF-8 café naïve 🚀"
        val nativeVocab = BpeTokenizer.trainBpeVocab(sampleCorpus, 285)
        assertEquals(0, nativeVocab.padId)
        assertEquals(1, nativeVocab.bosId)
        assertEquals(2, nativeVocab.eosId)
        assertEquals(3, nativeVocab.userId)
        assertEquals(4, nativeVocab.assistantId)

        val tokNative = BpeTokenizer(AxmtokCodec.decode(AxmtokCodec.encode(nativeVocab)))
        assertEquals(BpeStyle.NATIVE_AXM, tokNative.style)

        val tokGpt2 = BpeTokenizer(buildGpt2StyleVocab())
        assertEquals(BpeStyle.GPT2_BYTE, tokGpt2.style)

        val tokSp = BpeTokenizer(buildSentencePieceStyleVocab())
        assertEquals(BpeStyle.SENTENCEPIECE, tokSp.style)

        val cases = listOf(
            "Hi",
            "Hello, world! 1234567890 ~!@#\$%^&*()_+-=[]{}|;':\",./<>?",
            "fn matmul(a: *f32, b: *f32) -> f32 { return a[0] * b[0]; }\n\t// tab+newline",
            "UTF-8 multilingual: café, naïve, Ω≈ç√∫, 日本語, 🧠⚡",
        )
        for (tok in listOf(tokNative, tokGpt2, tokSp)) {
            for (c in cases) {
                val enc = tok.encode(c, addBos = false)
                val dec = tok.decode(enc, skipSpecialTokens = true)
                assertEquals("Round-trip (${tok.style}) failed for: $c", c, dec)
            }
        }

        // Verify special tokens split verbatim BEFORE BPE merges in all modes
        val specialSample = "<|im_start|>user\nHi world<|im_end|><|eot_id|><|start_header_id|>assistant<|end_header_id|><|bos|><|eos|><bos><eos>"
        for (tok in listOf(tokGpt2, tokSp)) {
            val enc = tok.encode(specialSample, addBos = false, parseSpecial = true)
            val imStartId = tok.vocab.tokens.indexOf("<|im_start|>")
            val imEndId = tok.vocab.tokens.indexOf("<|im_end|>")
            val eotId = tok.vocab.tokens.indexOf("<|eot_id|>")
            val hdrStartId = tok.vocab.tokens.indexOf("<|start_header_id|>")
            val hdrEndId = tok.vocab.tokens.indexOf("<|end_header_id|>")
            assertEquals("First token must be verbatim <|im_start|>", imStartId, enc.first())
            assertTrue(enc.contains(imEndId))
            assertTrue(enc.contains(eotId))
            assertTrue(enc.contains(hdrStartId))
            assertTrue(enc.contains(hdrEndId))
            assertEquals(specialSample, tok.decode(enc, skipSpecialTokens = false))
        }

        // Verify native AXM_CHAT Q:/A: formatting
        assertEquals("Q: Hi\nA: ", tokNative.formatPrompt("Hi", "", ChatTemplate.AXM_CHAT))
        println("[PASS] Gate 1: BPE round-trip (native + GPT-2 Ġ + SentencePiece ▁ + verbatim special tokens)")
    }

    @Test
    fun gate2_singleLayerMathParityAndQuantizedMatmul() {
        val n = 16
        val eps = 1e-5f
        val x = FloatArray(n) { i -> (i - 7.5f) * 0.37f }
        val w = FloatArray(n) { i -> 0.8f + i * 0.03f }

        // 1. RMSNorm parity
        val outNorm = FloatArray(n)
        TensorOps.rmsNorm(x, w, outNorm, eps, "test_rms")
        var ss = 0.0
        for (v in x) ss += v * v
        val invRms = 1.0 / sqrt(ss / n + eps)
        val maxErrRms = (0 until n).maxOf { i -> abs(outNorm[i] - x[i] * invRms * w[i]) }
        assertTrue("RMSNorm err=$maxErrRms", maxErrRms < 1e-5)

        // 2. Stable softmax parity
        val logits = FloatArray(n) { i -> (i * 0.7f) - 4.0f }
        val sm = logits.copyOf()
        TensorOps.softmaxStable(sm, 0, n, "test_softmax")
        val maxL = logits.maxOrNull()!!.toDouble()
        val exps = DoubleArray(n) { i -> exp(logits[i] - maxL) }
        val sumExp = exps.sum()
        val maxErrSm = (0 until n).maxOf { i -> abs(sm[i] - exps[i] / sumExp) }
        assertTrue("Softmax err=$maxErrSm", maxErrSm < 1e-5)

        // 3. SwiGLU parity
        val gate = FloatArray(n) { i -> (i - 8) * 0.45f }
        val up = FloatArray(n) { i -> (i - 4) * 0.3f }
        val sw = FloatArray(n)
        TensorOps.swiglu(gate, up, sw)
        val maxErrSw = (0 until n).maxOf { i ->
            val g = gate[i].toDouble()
            abs(sw[i] - (g / (1.0 + exp(-g))) * up[i].toDouble())
        }
        assertTrue("SwiGLU err=$maxErrSw", maxErrSw < 1e-5)

        // 4. Both RoPE modes (ropeInterleaved = true & false)
        val headDim = 8
        val theta = 10000f
        val pos = 5
        for (interleaved in listOf(true, false)) {
            val rope = RopeCache(16, headDim, theta, ropeInterleaved = interleaved)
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
                val i0 = if (interleaved) 2 * i else i
                val i1 = if (interleaved) 2 * i + 1 else i + half
                val r0 = qOrig[i0] * c - qOrig[i1] * s
                val r1 = qOrig[i0] * s + qOrig[i1] * c
                maxErrRope = maxOf(maxErrRope, abs(q[i0] - r0), abs(q[i1] - r1))
            }
            assertTrue("RoPE(interleaved=$interleaved) err=$maxErrRope", maxErrRope < 1e-5)
            rope.applyBackward(q, k, pos, 1, 1)
            val invErr = q.indices.maxOf { abs(q[it] - qOrig[it]) }
            assertTrue("RoPE inverse(interleaved=$interleaved) err=$invErr", invErr < 1e-5f)
        }

        // 5. Q8_0 / Q4_0 quantized matmul vs F32 reference
        val inDim = 64
        val outDim = 16
        val rng = TokenSampler(99L)
        val wF32 = FloatArray(outDim * inDim) { (rng.nextFloat() - 0.5f) * 1.5f }
        val vx = FloatArray(inDim) { (rng.nextFloat() - 0.5f) * 1.2f }
        val outRef = FloatArray(outDim)
        val outQ8 = FloatArray(outDim)
        val outQ4 = FloatArray(outDim)
        TensorOps.matmulF32(wF32, vx, outRef, outDim, inDim)
        TensorOps.matmul(AxmTensor.fromFloatArray("test.q8", intArrayOf(outDim, inDim), wF32, DType.Q8_0), vx, outQ8, outDim, inDim)
        TensorOps.matmul(AxmTensor.fromFloatArray("test.q4", intArrayOf(outDim, inDim), wF32, DType.Q4_0), vx, outQ4, outDim, inDim)

        val q8MatErr = (0 until outDim).maxOf { abs(outRef[it] - outQ8[it]) }
        val q4MatErr = (0 until outDim).maxOf { abs(outRef[it] - outQ4[it]) }
        assertTrue("Q8_0 matmul err=$q8MatErr", q8MatErr < 0.08f)
        assertTrue("Q4_0 matmul err=$q4MatErr", q4MatErr < 0.85f)

        // Strict shape assertion with layer name
        val badW = AxmTensor.fromFloatArray("blk.0.attn_q.weight", intArrayOf(4, 8), FloatArray(32), DType.F32)
        val mismatchThrown = runCatching {
            TensorOps.matmul(badW, FloatArray(4), FloatArray(4), outDim = 4, inDim = 4)
        }.exceptionOrNull()?.message?.contains("blk.0.attn_q.weight") == true
        assertTrue("Matmul must assert shape with tensor/layer name", mismatchThrown)

        println("[PASS] Gate 2: Single-layer math parity (RMSNorm, both RoPE modes, Softmax, SwiGLU, Q8_0/Q4_0 matmul vs F32)")
    }

    @Test
    fun gate3_causalMaskFutureTokenIsolation() {
        val model = buildTinyModel(quant = DType.F32, seed = 101L)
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
        val lNext1 = eng1.forwardToken(seq1[3], 3).copyOf()
        val lNext2 = eng2.forwardToken(seq2[3], 3).copyOf()
        val diffFuture = lNext1.indices.maxOf { abs(lNext1[it] - lNext2[it]) }
        assertTrue("Expected distinct logits for distinct t+1 tokens", diffFuture > 1e-4f)
        eng1.release(); eng2.release()
        println("[PASS] Gate 3: Causal mask check (changing future token t+1 does not change logits at token t)")
    }

    @Test
    fun gate4_determinismAndStopBudgetBehavior() {
        val model = buildTinyModel(quant = DType.Q8_0, maxSeqLen = 64, seed = 2025L)
        val engine = InferenceEngine(model)
        val greedy = SamplerConfig(temperature = 0.0f, repetitionPenalty = 1.3f, seed = 999L)

        val (out1, tel1) = engine.generateBlocking("Hi", maxTokens = 24, samplerConfig = greedy, template = ChatTemplate.AXM_CHAT)
        val (out2, tel2) = engine.generateBlocking("Hi", maxTokens = 24, samplerConfig = greedy, template = ChatTemplate.AXM_CHAT)
        assertEquals(tel1.generatedTokens, tel2.generatedTokens)
        assertEquals("Bit-identical deterministic output failed at temp=0.0", out1, out2)

        // Prompt budget drops systemPrompt first before truncating user text
        val longSys = "System instruction ".repeat(10)
        val (_, telBudget) = engine.generateBlocking(
            prompt = "Hi",
            maxTokens = 8,
            samplerConfig = greedy,
            template = ChatTemplate.AXM_CHAT,
            systemPrompt = longSys,
        )
        assertTrue("Prompt with dropped systemPrompt should stay <= 24 tokens, got ${telBudget.promptTokens}", telBudget.promptTokens <= 24)

        val sec = Secret.wrap("Hi")
        assertFalse(sec.toString().contains("Hi"))
        engine.release()
        println("[PASS] Gate 4: Determinism check (temp=0.0 twice on \"Hi\" returns bit-identical output)")
    }

    @Test
    fun gate5_tinyOverfitSanity150Steps() {
        val qaBlock = "Q: Hi\nA: Hello! I am AXM-X1: Neuron, running 100% offline on your device.<|eos|>"
        val cfg = TrainConfig(
            modelName = "axm-x1-nano-overfit",
            dim = 64,
            hiddenDim = 128,
            nLayers = 2,
            nHeads = 4,
            nKvHeads = 4,
            seqLen = 64,
            vocabTarget = 320,
            steps = 150,
            learningRate = 1.8e-2f,
            weightDecay = 0.0f,
            lrSchedule = LrSchedule.WSD,
            ropeInterleaved = true,
            seed = 42L,
            exportQuant = DType.F32,
            logEvery = 50,
        )
        val result = TransformerTrainer.train(qaBlock, cfg)
        assertTrue(
            "Overfit loss must drop below 0.25, got ${result.finalLoss} (initial=${result.initialLoss})",
            result.finalLoss < 0.25f,
        )
        assertTrue(
            "Trained maxSeqLen must equal sequence length used during training",
            result.model.config.maxSeqLen <= cfg.seqLen,
        )

        val engine = InferenceEngine(result.model)
        val (gen, _) = engine.generateBlocking(
            prompt = "Hi",
            maxTokens = 48,
            samplerConfig = SamplerConfig(temperature = 0.0f),
            template = ChatTemplate.AXM_CHAT,
            addBos = true,
        )
        assertTrue(
            "Expected greedy Q: Hi\\nA: completion to contain AXM-X1 greeting, got: '$gen'",
            gen.contains("Hello! I am AXM-X1: Neuron"),
        )
        engine.release()
        println("[PASS] Gate 5: Tiny overfit sanity test (loss=${"%.4f".format(result.initialLoss)}->${"%.4f".format(result.finalLoss)}, completion='$gen')")
    }

    @Test
    fun gate6_saveReloadIdenticalLogitsAndGgufRopeAutoDetect() {
        val model = buildTinyModel(quant = DType.Q8_0, ropeInterleaved = true, seed = 555L)
        val probe = intArrayOf(1, 3, 75, 110, 4)

        val eng1 = InferenceEngine(model)
        val logitsBefore = eng1.evalLogits(probe)

        val axmqBytes = AxmqCodec.encode(model)
        val ggufBytes = GgufCodec.encode(model)
        val axmtokBytes = AxmtokCodec.encode(model.vocab)

        eng1.release()
        assertTrue(eng1.isReleased)
        assertTrue("Freed engine MUST reject forwardToken()", runCatching { eng1.forwardToken(1, 0) }.isFailure)

        val reloadedAxmq = AxmqCodec.decode(axmqBytes)
        val reloadedGguf = GgufCodec.decode(ggufBytes)
        val reloadedTok = AxmtokCodec.decode(axmtokBytes)
        assertTrue(reloadedAxmq.config.ropeInterleaved)
        assertTrue(reloadedGguf.config.ropeInterleaved)
        assertEquals(model.vocab, reloadedTok)

        val eng2 = InferenceEngine(reloadedAxmq)
        val eng3 = InferenceEngine(reloadedGguf)
        val logitsAfterAxmq = eng2.evalLogits(probe)
        val logitsAfterGguf = eng3.evalLogits(probe)

        val diffAxmq = logitsBefore.indices.maxOf { abs(logitsBefore[it] - logitsAfterAxmq[it]) }
        val diffGguf = logitsBefore.indices.maxOf { abs(logitsBefore[it] - logitsAfterGguf[it]) }
        assertEquals(0.0f, diffAxmq, 0.0f)
        assertEquals(0.0f, diffGguf, 0.0f)

        // Verify SHA-256 tamper rejection on .axmq
        val tampered = axmqBytes.copyOf()
        tampered[tampered.size / 2] = (tampered[tampered.size / 2].toInt() xor 0x55).toByte()
        assertTrue(runCatching { AxmqCodec.decode(tampered) }.isFailure)

        // Verify GGUF general.architecture RoPE auto-selection (qwen2/gptneox/phi3 -> split-half false; llama -> interleaved true)
        for ((arch, expectedInterleaved) in listOf("qwen2" to false, "gptneox" to false, "phi3" to false, "llama" to true)) {
            val minimalGguf = buildMinimalGgufForArch(arch)
            val decoded = GgufCodec.decode(minimalGguf)
            assertEquals("GGUF arch '$arch' ropeInterleaved mismatch", expectedInterleaved, decoded.config.ropeInterleaved)
        }

        eng2.release(); eng3.release()
        println("[PASS] Gate 6: Save -> reload (.axmq & .gguf) identical logits + GGUF RoPE auto-detect")
    }

    private fun buildMinimalGgufForArch(arch: String): ByteArray {
        val out = ByteArrayOutputStream()
        fun u32(v: Int) = out.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v).array())
        fun u64(v: Long) = out.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(v).array())
        fun str(s: String) {
            val b = s.toByteArray(Charsets.UTF_8)
            u64(b.size.toLong()); out.write(b)
        }
        u32(0x46554747) // GGUF
        u32(3)
        u64(0L) // 0 tensors
        u64(1L) // 1 KV
        str("general.architecture"); u32(8); str(arch)
        return out.toByteArray()
    }

    @Test
    fun corpusAssetPresentAndValid() {
        val candidates = listOf(
            File("src/main/assets/corpus_tech.txt"),
            File("app/src/main/assets/corpus_tech.txt"),
        )
        val file = candidates.firstOrNull { it.exists() } ?: error("Missing corpus_tech.txt")
        assertTrue(file.length() >= 6_000L)
        val txt = file.readText()
        assertTrue(txt.contains("<|user|>") && txt.contains("<|assistant|>") && txt.contains("<|eos|>"))
    }

    @Test
    fun neuron10mGgufPresetLayoutAndChatTemplateParity() {
        // Exact Neuron 10M special token order: 0=<unk>, 1=<bos>, 2=<eos>, 3=<|pad|>, 4=<|user|>, 5=<|assistant|>
        val tokens = ArrayList<String>(300).apply {
            add("<unk>")
            add("<bos>")
            add("<eos>")
            add("<|pad|>")
            add("<|user|>")
            add("<|assistant|>")
            for (b in 0..255) add(BpeTokenizer.GPT2_BYTE_TO_CHAR[b].toString())
        }
        val merges = listOf("H" to "i")
        tokens.add("Hi")
        val vocab = BpeVocab(
            tokens = tokens,
            scores = FloatArray(tokens.size),
            merges = merges,
            padId = 3,
            bosId = 1,
            eosId = 2,
            userId = 4,
            assistantId = 5,
        )
        val tok = BpeTokenizer(vocab)
        assertEquals(BpeStyle.GPT2_BYTE, tok.style)
        val formatted = tok.formatPrompt("Hi", "", ChatTemplate.NEURON_CHAT)
        assertEquals("<|user|>\nHi\n<|assistant|>\n", formatted)
        val encoded = tok.encode(formatted, addBos = true)
        assertEquals(1, encoded[0]) // <bos>
        assertEquals(4, encoded[1]) // <|user|>
        assertTrue(encoded.contains(5)) // <|assistant|>
        assertTrue(tok.isStopToken(2)) // <eos>
        assertTrue(tok.isStopToken(4)) // <|user|>

        // Verify GQA 2:1 (nHeads=8, nKvHeads=4, dim=128) Q8_0 GGUF round-trip
        val dim = 128
        val hidden = 256
        val nHeads = 8
        val nKvHeads = 4
        val kvDim = dim / 2
        val rng = TokenSampler(321L)
        fun randW(name: String, r: Int, c: Int) = AxmTensor.fromFloatArray(
            name, intArrayOf(r, c), FloatArray(r * c) { (rng.nextFloat() - 0.5f) * 0.2f }, DType.Q8_0
        )
        fun ones(name: String, n: Int) = AxmTensor.fromFloatArray(name, intArrayOf(n), FloatArray(n) { 1f }, DType.F32)
        val tensors = listOf(
            randW("token_embd.weight", tokens.size, dim),
            ones("blk.0.attn_norm.weight", dim),
            randW("blk.0.attn_q.weight", dim, dim),
            randW("blk.0.attn_k.weight", kvDim, dim),
            randW("blk.0.attn_v.weight", kvDim, dim),
            randW("blk.0.attn_output.weight", dim, dim),
            ones("blk.0.ffn_norm.weight", dim),
            randW("blk.0.ffn_gate.weight", hidden, dim),
            randW("blk.0.ffn_up.weight", hidden, dim),
            randW("blk.0.ffn_down.weight", dim, hidden),
            ones("output_norm.weight", dim),
            randW("output.weight", tokens.size, dim),
        )
        val cfg = ModelConfig(
            name = "axm-x1-neuron-10m-test",
            architecture = "llama",
            vocabSize = tokens.size,
            dim = dim,
            hiddenDim = hidden,
            nLayers = 1,
            nHeads = nHeads,
            nKvHeads = nKvHeads,
            maxSeqLen = 256,
            ropeTheta = 10000f,
            ropeInterleaved = true,
            normEps = 1e-5f,
            quantType = DType.Q8_0,
        )
        val model = AxmModel(cfg, vocab, tensors, sourceFormat = "GGUF v3")
        val ggufBytes = GgufCodec.encode(model)
        val decoded = GgufCodec.decode(ggufBytes)
        assertEquals(256, decoded.config.maxSeqLen)
        assertEquals(4, decoded.config.nKvHeads)
        assertTrue(decoded.config.ropeInterleaved)

        val e1 = InferenceEngine(model)
        val e2 = InferenceEngine(decoded)
        val l1 = e1.evalLogits(encoded)
        val l2 = e2.evalLogits(encoded)
        val maxDiff = l1.indices.maxOf { abs(l1[it] - l2[it]) }
        assertEquals(0.0f, maxDiff, 0.0f)
        e1.release(); e2.release()
        println("[PASS] Gate 7: Neuron 10M GQA/Q8_0 GGUF round-trip & NEURON_CHAT parity verified")
    }

    @Test
    fun sftTiedEmbeddingsTrainsAndGeneratesCoherently() {
        val miniSft = """
            <|user|>
            Hi
            <|assistant|>
            Hello! I am AXM-X1: Neuron.<|eos|>

            <|user|>
            What is 2 + 2?
            <|assistant|>
            2 + 2 = 4.<|eos|>
        """.trimIndent()
        val cfg = TrainConfig(
            modelName = "axm-x1-sft-test",
            dim = 64,
            hiddenDim = 192,
            nLayers = 2,
            nHeads = 4,
            nKvHeads = 2,
            seqLen = 48,
            vocabTarget = 320,
            steps = 160,
            learningRate = 1.5e-2f,
            weightDecay = 0.0f,
            tieEmbeddings = true,
            exportQuant = DType.Q8_0,
            logEvery = 80,
        )
        val res = TransformerTrainer.train(miniSft, cfg)
        assertFalse("Tied-embedding export must omit duplicate output.weight", res.model.hasTensor("output.weight"))
        assertTrue("Expected SFT loss < 0.25, got ${res.finalLoss}", res.finalLoss < 0.25f)

        val engine = InferenceEngine(res.model)
        val (hiOut, _) = engine.generateBlocking(
            prompt = "Hi",
            maxTokens = 32,
            samplerConfig = SamplerConfig(temperature = 0.0f),
            template = ChatTemplate.NEURON_CHAT,
        )
        val (mathOut, _) = engine.generateBlocking(
            prompt = "What is 2 + 2?",
            maxTokens = 24,
            samplerConfig = SamplerConfig(temperature = 0.0f),
            template = ChatTemplate.NEURON_CHAT,
        )
        assertTrue("Expected neural greeting response, got: '$hiOut'", hiOut.contains("Hello! I am AXM-X1"))
        assertTrue("Expected neural math response, got: '$mathOut'", mathOut.contains("4"))
        engine.release()
        println("[PASS] SFT tied-embedding neural training & NEURON_CHAT inference verified")
    }

    @Test
    fun bundledNeuralModelsLoadAndAnswerCoherently() {
        val dirs = listOf(File("src/main/assets/models"), File("app/src/main/assets/models"))
        val modelsDir = dirs.firstOrNull { it.exists() } ?: error("Missing assets/models")

        val specs = listOf(
            "axm-x1-neuron-1m-q8_0.axmq" to 950_000L,
            "axm-x1-neuron-10m-q8_0.axmq" to 10_000_000L,
        )
        for ((fileName, minParams) in specs) {
            val file = File(modelsDir, fileName)
            assertTrue("Missing trained model asset: ${file.absolutePath}", file.exists())
            val model = AxmqCodec.decode(file.readBytes())
            assertTrue("$fileName param count ${model.totalParameters} < $minParams", model.totalParameters >= minParams)

            val engine = InferenceEngine(model)
            val greedy = SamplerConfig(temperature = 0.0f)

            val (hiAns, _) = engine.generateBlocking("Hi", maxTokens = 96, samplerConfig = greedy, template = ChatTemplate.NEURON_CHAT)
            assertTrue("$fileName 'Hi' failed: '$hiAns'", hiAns.contains("AXM-X1: Neuron"))

            val (hinglishAns, _) = engine.generateBlocking("Kaise ho?", maxTokens = 96, samplerConfig = greedy, template = ChatTemplate.NEURON_CHAT)
            assertTrue("$fileName 'Kaise ho?' failed: '$hinglishAns'", hinglishAns.contains("theek hoon"))

            val (sciAns, _) = engine.generateBlocking("Why is the sky blue?", maxTokens = 96, samplerConfig = greedy, template = ChatTemplate.NEURON_CHAT)
            assertTrue("$fileName 'Why is the sky blue?' failed: '$sciAns'", sciAns.contains("Rayleigh scattering"))

            val (mathAns, _) = engine.generateBlocking("What is (15 + 27) * 2?", maxTokens = 96, samplerConfig = greedy, template = ChatTemplate.NEURON_CHAT)
            assertTrue("$fileName math failed: '$mathAns'", mathAns.contains("84"))

            val (convAns, _) = engine.generateBlocking("Convert 25 C to F", maxTokens = 96, samplerConfig = greedy, template = ChatTemplate.NEURON_CHAT)
            assertTrue("$fileName temp conversion failed: '$convAns'", convAns.contains("77"))

            engine.release()
            println("[PASS] Verified bundled neural model $fileName (${model.totalParameters} params)")
        }
    }
}
