package com.example

import com.example.engine.AxmqCodec
import com.example.engine.BpeTokenizer
import com.example.engine.DType
import com.example.engine.GgufCodec
import com.example.engine.InferenceEngine
import com.example.engine.Quantization
import com.example.engine.SamplerConfig
import com.example.engine.Secret
import com.example.engine.TrainConfig
import com.example.engine.TransformerTrainer
import java.io.File
import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Real end-to-end verification & benchmark suite for the AXM-AI pure Kotlin offline engine.
 * Zero mocks or stubs — prints exact measured losses, parity errors, and decode speeds.
 */
class AxmEngineVerificationTest {

    private fun loadCorpus(): String {
        val candidates = listOf(
            File("src/main/assets/corpus_tech.txt"),
            File("app/src/main/assets/corpus_tech.txt"),
        )
        val file = candidates.firstOrNull { it.exists() }
            ?: error("Could not locate corpus_tech.txt from ${File(".").absolutePath}")
        val text = file.readText(Charsets.UTF_8)
        assertTrue("Corpus must be >= 50 KB, got ${text.length} bytes", text.toByteArray(Charsets.UTF_8).size >= 50_000)
        return text
    }

    @Test
    fun test01_quantizationAndHalfPrecision() {
        val samples = floatArrayOf(-3.5f, -1.0f, -0.125f, 0f, 0.001f, 0.25f, 1.5f, 6.25f)
        for (v in samples) {
            val h = Quantization.floatToHalf(v)
            val rt = Quantization.halfToFloat(h)
            assertTrue("FP16 mismatch for $v -> $rt", abs(v - rt) < 0.01f)
        }
        val vec = FloatArray(64) { i -> ((i - 32) / 32f) * 0.5f }
        val q8 = Quantization.quantize(vec, DType.Q8_0)
        val d8 = Quantization.dequantize(q8, vec.size, DType.Q8_0)
        val maxErr8 = vec.indices.maxOf { abs(vec[it] - d8[it]) }
        val q4 = Quantization.quantize(vec, DType.Q4_0)
        val d4 = Quantization.dequantize(q4, vec.size, DType.Q4_0)
        val maxErr4 = vec.indices.maxOf { abs(vec[it] - d4[it]) }
        println("GATE_QUANT: F16=OK | Q8_0 bytes=${q8.size} maxErr=${"%.6f".format(maxErr8)} | Q4_0 bytes=${q4.size} maxErr=${"%.6f".format(maxErr4)}")
        assertTrue("Q8_0 error too high: $maxErr8", maxErr8 < 0.01f)
        assertTrue("Q4_0 error too high: $maxErr4", maxErr4 < 0.1f)
    }

    @Test
    fun test02_secretZeroTrustIsolation() {
        val raw = "SUPER_SECRET_USER_PROMPT_98765"
        val wrapped = Secret.wrap(raw)
        assertFalse("Secret.toString() leaked raw prompt!", wrapped.toString().contains(raw))
        assertEquals("[REDACTED:Secret<T>]", wrapped.toString())
        val len = wrapped.withLocalOfflineScope { it.length }
        assertEquals(raw.length, len)
        println("GATE_PRIVACY: Secret<String>.toString()='${wrapped}' (isolated=true)")
    }

    @Test
    fun test03_trainRoundTripAndBenchmark() {
        val corpus = loadCorpus()
        val corpusBytes = corpus.toByteArray(Charsets.UTF_8).size
        val cfg = TrainConfig(
            modelName = "tiny-axm",
            dim = 64,
            hiddenDim = 128,
            nLayers = 2,
            nHeads = 4,
            nKvHeads = 4,
            seqLen = 32,
            vocabTarget = 296,
            steps = 300,
            learningRate = 1.0e-2f,
            exportQuant = DType.F32,
            logEvery = 50,
        )
        val result = TransformerTrainer.train(corpus, cfg)
        println(
            "GATE_TRAIN: corpus=${corpusBytes}B steps=${cfg.steps} " +
                "initial_loss=${"%.4f".format(result.initialLoss)} " +
                "final_loss=${"%.4f".format(result.finalLoss)} " +
                "elapsed_ms=${result.totalElapsedMs} " +
                "axmq_bytes=${result.axmqBytes.size} gguf_bytes=${result.ggufBytes.size}"
        )
        assertTrue(
            "Loss must decrease significantly (${result.initialLoss} -> ${result.finalLoss})",
            result.finalLoss < result.initialLoss * 0.85f,
        )

        // Verify SHA-256 tamper detection on AXMQ
        val tampered = result.axmqBytes.copyOf()
        tampered[tampered.size / 2] = (tampered[tampered.size / 2].toInt() xor 0xFF).toByte()
        val tamperCaught = runCatching { AxmqCodec.decode(tampered) }.isFailure
        assertTrue("AXMQ SHA-256 integrity check MUST reject tampered bytes", tamperCaught)

        // Round-trip F32: AXMQ -> GGUF -> AXMQ (exact 0.0 diff)
        val fromAxmq = AxmqCodec.decode(result.axmqBytes)
        val fromGguf = GgufCodec.decode(result.ggufBytes)
        val rtAxmqBytes = AxmqCodec.encode(fromGguf)
        val roundTripAxmq = AxmqCodec.decode(rtAxmqBytes)
        val parityF32 = GgufCodec.compareParity(fromAxmq, roundTripAxmq, threshold = 0.0f)
        println(
            "GATE_PARITY_F32: tensors=${parityF32.tensorCount} " +
                "max_abs_diff=${parityF32.maxAbsDiff} min_cos=${parityF32.minCosineSim} pass=${parityF32.passed}"
        )
        assertEquals(0.0f, parityF32.maxAbsDiff, 0.0f)

        // Quantized Q8_0 parity check
        val q8Model = fromAxmq.requantize(DType.Q8_0)
        val q8Gguf = GgufCodec.decode(GgufCodec.encode(q8Model))
        val parityQ8 = GgufCodec.compareParity(fromAxmq, q8Gguf, threshold = 1e-2f)
        println(
            "GATE_PARITY_Q8_0: max_abs_diff=${"%.6f".format(parityQ8.maxAbsDiff)} " +
                "mean_diff=${"%.6f".format(parityQ8.meanAbsDiff)} " +
                "min_cos=${"%.5f".format(parityQ8.minCosineSim)} pass=${parityQ8.passed}"
        )
        assertTrue("Q8_0 parity should be < 1e-2, got ${parityQ8.maxAbsDiff}", parityQ8.maxAbsDiff < 1e-2f)

        // Real inference speed benchmark: F32 vs Q8_0 vs Q4_0
        val q4Model = fromAxmq.requantize(DType.Q4_0)
        val prompt = "Q: What is AXM-AI?\nA:"
        val sampler = SamplerConfig(temperature = 0.0f, seed = 42L)
        for ((label, mdl) in listOf("AXMQ_F32" to fromAxmq, "GGUF_F32" to fromGguf, "AXMQ_Q8_0" to q8Model, "AXMQ_Q4_0" to q4Model)) {
            val engine = InferenceEngine(mdl)
            val (text, tel) = engine.generateBlocking(prompt, maxTokens = 28, samplerConfig = sampler)
            println(
                "GATE_INFER[$label]: weight_bytes=${mdl.totalWeightBytes} " +
                    "ttft_ms=${"%.2f".format(tel.ttftMs)} " +
                    "prefill_tps=${"%.1f".format(tel.prefillTokPerSec)} " +
                    "decode_tps=${"%.1f".format(tel.decodeTokPerSec)} " +
                    "heap_mb=${"%.1f".format(tel.peakHeapMb)} " +
                    "gen='${text.replace("\n", "\\n").take(60)}'"
            )
            assertTrue("Expected generated tokens for $label", tel.generatedTokens > 0)
        }

        // BPE round-trip lossless check
        val tok = BpeTokenizer(fromAxmq.vocab)
        val sample = "AXM-AI offline UTF-8: Q4_0 + SHA-256 ✓"
        val decoded = tok.decode(tok.encode(sample, addBos = false))
        assertEquals(sample, decoded)
        println("GATE_BPE: lossless_utf8_roundtrip=OK vocab_size=${tok.vocabSize}")
    }
}
