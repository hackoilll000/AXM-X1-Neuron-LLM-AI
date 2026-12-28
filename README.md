# AXM-X1: Neuron (v1.0.0) — Offline Zero-Dependency AI Studio

**AXM-X1: Neuron** (CLI: `axm-x1`) is a 100% offline, zero-dependency Transformer training and inference studio with air-gapped privacy (`Secret<T>`, zero `INTERNET` permission).

## Formats & Extensions
- **Model / Checkpoint**: `.axmckpt` / `.axmq` (v2, 64-byte aligned, `ropeInterleaved` header flag, trailing SHA-256 verification)
- **Token Shard**: `.axmtok` (v1, SHA-256 verified byte-level UTF-8 BPE vocabulary with exact special IDs: `<|pad|>=0`, `<|bos|>=1`, `<|eos|>=2`, `<|user|>=3`, `<|assistant|>=4`)
- **Ecosystem Exchange**: Standard `.gguf` v3 reader/writer (`F32`, `F16`, `Q8_0`, `Q4_0`) with auto-detected SentencePiece (`▁`), GPT-2/Qwen2 (`Ġ`), and native AXM BPE, plus architecture-aware RoPE layout selection (`qwen2`/`gptneox`/`phi3` split-half, `llama`/`mistral` interleaved)

## Core Transformer Block & Optimizer
- Modern Llama-style block: `Pre-RMSNorm -> Causal GQA (+ unified RoPE) -> Residual -> Pre-RMSNorm -> SwiGLU MLP -> Residual -> Final RMSNorm -> LM Head -> Stable Softmax`
- Strict `[M, K] x [K, N]` shape assertions with tensor names + NaN/Inf guards after RMSNorm, Attention softmax, and Cross-Entropy Loss
- AdamW optimizer (`beta1=0.9`, `beta2=0.95`, `eps=1e-8`, decoupled weight decay), global gradient clipping (`max_norm=1.0`), and WSD/Cosine LR schedule

## Environment Note (Honest Build Status)
This cloud Android build container does **not** have `axmc`, `gcc`, `clang`, or the Android NDK installed.
- The **Android app** runs the hardened pure-Kotlin engine natively on-device and passes all 6 gates in `AxmX1VerificationTest` (`./gradlew :app:testDebugUnitTest`).
- **`axm_core/`** contains the `AXM-LANG` `.axm` kernel sources (`src/tensor.axm`, `src/sampler.axm`, `src/main.axm`), negative `AXM-SEC-201` taint test, thin C11 JNI bridge (`android/jni/axm_ai_jni.c`), offline corpus (`tests/corpus_tech.txt`), and host build script (`scripts/build.sh`) for compiling `axm-x1`.

## License
Apache License 2.0 — see `LICENSE`.
