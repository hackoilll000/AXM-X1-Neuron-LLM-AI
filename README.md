# AXM-AI v1.0.0 — Offline Zero-Dependency AI Studio

An offline-first AI engine and Android Studio workspace featuring:
- **Zero network permission** (`AndroidManifest.xml` omits `android.permission.INTERNET`)
- **Zero-trust `Secret<T>` prompt isolation** mirroring AXM-LANG `AXM-SEC-201`
- **Pure tensor & quantization kernels**: `F32`, `F16` (IEEE-754 binary16), `Q8_0` (34 B / 32 weights), `Q4_0` (18 B / 32 weights), `RMSNorm`, `RoPE`, `SwiGLU`, numerically stable `Softmax`, and contiguous `KvCache` with Grouped-Query Attention
- **Dual Binary Codec**: Native `.axmq` v1 (64-byte aligned + trailing **SHA-256** checksum) and full **GGUF v3** reader/writer with bidirectional converter & parity checker
- **Byte-Level UTF-8 BPE Tokenizer & Trainer**: Builds merge tables from raw text corpora + chat templates (`AXM-Chat`, `ChatML`, `Llama3`, `Raw`)
- **From-Scratch Transformer Trainer**: Analytical backpropagation + AdamW (`beta1=0.9`, `beta2=0.95`, weight decay, gradient clipping, linear warmup + cosine LR) trained live on `corpus_tech.txt` (71.7 KB)
- **Autoregressive Streaming Runtime**: Seeded SplitMix64 sampler with Temperature, Top-K, Top-P, Min-P, Repetition Penalty, live TTFT, prefill tok/s, decode tok/s, and heap telemetry

## Environment Note (Honest Build Status)
The cloud Android build container does **not** ship `axmc`, `gcc`, `clang`, or the Android NDK, so the native ELF64 / ARM64 `libaxm_ai.so` binary cannot be compiled inside this container. Instead:
1. The **Android app** runs a complete, zero-dependency, pure-Kotlin port of the entire engine natively on device and passes automated JVM verification tests (`./gradlew :app:testDebugUnitTest`).
2. **`axm_core/`** provides the `.axm` kernel module, negative `AXM-SEC-201` taint test, thin C11 JNI bridge (`android/jni/axm_ai_jni.c`), `corpus_tech.txt` (71.7 KB), and host build script (`scripts/build.sh`).

## License
Apache License 2.0 — see `LICENSE`.
