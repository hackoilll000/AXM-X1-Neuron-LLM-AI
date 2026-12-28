# AXM-X1: Neuron — Architecture

```
┌──────────────────────────────────────────────────────────┐
│            Jetpack Compose Studio UI (M3)                │
│   ChatScreen │ TrainScreen │ ModelsScreen │ DoctorScreen │
├──────────────────────────────────────────────────────────┤
│         AxmStudioViewModel  ·  ModelRepository (SAF)     │
├──────────────────────────────────────────────────────────┤
│      Pure Zero-Dependency Offline Engine (Kotlin)        │
│  Secret<T> │ Quant (F32/F16/Q8_0/Q4_0) │ Checked Matmul  │
│  Unified RopeCache (split_half/interleaved) │ NaN Guards │
│  AxmqCodec v2 (.axmq/.axmckpt) │ GgufCodec v3 (R/W)      │
│  BpeTokenizer (.axmtok, IDs 0..4) │ Utf8StreamDecoder    │
│  TransformerTrainer (AdamW + WSD/Cosine)                 │
│  InferenceEngine (Safe KvCache release + Strict Argmax)  │
├──────────────────────────────────────────────────────────┤
│  Host Native Target (axm_core/) — compile via axmc + NDK │
│  src/main.axm │ src/tensor.axm │ src/sampler.axm │ jni/  │
└──────────────────────────────────────────────────────────┘
```
