# AXM-AI Architecture

```
┌──────────────────────────────────────────────────────────┐
│              Jetpack Compose Studio UI (M3)              │
│   ChatScreen │ TrainScreen │ ModelsScreen │ DoctorScreen │
├──────────────────────────────────────────────────────────┤
│         AxmStudioViewModel  ·  ModelRepository (SAF)     │
├──────────────────────────────────────────────────────────┤
│        Pure Zero-Dependency Offline Engine (Kotlin)      │
│  Secret<T> │ Quantization (F32/F16/Q8_0/Q4_0) │ Ops/GQA  │
│  AxmqCodec (64B align + SHA-256) │ GgufCodec v3 (R/W)    │
│  BpeTokenizer + Trainer │ TransformerTrainer (AdamW)     │
│  InferenceEngine + KvCache + RopeCache + TokenSampler    │
├──────────────────────────────────────────────────────────┤
│  Host Native Target (axm_core/) — compile via axmc + NDK │
│  src/tensor.axm │ tests/negative_sec_201.axm │ jni/.c    │
└──────────────────────────────────────────────────────────┘
```

## Binary Format Specifications

### `.axmq` v1
- Magic `"AXMQ"` (4 bytes) + version `u32` (1)
- Architecture header (`vocab_size`, `dim`, `hidden_dim`, `n_layers`, `n_heads`, `n_kv_heads`, `max_seq_len`, `rope_theta`, `norm_eps`, `quant_type`)
- Embedded BPE vocabulary + scores + merges
- 64-byte aligned quantized tensor descriptor table & raw weight slab
- Trailing 32-byte **SHA-256** integrity checksum verified on every decode

### `.gguf` v3
- Magic `0x46554747` (`"GGUF"` LE) + version `3`
- Typed metadata KV pairs (all standard types including `ARRAY` and `STRING`)
- 32-byte aligned tensor blob supporting `F32` (0), `F16` (1), `Q4_0` (2), `Q8_0` (8)
