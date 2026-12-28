package com.example.engine

/**
 * Chat template styles supported by the offline inference runtime.
 */
enum class ChatTemplate(val label: String) {
    AXM_CHAT("AXM-Chat"),
    CHAT_ML("ChatML"),
    LLAMA3("Llama3"),
    RAW("Raw"),
}

/**
 * Pure Kotlin byte-level UTF-8 BPE tokenizer & vocabulary trainer.
 * Loads vocab + scores + merges directly from `.axmq` or `.gguf` metadata.
 */
class BpeTokenizer(val vocab: BpeVocab) {
    private val tokenToId: Map<String, Int>
    private val mergeRank: Map<Pair<String, String>, Int>

    init {
        val map = HashMap<String, Int>(vocab.tokens.size * 2)
        for (i in vocab.tokens.indices) {
            map.putIfAbsent(vocab.tokens[i], i)
        }
        tokenToId = map

        val ranks = HashMap<Pair<String, String>, Int>(vocab.merges.size * 2)
        for (i in vocab.merges.indices) {
            ranks.putIfAbsent(vocab.merges[i], i)
        }
        mergeRank = ranks
    }

    val vocabSize: Int get() = vocab.tokens.size

    fun formatPrompt(userPrompt: String, systemPrompt: String = "", template: ChatTemplate): String {
        val sys = systemPrompt.trim()
        return when (template) {
            ChatTemplate.AXM_CHAT -> buildString {
                if (sys.isNotEmpty()) append("<|sys|> ").append(sys).append('\n')
                append("Q: ").append(userPrompt.trim()).append("\nA:")
            }
            ChatTemplate.CHAT_ML -> buildString {
                if (sys.isNotEmpty()) append("<|im_start|>system\n").append(sys).append("<|im_end|>\n")
                append("<|im_start|>user\n").append(userPrompt.trim()).append("<|im_end|>\n<|im_start|>assistant\n")
            }
            ChatTemplate.LLAMA3 -> buildString {
                if (sys.isNotEmpty()) append("<|start_header_id|>system<|end_header_id|>\n\n").append(sys).append("<|eot_id|>")
                append("<|start_header_id|>user<|end_header_id|>\n\n").append(userPrompt.trim()).append("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
            }
            ChatTemplate.RAW -> userPrompt
        }
    }

    fun encode(text: String, addBos: Boolean = true): IntArray {
        val bytes = text.toByteArray(Charsets.UTF_8)
        val pieces = ArrayList<String>(bytes.size)
        for (b in bytes) {
            pieces.add(byteToToken(b.toInt() and 0xFF))
        }

        // Greedy lowest-rank BPE merge loop
        while (pieces.size >= 2) {
            var bestRank = Int.MAX_VALUE
            var bestIdx = -1
            for (i in 0 until pieces.size - 1) {
                val r = mergeRank[pieces[i] to pieces[i + 1]]
                if (r != null && r < bestRank) {
                    bestRank = r
                    bestIdx = i
                }
            }
            if (bestIdx < 0) break
            pieces[bestIdx] = pieces[bestIdx] + pieces[bestIdx + 1]
            pieces.removeAt(bestIdx + 1)
        }

        val ids = ArrayList<Int>(pieces.size + if (addBos) 1 else 0)
        if (addBos) ids.add(vocab.bosId)
        for (p in pieces) {
            val id = tokenToId[p]
            if (id != null) {
                ids.add(id)
            } else {
                // Byte-level fallback guarantees zero loss of UTF-8 content
                val rawBytes = p.toByteArray(Charsets.UTF_8)
                for (rb in rawBytes) {
                    ids.add(tokenToId[byteToToken(rb.toInt() and 0xFF)] ?: vocab.unkId)
                }
            }
        }
        return ids.toIntArray()
    }

    fun decode(ids: IntArray): String {
        val byteList = ArrayList<Byte>(ids.size * 2)
        for (id in ids) {
            if (id == vocab.bosId || id == vocab.eosId || id == vocab.unkId) continue
            appendTokenBytes(id, byteList)
        }
        return String(byteList.toByteArray(), Charsets.UTF_8)
    }

    fun decodeToken(id: Int): String {
        if (id == vocab.bosId || id == vocab.eosId || id == vocab.unkId) return ""
        val byteList = ArrayList<Byte>(8)
        appendTokenBytes(id, byteList)
        return String(byteList.toByteArray(), Charsets.UTF_8)
    }

    private fun appendTokenBytes(id: Int, out: MutableList<Byte>) {
        if (id < 0 || id >= vocab.tokens.size) return
        val tok = vocab.tokens[id]
        var i = 0
        while (i < tok.length) {
            val c = tok[i]
            if (c == '<' && i + 5 < tok.length && tok[i + 1] == '0' && tok[i + 2] == 'x' && tok[i + 5] == '>') {
                val hex = tok.substring(i + 3, i + 5)
                val v = hex.toIntOrNull(16)
                if (v != null) {
                    out.add(v.toByte())
                    i += 6
                    continue
                }
            }
            val cp = Character.codePointAt(tok, i)
            val s = String(Character.toChars(cp))
            for (b in s.toByteArray(Charsets.UTF_8)) out.add(b)
            i += Character.charCount(cp)
        }
    }

    companion object {
        const val UNK_TOKEN = "<unk>"
        const val BOS_TOKEN = "<bos>"
        const val EOS_TOKEN = "<eos>"

        private fun byteToToken(b: Int): String =
            if (b in 32..126) b.toChar().toString()
            else "<0x%02X>".format(b)

        /**
         * Trains a byte-level BPE vocabulary directly from a raw UTF-8 text corpus.
         * Reserves IDs 0=<unk>, 1=<bos>, 2=<eos>, 3..258=all 256 byte tokens, then learns merges.
         */
        fun trainBpeVocab(corpus: String, targetVocabSize: Int): BpeVocab {
            val tokens = ArrayList<String>(targetVocabSize.coerceAtLeast(259))
            val scores = ArrayList<Float>(targetVocabSize.coerceAtLeast(259))
            val merges = ArrayList<Pair<String, String>>()

            // Special control tokens
            tokens.add(UNK_TOKEN); scores.add(0f)
            tokens.add(BOS_TOKEN); scores.add(0f)
            tokens.add(EOS_TOKEN); scores.add(0f)

            // Full 256 byte base alphabet
            for (b in 0..255) {
                tokens.add(byteToToken(b))
                scores.add(0f)
            }

            if (targetVocabSize <= tokens.size || corpus.isEmpty()) {
                return BpeVocab(tokens, scores.toFloatArray(), merges, bosId = 1, eosId = 2, unkId = 0)
            }

            // Use up to 64 KB sample for fast mobile-friendly BPE merge induction
            val sample = if (corpus.length > 65536) corpus.substring(0, 65536) else corpus
            val rawBytes = sample.toByteArray(Charsets.UTF_8)
            val seq = ArrayList<String>(rawBytes.size)
            for (b in rawBytes) seq.add(byteToToken(b.toInt() and 0xFF))

            val numMerges = targetVocabSize - tokens.size
            for (m in 0 until numMerges) {
                if (seq.size < 2) break
                val counts = HashMap<Long, Int>(4096)
                val pairLookup = HashMap<Long, Pair<String, String>>(4096)
                // Count adjacent pairs using packed key based on hash (exact verification via pair string)
                val pairCounts = HashMap<String, Int>(4096)
                for (i in 0 until seq.size - 1) {
                    val key = "${seq[i]}\u0000${seq[i + 1]}"
                    pairCounts[key] = (pairCounts[key] ?: 0) + 1
                }
                var bestKey: String? = null
                var bestCount = 1
                for ((k, c) in pairCounts) {
                    if (c > bestCount) {
                        bestCount = c
                        bestKey = k
                    }
                }
                if (bestKey == null) break
                val sep = bestKey.indexOf('\u0000')
                val left = bestKey.substring(0, sep)
                val right = bestKey.substring(sep + 1)
                val merged = left + right
                if (tokens.contains(merged)) break

                tokens.add(merged)
                scores.add(bestCount.toFloat())
                merges.add(left to right)

                // Replace occurrences in sequence
                var i = 0
                var write = 0
                while (i < seq.size) {
                    if (i + 1 < seq.size && seq[i] == left && seq[i + 1] == right) {
                        seq[write++] = merged
                        i += 2
                    } else {
                        seq[write++] = seq[i]
                        i++
                    }
                }
                while (seq.size > write) seq.removeAt(seq.size - 1)
                @Suppress("UNUSED_VARIABLE")
                val u1 = counts; val u2 = pairLookup
            }

            return BpeVocab(
                tokens = tokens,
                scores = scores.toFloatArray(),
                merges = merges,
                bosId = 1,
                eosId = 2,
                unkId = 0,
            )
        }
    }
}
