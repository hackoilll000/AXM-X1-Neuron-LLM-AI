package com.example.engine

import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest

/**
 * Chat template styles supported by AXM-X1: Neuron.
 */
enum class ChatTemplate(val label: String) {
    AXM_CHAT("AXM-X1 Chat"),
    NEURON_CHAT("Neuron 10M"),
    CHAT_ML("ChatML"),
    LLAMA3("Llama3"),
    RAW("Raw"),
}

/**
 * Detected BPE pre-tokenization / byte-mapping convention.
 */
enum class BpeStyle {
    NATIVE_AXM,
    SENTENCEPIECE, // Vocab uses U+2581 '▁' for spaces
    GPT2_BYTE,     // Vocab uses U+0120 'Ġ' (GPT-2 / Qwen2 / SmolLM2 bytes-to-unicode)
}

/**
 * Streaming UTF-8 decoder that buffers incomplete multi-byte sequences across token boundaries.
 */
class Utf8StreamDecoder {
    private val pending = ArrayList<Byte>(8)

    fun push(bytes: ByteArray): String {
        for (b in bytes) pending.add(b)
        val outLen = validPrefixLength(pending)
        if (outLen == 0) return ""
        val ready = ByteArray(outLen) { pending[it] }
        repeat(outLen) { pending.removeAt(0) }
        return String(ready, Charsets.UTF_8)
    }

    fun flush(): String {
        if (pending.isEmpty()) return ""
        val rem = ByteArray(pending.size) { pending[it] }
        pending.clear()
        return String(rem, Charsets.UTF_8)
    }

    private fun validPrefixLength(bytes: List<Byte>): Int {
        val n = bytes.size
        if (n == 0) return 0
        var checkStart = (n - 3).coerceAtLeast(0)
        while (checkStart < n) {
            val lead = bytes[checkStart].toInt() and 0xFF
            val expectedLen = when {
                lead and 0x80 == 0 -> 1
                lead and 0xE0 == 0xC0 -> 2
                lead and 0xF0 == 0xE0 -> 3
                lead and 0xF8 == 0xF0 -> 4
                else -> 1
            }
            if (checkStart + expectedLen > n) return checkStart
            checkStart += expectedLen
        }
        return n
    }
}

/**
 * Standalone `.axmtok` v1 token shard codec with SHA-256 integrity verification.
 */
object AxmtokCodec {
    private val MAGIC = byteArrayOf('A'.code.toByte(), 'X'.code.toByte(), 'M'.code.toByte(), 'T'.code.toByte())
    private const val VERSION = 1

    fun encode(vocab: BpeVocab): ByteArray {
        val out = ByteArrayOutputStream()
        fun writeInt(v: Int) = out.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v).array())
        fun writeFloat(v: Float) = out.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putFloat(v).array())
        fun writeStr(s: String) {
            val b = s.toByteArray(Charsets.UTF_8)
            writeInt(b.size)
            out.write(b)
        }
        out.write(MAGIC)
        writeInt(VERSION)
        writeInt(vocab.padId)
        writeInt(vocab.bosId)
        writeInt(vocab.eosId)
        writeInt(vocab.userId)
        writeInt(vocab.assistantId)
        writeInt(vocab.tokens.size)
        for (i in vocab.tokens.indices) {
            writeStr(vocab.tokens[i])
            writeFloat(vocab.scores.getOrElse(i) { 0f })
        }
        writeInt(vocab.merges.size)
        for ((a, b) in vocab.merges) {
            writeStr(a)
            writeStr(b)
        }
        val payload = out.toByteArray()
        val digest = MessageDigest.getInstance("SHA-256").digest(payload)
        return payload + digest
    }

    fun decode(bytes: ByteArray): BpeVocab {
        require(bytes.size > 40) { "Invalid .axmtok shard: too small (${bytes.size} bytes)" }
        val payload = bytes.copyOfRange(0, bytes.size - 32)
        val expectedHash = bytes.copyOfRange(bytes.size - 32, bytes.size)
        val actualHash = MessageDigest.getInstance("SHA-256").digest(payload)
        require(expectedHash.contentEquals(actualHash)) { "AXMTOK SHA-256 integrity check failed" }

        val buf = ByteBuffer.wrap(payload).order(ByteOrder.LITTLE_ENDIAN)
        val magic = ByteArray(4)
        buf.get(magic)
        require(magic.contentEquals(MAGIC)) { "Invalid .axmtok magic header" }
        val version = buf.int
        require(version == VERSION) { "Unsupported .axmtok version: $version" }

        fun readStr(): String {
            val len = buf.int
            val b = ByteArray(len)
            buf.get(b)
            return String(b, Charsets.UTF_8)
        }

        val padId = buf.int
        val bosId = buf.int
        val eosId = buf.int
        val userId = buf.int
        val assistantId = buf.int
        val tokenCount = buf.int
        val tokens = ArrayList<String>(tokenCount)
        val scores = FloatArray(tokenCount)
        for (i in 0 until tokenCount) {
            tokens.add(readStr())
            scores[i] = buf.float
        }
        val mergeCount = buf.int
        val merges = ArrayList<Pair<String, String>>(mergeCount)
        for (i in 0 until mergeCount) {
            merges.add(readStr() to readStr())
        }
        return BpeVocab(
            tokens = tokens,
            scores = scores,
            merges = merges,
            padId = padId,
            bosId = bosId,
            eosId = eosId,
            userId = userId,
            assistantId = assistantId,
        )
    }
}

/**
 * Pure Kotlin BPE tokenizer supporting:
 * 1. Native AXM byte-level BPE (<0xXX> fallback)
 * 2. SentencePiece BPE ('▁' / \u2581 space prefixing + score-ranked or merge-ranked merges)
 * 3. GPT-2 / Qwen2 / SmolLM2 byte-level BPE ('Ġ' / \u0120 + standard 256-entry bytes-to-unicode table)
 *
 * Splits and matches special tokens verbatim BEFORE BPE merges.
 */
class BpeTokenizer(val vocab: BpeVocab) {
    private val tokenToId: Map<String, Int>
    private val mergeRank: Map<Pair<String, String>, Int>
    private val specialTokensSorted: List<Pair<String, Int>>
    private val specialIdSet: Set<Int>
    val style: BpeStyle

    init {
        val map = HashMap<String, Int>(vocab.tokens.size * 2)
        var hasGpt2 = false
        var hasSp = false
        for (i in vocab.tokens.indices) {
            val tok = vocab.tokens[i]
            map.putIfAbsent(tok, i)
            if (!hasGpt2 && tok.indexOf('\u0120') >= 0) hasGpt2 = true
            if (!hasSp && tok.indexOf('\u2581') >= 0) hasSp = true
        }
        tokenToId = map

        style = when {
            hasGpt2 -> BpeStyle.GPT2_BYTE
            hasSp -> BpeStyle.SENTENCEPIECE
            else -> BpeStyle.NATIVE_AXM
        }

        val ranks = HashMap<Pair<String, String>, Int>(vocab.merges.size * 2)
        for (i in vocab.merges.indices) {
            ranks.putIfAbsent(vocab.merges[i], i)
        }
        mergeRank = ranks

        // Collect all known special tokens present in the vocab + control IDs
        val specialCandidates = LinkedHashMap<String, Int>()
        fun addControlToken(expectedTok: String, id: Int, requireExactString: Boolean) {
            if (id !in vocab.tokens.indices) return
            val actualTok = vocab.tokens[id]
            if (requireExactString && actualTok != expectedTok) return
            specialCandidates.putIfAbsent(actualTok, id)
        }
        addControlToken(PAD_TOKEN, vocab.padId, requireExactString = false)
        addControlToken(BOS_TOKEN, vocab.bosId, requireExactString = false)
        addControlToken(EOS_TOKEN, vocab.eosId, requireExactString = false)
        addControlToken(USER_TOKEN, vocab.userId, requireExactString = true)
        addControlToken(ASSISTANT_TOKEN, vocab.assistantId, requireExactString = true)

        for (lit in KNOWN_SPECIAL_LITERALS) {
            val id = map[lit]
            if (id != null) specialCandidates.putIfAbsent(lit, id)
        }
        // Any <|...|> token in GGUF/AXMQ vocab is treated as a verbatim special token
        for (i in vocab.tokens.indices) {
            val tok = vocab.tokens[i]
            if (tok.length >= 5 && tok.startsWith("<|") && tok.endsWith("|>")) {
                specialCandidates.putIfAbsent(tok, i)
            }
        }

        // Longest special token first so greedy scanning matches exact delimiters
        specialTokensSorted = specialCandidates.entries
            .map { it.key to it.value }
            .sortedByDescending { it.first.length }

        specialIdSet = buildSet {
            if (vocab.padId in vocab.tokens.indices) add(vocab.padId)
            if (vocab.bosId in vocab.tokens.indices) add(vocab.bosId)
            if (vocab.eosId in vocab.tokens.indices) add(vocab.eosId)
            if (vocab.userId in vocab.tokens.indices && vocab.tokens[vocab.userId] == USER_TOKEN) add(vocab.userId)
            if (vocab.assistantId in vocab.tokens.indices && vocab.tokens[vocab.assistantId] == ASSISTANT_TOKEN) add(vocab.assistantId)
            specialCandidates.values.forEach { add(it) }
        }
    }

    val vocabSize: Int get() = vocab.tokens.size

    fun isStopToken(id: Int): Boolean {
        if (id == vocab.eosId) return true
        if (id !in vocab.tokens.indices) return false
        return vocab.tokens[id] in CHAT_STOP_TOKENS
    }

    fun formatPrompt(userPrompt: String, systemPrompt: String = "", template: ChatTemplate): String {
        val sys = systemPrompt.trim()
        return when (template) {
            ChatTemplate.AXM_CHAT -> buildString {
                if (sys.isNotEmpty()) append(sys).append('\n')
                append("Q: ").append(userPrompt.trim()).append("\nA: ")
            }
            ChatTemplate.NEURON_CHAT -> buildString {
                if (sys.isNotEmpty()) append("<|user|>\n").append(sys).append("\n")
                else append("<|user|>\n")
                append(userPrompt.trim()).append("\n<|assistant|>\n")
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

    fun encode(text: String, addBos: Boolean = true, parseSpecial: Boolean = true): IntArray {
        val ids = ArrayList<Int>(text.length + 2)
        if (addBos && vocab.bosId in vocab.tokens.indices) ids.add(vocab.bosId)
        if (text.isEmpty()) return ids.toIntArray()

        if (!parseSpecial || specialTokensSorted.isEmpty()) {
            encodePlainSpan(text, isFirstSpan = true, outIds = ids)
            return ids.toIntArray()
        }

        var cursor = 0
        var firstPlain = true
        while (cursor < text.length) {
            var nextPos = Int.MAX_VALUE
            var matched: Pair<String, Int>? = null
            for (sp in specialTokensSorted) {
                val idx = text.indexOf(sp.first, startIndex = cursor)
                if (idx >= 0 && idx < nextPos) {
                    nextPos = idx
                    matched = sp
                }
            }
            if (matched == null) {
                encodePlainSpan(text.substring(cursor), isFirstSpan = firstPlain, outIds = ids)
                break
            }
            if (nextPos > cursor) {
                encodePlainSpan(text.substring(cursor, nextPos), isFirstSpan = firstPlain, outIds = ids)
                firstPlain = false
            }
            ids.add(matched.second)
            firstPlain = false
            cursor = nextPos + matched.first.length
        }
        return ids.toIntArray()
    }

    private fun encodePlainSpan(span: String, isFirstSpan: Boolean, outIds: MutableList<Int>) {
        if (span.isEmpty()) return
        when (style) {
            BpeStyle.SENTENCEPIECE -> encodeSentencePiece(span, isFirstSpan, outIds)
            BpeStyle.GPT2_BYTE -> encodeGpt2Byte(span, outIds)
            BpeStyle.NATIVE_AXM -> encodeNativeAxm(span, outIds)
        }
    }

    private fun encodeSentencePiece(span: String, isFirstSpan: Boolean, outIds: MutableList<Int>) {
        val replaced = span.replace(' ', '\u2581')
        val normalized = if (isFirstSpan) "\u2581$replaced" else replaced
        val pieces = ArrayList<String>(normalized.length)
        var i = 0
        while (i < normalized.length) {
            val cp = Character.codePointAt(normalized, i)
            val s = String(Character.toChars(cp))
            if (tokenToId.containsKey(s)) {
                pieces.add(s)
            } else {
                for (b in s.toByteArray(Charsets.UTF_8)) {
                    pieces.add("<0x%02X>".format(b.toInt() and 0xFF))
                }
            }
            i += Character.charCount(cp)
        }

        runBpeMerges(pieces)
        for (p in pieces) {
            val id = tokenToId[p]
            if (id != null) {
                outIds.add(id)
            } else {
                for (b in p.toByteArray(Charsets.UTF_8)) {
                    outIds.add(tokenToId["<0x%02X>".format(b.toInt() and 0xFF)] ?: vocab.padId)
                }
            }
        }
    }

    private fun encodeGpt2Byte(span: String, outIds: MutableList<Int>) {
        val bytes = span.toByteArray(Charsets.UTF_8)
        val pieces = ArrayList<String>(bytes.size)
        for (b in bytes) {
            pieces.add(GPT2_BYTE_TO_CHAR[b.toInt() and 0xFF].toString())
        }
        runBpeMerges(pieces)
        for (p in pieces) {
            val id = tokenToId[p]
            if (id != null) {
                outIds.add(id)
            } else {
                for (ch in p) {
                    val single = tokenToId[ch.toString()]
                    if (single != null) outIds.add(single)
                }
            }
        }
    }

    private fun encodeNativeAxm(span: String, outIds: MutableList<Int>) {
        val bytes = span.toByteArray(Charsets.UTF_8)
        val pieces = ArrayList<String>(bytes.size)
        for (b in bytes) {
            pieces.add(byteToNativeToken(b.toInt() and 0xFF))
        }
        runBpeMerges(pieces)
        for (p in pieces) {
            val id = tokenToId[p]
            if (id != null) {
                outIds.add(id)
            } else {
                for (rb in p.toByteArray(Charsets.UTF_8)) {
                    outIds.add(tokenToId[byteToNativeToken(rb.toInt() and 0xFF)] ?: vocab.padId)
                }
            }
        }
    }

    private fun runBpeMerges(pieces: MutableList<String>) {
        if (pieces.size < 2) return
        if (mergeRank.isNotEmpty()) {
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
        } else if (style == BpeStyle.SENTENCEPIECE) {
            // SentencePiece GGUFs (e.g. TinyLlama) rank merges via vocab scores
            while (pieces.size >= 2) {
                var bestScore = Float.NEGATIVE_INFINITY
                var bestIdx = -1
                for (i in 0 until pieces.size - 1) {
                    val merged = pieces[i] + pieces[i + 1]
                    val id = tokenToId[merged]
                    if (id != null) {
                        val sc = vocab.scores.getOrElse(id) { 0f }
                        if (sc > bestScore) {
                            bestScore = sc
                            bestIdx = i
                        }
                    }
                }
                if (bestIdx < 0) break
                pieces[bestIdx] = pieces[bestIdx] + pieces[bestIdx + 1]
                pieces.removeAt(bestIdx + 1)
            }
        }
    }

    fun decode(ids: IntArray, skipSpecialTokens: Boolean = true): String {
        val byteList = ArrayList<Byte>(ids.size * 2)
        var emittedNonSpecial = false
        for (id in ids) {
            if (id in specialIdSet) {
                if (!skipSpecialTokens && id in vocab.tokens.indices) {
                    for (b in vocab.tokens[id].toByteArray(Charsets.UTF_8)) byteList.add(b)
                }
                continue
            }
            val tb = tokenBytes(id, skipSpecialTokens = true)
            for (b in tb) byteList.add(b)
            if (tb.isNotEmpty()) emittedNonSpecial = true
        }
        val raw = String(byteList.toByteArray(), Charsets.UTF_8)
        return if (style == BpeStyle.SENTENCEPIECE && emittedNonSpecial && raw.startsWith(' ')) {
            raw.substring(1)
        } else {
            raw
        }
    }

    fun tokenBytes(id: Int, skipSpecialTokens: Boolean = true): ByteArray {
        if (id < 0 || id >= vocab.tokens.size) return ByteArray(0)
        if (id in specialIdSet) {
            return if (skipSpecialTokens) ByteArray(0) else vocab.tokens[id].toByteArray(Charsets.UTF_8)
        }
        val tok = vocab.tokens[id]
        return when (style) {
            BpeStyle.GPT2_BYTE -> decodeGpt2TokenBytes(tok)
            BpeStyle.SENTENCEPIECE -> {
                val out = ArrayList<Byte>(tok.length + 2)
                appendHexOrUtf8Bytes(tok.replace('\u2581', ' '), out)
                out.toByteArray()
            }
            BpeStyle.NATIVE_AXM -> {
                val out = ArrayList<Byte>(tok.length + 2)
                appendHexOrUtf8Bytes(tok, out)
                out.toByteArray()
            }
        }
    }

    fun decodeToken(id: Int): String = String(tokenBytes(id), Charsets.UTF_8)

    private fun decodeGpt2TokenBytes(tok: String): ByteArray {
        val out = ArrayList<Byte>(tok.length)
        var i = 0
        while (i < tok.length) {
            val ch = tok[i]
            val mapped = GPT2_CHAR_TO_BYTE[ch]
            if (mapped != null) {
                out.add(mapped.toByte())
            } else {
                val cp = Character.codePointAt(tok, i)
                val s = String(Character.toChars(cp))
                for (b in s.toByteArray(Charsets.UTF_8)) out.add(b)
                i += Character.charCount(cp)
                continue
            }
            i++
        }
        return out.toByteArray()
    }

    private fun appendHexOrUtf8Bytes(tok: String, out: MutableList<Byte>) {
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
        const val PAD_ID = 0
        const val BOS_ID = 1
        const val EOS_ID = 2
        const val USER_ID = 3
        const val ASSISTANT_ID = 4

        const val PAD_TOKEN = "<|pad|>"
        const val BOS_TOKEN = "<|bos|>"
        const val EOS_TOKEN = "<|eos|>"
        const val USER_TOKEN = "<|user|>"
        const val ASSISTANT_TOKEN = "<|assistant|>"

        private val KNOWN_SPECIAL_LITERALS = listOf(
            "<|im_start|>",
            "<|im_end|>",
            "<|eot_id|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|endoftext|>",
            "<|bos|>",
            "<|eos|>",
            "<bos>",
            "<eos>",
            "<unk>",
            "<s>",
            "</s>",
        )

        private val CHAT_STOP_TOKENS = setOf(
            "<|eos|>",
            "<eos>",
            "</s>",
            "<|im_end|>",
            "<|eot_id|>",
            "<|endoftext|>",
            "<|user|>",
        )

        /**
         * Standard GPT-2 / Qwen2 / SmolLM2 256-entry bytes-to-unicode bijection.
         */
        val GPT2_BYTE_TO_CHAR: CharArray = CharArray(256).apply {
            val isDirect = BooleanArray(256)
            for (b in 33..126) isDirect[b] = true
            for (b in 161..172) isDirect[b] = true
            for (b in 174..255) isDirect[b] = true
            var extra = 256
            for (b in 0..255) {
                this[b] = if (isDirect[b]) b.toChar() else (extra++).toChar()
            }
        }

        val GPT2_CHAR_TO_BYTE: Map<Char, Int> = HashMap<Char, Int>(512).apply {
            for (b in 0..255) put(GPT2_BYTE_TO_CHAR[b], b)
        }

        private fun byteToNativeToken(b: Int): String =
            if (b in 32..126 && b != '<'.code && b != '>'.code) b.toChar().toString()
            else "<0x%02X>".format(b)

        private fun isWordInnerToken(tok: String): Boolean {
            if (tok.isEmpty() || tok.startsWith("<0x")) return false
            for (ch in tok) {
                val c = ch.code
                val ok = (c in 'a'.code..'z'.code) || (c in 'A'.code..'Z'.code) || (c in '0'.code..'9'.code) || c == '_'.code
                if (!ok) return false
            }
            return true
        }

        /**
         * Trains a byte-level BPE vocabulary directly from a raw UTF-8 text corpus.
         * Exact reserved special token IDs:
         *   0=<|pad|>, 1=<|bos|>, 2=<|eos|>, 3=<|user|>, 4=<|assistant|>
         * followed by IDs 5..260 (all 256 raw byte tokens) and learned word-level BPE merges.
         */
        fun trainBpeVocab(corpus: String, targetVocabSize: Int): BpeVocab {
            val tokens = ArrayList<String>(targetVocabSize.coerceAtLeast(261))
            val scores = ArrayList<Float>(targetVocabSize.coerceAtLeast(261))
            val merges = ArrayList<Pair<String, String>>()

            tokens.add(PAD_TOKEN); scores.add(0f)       // 0
            tokens.add(BOS_TOKEN); scores.add(0f)       // 1
            tokens.add(EOS_TOKEN); scores.add(0f)       // 2
            tokens.add(USER_TOKEN); scores.add(0f)      // 3
            tokens.add(ASSISTANT_TOKEN); scores.add(0f) // 4

            for (b in 0..255) {
                tokens.add(byteToNativeToken(b))
                scores.add(0f)
            }

            if (targetVocabSize <= tokens.size || corpus.isEmpty()) {
                return BpeVocab(
                    tokens = tokens,
                    scores = scores.toFloatArray(),
                    merges = merges,
                    padId = PAD_ID,
                    bosId = BOS_ID,
                    eosId = EOS_ID,
                    userId = USER_ID,
                    assistantId = ASSISTANT_ID,
                )
            }

            val rawSample = if (corpus.length > 131072) corpus.substring(0, 131072) else corpus
            val sample = rawSample.replace(Regex("""<\|[a-zA-Z0-9_]+\|>"""), " ")
            val rawBytes = sample.toByteArray(Charsets.UTF_8)
            val seq = ArrayList<String>(rawBytes.size)
            for (b in rawBytes) seq.add(byteToNativeToken(b.toInt() and 0xFF))

            val numMerges = targetVocabSize - tokens.size
            for (m in 0 until numMerges) {
                if (seq.size < 2) break
                val pairCounts = HashMap<String, Int>(4096)
                for (i in 0 until seq.size - 1) {
                    val left = seq[i]
                    val right = seq[i + 1]
                    if (!isWordInnerToken(left) || !isWordInnerToken(right)) continue
                    val key = "$left\u0000$right"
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
            }

            return BpeVocab(
                tokens = tokens,
                scores = scores.toFloatArray(),
                merges = merges,
                padId = PAD_ID,
                bosId = BOS_ID,
                eosId = EOS_ID,
                userId = USER_ID,
                assistantId = ASSISTANT_ID,
            )
        }
    }
}
