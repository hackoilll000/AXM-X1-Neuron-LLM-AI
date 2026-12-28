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
    CHAT_ML("ChatML"),
    LLAMA3("Llama3"),
    RAW("Raw"),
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
        // Scan backwards up to 3 bytes to see if a multi-byte UTF-8 sequence is incomplete at tail
        var checkStart = (n - 3).coerceAtLeast(0)
        while (checkStart < n) {
            val lead = bytes[checkStart].toInt() and 0xFF
            val expectedLen = when {
                lead and 0x80 == 0 -> 1
                lead and 0xE0 == 0xC0 -> 2
                lead and 0xF0 == 0xE0 -> 3
                lead and 0xF8 == 0xF0 -> 4
                else -> 1 // continuation or invalid byte
            }
            if (checkStart + expectedLen > n) {
                return checkStart
            }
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
 * Pure Kotlin byte-level UTF-8 BPE tokenizer & vocabulary trainer for AXM-X1: Neuron.
 * Enforces exact special token IDs:
 *   0 = <|pad|>, 1 = <|bos|>, 2 = <|eos|>, 3 = <|user|>, 4 = <|assistant|>
 * followed by all 256 byte tokens (IDs 5..260) and learned BPE merges (261+).
 */
class BpeTokenizer(val vocab: BpeVocab) {
    private val tokenToId: Map<String, Int>
    private val mergeRank: Map<Pair<String, String>, Int>
    private val specialTokens: List<Pair<String, Int>>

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

        specialTokens = listOf(
            PAD_TOKEN to vocab.padId,
            BOS_TOKEN to vocab.bosId,
            EOS_TOKEN to vocab.eosId,
            USER_TOKEN to vocab.userId,
            ASSISTANT_TOKEN to vocab.assistantId,
        )
    }

    val vocabSize: Int get() = vocab.tokens.size

    fun formatPrompt(userPrompt: String, systemPrompt: String = "", template: ChatTemplate): String {
        val sys = systemPrompt.trim()
        return when (template) {
            ChatTemplate.AXM_CHAT -> buildString {
                if (sys.isNotEmpty()) append(sys).append('\n')
                append(USER_TOKEN).append(userPrompt.trim()).append(EOS_TOKEN).append(ASSISTANT_TOKEN)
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
        if (addBos) ids.add(vocab.bosId)
        if (text.isEmpty()) return ids.toIntArray()

        if (!parseSpecial) {
            encodePlainSpan(text, ids)
            return ids.toIntArray()
        }

        var cursor = 0
        while (cursor < text.length) {
            var nextMatchPos = Int.MAX_VALUE
            var nextMatchTok: Pair<String, Int>? = null
            for (sp in specialTokens) {
                val idx = text.indexOf(sp.first, startIndex = cursor)
                if (idx >= 0 && idx < nextMatchPos) {
                    nextMatchPos = idx
                    nextMatchTok = sp
                }
            }
            if (nextMatchTok == null) {
                encodePlainSpan(text.substring(cursor), ids)
                break
            }
            if (nextMatchPos > cursor) {
                encodePlainSpan(text.substring(cursor, nextMatchPos), ids)
            }
            ids.add(nextMatchTok.second)
            cursor = nextMatchPos + nextMatchTok.first.length
        }
        return ids.toIntArray()
    }

    private fun encodePlainSpan(span: String, outIds: MutableList<Int>) {
        if (span.isEmpty()) return
        val bytes = span.toByteArray(Charsets.UTF_8)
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

        for (p in pieces) {
            val id = tokenToId[p]
            if (id != null) {
                outIds.add(id)
            } else {
                // Byte-level fallback guarantees 100% lossless round-trip for any UTF-8 input
                val rawBytes = p.toByteArray(Charsets.UTF_8)
                for (rb in rawBytes) {
                    outIds.add(tokenToId[byteToToken(rb.toInt() and 0xFF)] ?: vocab.padId)
                }
            }
        }
    }

    fun decode(ids: IntArray, skipSpecialTokens: Boolean = true): String {
        val byteList = ArrayList<Byte>(ids.size * 2)
        for (id in ids) {
            if (isSpecialId(id)) {
                if (!skipSpecialTokens) {
                    for (b in vocab.tokens[id].toByteArray(Charsets.UTF_8)) byteList.add(b)
                }
                continue
            }
            appendTokenBytes(id, byteList)
        }
        return String(byteList.toByteArray(), Charsets.UTF_8)
    }

    fun tokenBytes(id: Int, skipSpecialTokens: Boolean = true): ByteArray {
        if (id < 0 || id >= vocab.tokens.size) return ByteArray(0)
        if (isSpecialId(id)) {
            return if (skipSpecialTokens) ByteArray(0) else vocab.tokens[id].toByteArray(Charsets.UTF_8)
        }
        val list = ArrayList<Byte>(8)
        appendTokenBytes(id, list)
        return list.toByteArray()
    }

    fun decodeToken(id: Int): String = String(tokenBytes(id), Charsets.UTF_8)

    private fun isSpecialId(id: Int): Boolean =
        id == vocab.padId || id == vocab.bosId || id == vocab.eosId ||
            id == vocab.userId || id == vocab.assistantId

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

        private fun byteToToken(b: Int): String =
            if (b in 32..126 && b != '<'.code && b != '>'.code) b.toChar().toString()
            else "<0x%02X>".format(b)

        /**
         * Trains a byte-level BPE vocabulary directly from a raw UTF-8 text corpus.
         * Exact reserved special token IDs:
         *   0=<|pad|>, 1=<|bos|>, 2=<|eos|>, 3=<|user|>, 4=<|assistant|>
         * followed by IDs 5..260 (all 256 raw byte tokens) and learned BPE merges.
         */
        fun trainBpeVocab(corpus: String, targetVocabSize: Int): BpeVocab {
            val tokens = ArrayList<String>(targetVocabSize.coerceAtLeast(261))
            val scores = ArrayList<Float>(targetVocabSize.coerceAtLeast(261))
            val merges = ArrayList<Pair<String, String>>()

            // Exact special tokens at IDs 0..4
            tokens.add(PAD_TOKEN); scores.add(0f)       // 0
            tokens.add(BOS_TOKEN); scores.add(0f)       // 1
            tokens.add(EOS_TOKEN); scores.add(0f)       // 2
            tokens.add(USER_TOKEN); scores.add(0f)      // 3
            tokens.add(ASSISTANT_TOKEN); scores.add(0f) // 4

            // Full 256 byte base alphabet at IDs 5..260
            for (b in 0..255) {
                tokens.add(byteToToken(b))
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

            val sample = if (corpus.length > 65536) corpus.substring(0, 65536) else corpus
            val rawBytes = sample.toByteArray(Charsets.UTF_8)
            val seq = ArrayList<String>(rawBytes.size)
            for (b in rawBytes) seq.add(byteToToken(b.toInt() and 0xFF))

            val numMerges = targetVocabSize - tokens.size
            for (m in 0 until numMerges) {
                if (seq.size < 2) break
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
