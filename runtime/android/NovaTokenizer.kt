package com.nova.runtime

import org.json.JSONObject

/**
 * Portable byte-level BPE tokenizer matching the `nova-bpe-v1` JSON contract
 * produced by `tokenizer/bpe.py` (`nova_bpe_4k.json`).
 */
class NovaTokenizer(jsonText: String) {
    private val pattern: Regex
    private val specialTokens: List<String>
    private val specialToId: Map<String, Int>
    private val idToSpecial: Map<Int, String>
    private val specialRegex: Regex?
    private val merges: Map<Pair<Int, Int>, Int>
    private val tokenBytes: Map<Int, ByteArray>

    val eosTokenId: Int?
        get() = specialToId["<|endoftext|>"]

    init {
        val root = JSONObject(jsonText)
        pattern = Regex(root.getString("pattern"))

        val specialsArr = root.getJSONArray("special_tokens")
        val specialsList = mutableListOf<String>()
        for (i in 0 until specialsArr.length()) {
            specialsList.add(specialsArr.getString(i))
        }
        specialTokens = specialsList

        val s2i = mutableMapOf<String, Int>()
        val i2s = mutableMapOf<Int, String>()
        specialTokens.forEachIndexed { idx, tok ->
            val id = 256 + idx
            s2i[tok] = id
            i2s[id] = tok
        }
        specialToId = s2i
        idToSpecial = i2s

        specialRegex = if (specialTokens.isEmpty()) {
            null
        } else {
            val escaped = specialTokens.sortedByDescending { it.length }.joinToString("|") { Regex.escape(it) }
            Regex("($escaped)")
        }

        val bytesMap = mutableMapOf<Int, ByteArray>()
        for (b in 0..255) {
            bytesMap[b] = byteArrayOf(b.toByte())
        }
        val mergesMap = mutableMapOf<Pair<Int, Int>, Int>()
        val mergesArr = root.getJSONArray("merges")
        for (i in 0 until mergesArr.length()) {
            val entry = mergesArr.getJSONArray(i)
            val a = entry.getInt(0)
            val b = entry.getInt(1)
            val newId = entry.getInt(2)
            mergesMap[a to b] = newId
            val left = bytesMap[a] ?: ByteArray(0)
            val right = bytesMap[b] ?: ByteArray(0)
            bytesMap[newId] = left + right
        }
        merges = mergesMap
        tokenBytes = bytesMap
    }

    fun encode(text: String, allowSpecial: Boolean = true): IntArray {
        if (text.isEmpty()) return IntArray(0)
        val out = mutableListOf<Int>()

        if (!allowSpecial || specialRegex == null) {
            pattern.findAll(text).forEach { m -> out.addAll(encodeChunk(m.value)) }
            return out.toIntArray()
        }

        var cursor = 0
        for (match in specialRegex.findAll(text)) {
            if (match.range.first > cursor) {
                val plain = text.substring(cursor, match.range.first)
                pattern.findAll(plain).forEach { m -> out.addAll(encodeChunk(m.value)) }
            }
            val specialId = specialToId[match.value]
            if (specialId != null) {
                out.add(specialId)
            }
            cursor = match.range.last + 1
        }
        if (cursor < text.length) {
            val tail = text.substring(cursor)
            pattern.findAll(tail).forEach { m -> out.addAll(encodeChunk(m.value)) }
        }
        return out.toIntArray()
    }

    fun decode(ids: IntArray): String {
        val raw = mutableListOf<Byte>()
        for (tid in ids) {
            val special = idToSpecial[tid]
            if (special != null) {
                special.encodeToByteArray().forEach { raw.add(it) }
            } else {
                val bytes = tokenBytes[tid]
                    ?: throw IllegalArgumentException("Unknown token ID: $tid")
                bytes.forEach { raw.add(it) }
            }
        }
        return raw.toByteArray().decodeToString()
    }

    private fun encodeChunk(chunk: String): List<Int> {
        var ids = chunk.encodeToByteArray().map { it.toInt() and 0xFF }
        while (ids.size >= 2) {
            var bestPair: Pair<Int, Int>? = null
            var bestRank = Int.MAX_VALUE
            for (i in 0 until ids.size - 1) {
                val pair = ids[i] to ids[i + 1]
                val rank = merges[pair]
                if (rank != null && rank < bestRank) {
                    bestRank = rank
                    bestPair = pair
                }
            }
            if (bestPair == null) break
            val mergedId = merges[bestPair]!!
            ids = mergeSequence(ids, bestPair.first, bestPair.second, mergedId)
        }
        return ids
    }

    private fun mergeSequence(seq: List<Int>, a: Int, b: Int, newId: Int): List<Int> {
        val out = ArrayList<Int>(seq.size)
        var i = 0
        while (i < seq.size) {
            if (i + 1 < seq.size && seq[i] == a && seq[i + 1] == b) {
                out.add(newId)
                i += 2
            } else {
                out.add(seq[i])
                i += 1
            }
        }
        return out
    }
}
