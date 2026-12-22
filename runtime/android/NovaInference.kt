package com.nova.runtime

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.Closeable
import java.nio.LongBuffer
import kotlin.math.exp
import kotlin.random.Random

/**
 * Android ONNX Runtime inference wrapper for `nova_micro_int8.onnx`.
 * Tuned for CPU / XNNPACK execution on devices such as Snapdragon 4 Gen 2.
 */
class NovaInference(
    modelBytes: ByteArray,
    private val contextLength: Int = 256,
    private val numThreads: Int = 4,
) : Closeable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    init {
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(numThreads)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            // Enable XNNPACK if available in the bundled onnxruntime-android AAR.
            try {
                addXnnpack(emptyMap())
            } catch (_: Throwable) {
                // Fall back gracefully to default CPU execution provider.
            }
        }
        session = env.createSession(modelBytes, opts)
    }

    fun generate(
        tokenizer: NovaTokenizer,
        prompt: String,
        maxNewTokens: Int = 80,
        temperature: Float = 0.8f,
        topK: Int = 40,
    ): String {
        val tokens = tokenizer.encode(prompt, allowSpecial = true).toMutableList()
        if (tokens.isEmpty()) {
            tokens.add(tokenizer.eosTokenId ?: 0)
        }

        for (step in 0 until maxNewTokens) {
            val startIdx = maxOf(0, tokens.size - contextLength)
            val window = tokens.subList(startIdx, tokens.size)
            val seqLen = window.size.toLong()
            val inputBuf = LongBuffer.allocate(window.size)
            for (id in window) {
                inputBuf.put(id.toLong())
            }
            inputBuf.rewind()

            val nextId = OnnxTensor.createTensor(env, inputBuf, longArrayOf(1L, seqLen)).use { tensor ->
                session.run(mapOf("input_ids" to tensor)).use { results ->
                    @Suppress("UNCHECKED_CAST")
                    val logits3d = results[0].value as Array<Array<FloatArray>>
                    val lastLogits = logits3d[0][window.size - 1]
                    sampleToken(lastLogits, temperature, topK)
                }
            }

            tokens.add(nextId)
            if (nextId == tokenizer.eosTokenId) break
        }

        return tokenizer.decode(tokens.toIntArray())
    }

    private fun sampleToken(logits: FloatArray, temperature: Float, topK: Int): Int {
        if (temperature <= 0f) {
            var bestIdx = 0
            var bestVal = logits[0]
            for (i in 1 until logits.size) {
                if (logits[i] > bestVal) {
                    bestVal = logits[i]
                    bestIdx = i
                }
            }
            return bestIdx
        }

        val k = minOf(maxOf(1, topK), logits.size)
        val topIndices = logits.indices
            .sortedByDescending { logits[it] }
            .take(k)

        val maxLogit = topIndices.maxOf { logits[it] / temperature }
        val probs = DoubleArray(k)
        var sum = 0.0
        for (i in 0 until k) {
            val p = exp(((logits[topIndices[i]] / temperature) - maxLogit).toDouble())
            probs[i] = p
            sum += p
        }

        val r = Random.nextDouble() * sum
        var cumulative = 0.0
        for (i in 0 until k) {
            cumulative += probs[i]
            if (r <= cumulative) return topIndices[i]
        }
        return topIndices.last()
    }

    override fun close() {
        session.close()
    }
}
