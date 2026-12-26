package com.nova.mobile.network

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.util.concurrent.TimeUnit

class NovaPcBridge(private val pcBaseUrl: String) {
    private val client = OkHttpClient.Builder()
        .connectTimeout(4, TimeUnit.SECONDS)
        .readTimeout(90, TimeUnit.SECONDS)
        .build()

    private val jsonType = "application/json; charset=utf-8".toMediaType()

    suspend fun isReachable(): Boolean = withContext(Dispatchers.IO) {
        runCatching {
            val req = Request.Builder().url("$pcBaseUrl/api/health").get().build()
            client.newCall(req).execute().use { it.isSuccessful }
        }.getOrDefault(false)
    }

    suspend fun sendChat(convId: String, content: String, mode: String = "nova-fusion"): String =
        withContext(Dispatchers.IO) {
            val body = JSONObject()
                .put("content", content)
                .put("mode", mode)
                .toString()
                .toRequestBody(jsonType)
            val req = Request.Builder()
                .url("$pcBaseUrl/api/conversations/$convId/chat")
                .post(body)
                .build()
            client.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) error("PC NOVA error: HTTP ${resp.code}")
                val parsed = JSONObject(resp.body?.string().orEmpty())
                parsed.optJSONObject("message")?.optString("content")
                    ?: parsed.optString("reply", "Done.")
            }
        }
}
