package com.nova.mobile.data

import androidx.room.*

@Entity(tableName = "conversations")
data class ConversationEntity(
    @PrimaryKey val id: String,
    val title: String,
    val modelName: String = "NOVA Mobile",
    val createdAt: String,
    val updatedAt: String
)

@Entity(
    tableName = "messages",
    foreignKeys = [ForeignKey(
        entity = ConversationEntity::class,
        parentColumns = ["id"],
        childColumns = ["conversationId"],
        onDelete = ForeignKey.CASCADE
    )],
    indices = [Index("conversationId")]
)
data class MessageEntity(
    @PrimaryKey(autoGenerate = true) val id: Long = 0,
    val conversationId: String,
    val role: String,
    val content: String,
    val tokenCount: Int = 0,
    val createdAt: String
)

@Entity(tableName = "memories", indices = [Index(value = ["key"], unique = true)])
data class MemoryEntity(
    @PrimaryKey(autoGenerate = true) val id: Long = 0,
    val key: String,
    val value: String,
    val source: String = "user",
    val updatedAt: String
)

@Entity(tableName = "action_logs")
data class ActionLogEntity(
    @PrimaryKey(autoGenerate = true) val id: Long = 0,
    val conversationId: String?,
    val actionType: String,   // "move_file" | "send_whatsapp" | "draft_email"
    val payloadJson: String,
    val status: String,       // "pending" | "approved" | "executed" | "denied" | "failed"
    val createdAt: String
)
