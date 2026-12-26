package com.nova.mobile.actions

import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.documentfile.provider.DocumentFile
import java.net.URLEncoder

object MobileActionExecutor {

    /** 1. Safe WhatsApp pre-filled message (zero ban risk, user taps Send). */
    fun openWhatsAppDraft(context: Context, phoneWithCountryCode: String, message: String) {
        val cleanPhone = phoneWithCountryCode.filter { it.isDigit() }
        val encoded = URLEncoder.encode(message, "UTF-8")
        val uri = Uri.parse("https://wa.me/$cleanPhone?text=$encoded")
        val intent = Intent(Intent.ACTION_VIEW, uri).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(intent)
    }

    /** 2. Draft email in Gmail / default mail client with recipient, subject, and body. */
    fun openEmailDraft(context: Context, to: String, subject: String, body: String) {
        val intent = Intent(Intent.ACTION_SENDTO).apply {
            data = Uri.parse("mailto:")
            putExtra(Intent.EXTRA_EMAIL, arrayOf(to))
            putExtra(Intent.EXTRA_SUBJECT, subject)
            putExtra(Intent.EXTRA_TEXT, body)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(Intent.createChooser(intent, "Draft Email").apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        })
    }

    /** 3. Move a file inside a user-granted SAF folder tree (persisted via ACTION_OPEN_DOCUMENT_TREE). */
    fun moveFileInGrantedTree(
        context: Context,
        treeUri: Uri,
        fileName: String,
        targetSubfolder: String
    ): Result<String> = runCatching {
        val root = DocumentFile.fromTreeUri(context, treeUri)
            ?: error("Folder permission not granted. Grant folder access first.")
        val source = root.findFile(fileName) ?: error("File '$fileName' not found.")
        val destDir = root.findFile(targetSubfolder)
            ?: root.createDirectory(targetSubfolder)
            ?: error("Could not create folder '$targetSubfolder'.")
        val copied = destDir.createFile(source.type ?: "application/octet-stream", fileName)
            ?: error("Could not create destination file.")

        context.contentResolver.openInputStream(source.uri)?.use { input ->
            context.contentResolver.openOutputStream(copied.uri)?.use { output ->
                input.copyTo(output)
            }
        } ?: error("Failed to read source file.")

        source.delete()
        "Moved '$fileName' → '$targetSubfolder/$fileName'"
    }
}
