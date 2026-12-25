# NOVA Cross-Device Runtime

This directory holds lightweight, PyTorch-free runtime scaffolds for running the exported **NOVA-Micro** artifact bundle (`export/`) on Windows and Android.

## Shared Artifact Bundle (`export/`)

Run `export/export_cross_device.py` to generate:
- `export/nova_micro.onnx` — FP32 ONNX model
- `export/nova_micro_int8.onnx` — dynamically quantized INT8 ONNX model
- `export/nova_config.json` — model architecture metadata (`context_length`, `vocab_size`, etc.)
- `export/nova_bpe_4k.json` — portable `nova-bpe-v1` tokenizer contract

## Windows Local Agent (`runtime/windows/nova_agent.py`)

Runs purely on `onnxruntime` + `numpy` + Python stdlib, using the shared SQLite database at `runtime/db/nova.db` and an explicit `[y/N]` user-approval gate before local actions.

```powershell
D:\ProgrammingCourse\PROJECT_NOVA\.venv\Scripts\python.exe runtime\windows\nova_agent.py
```

Commands inside the loop:
- Any prompt text → generates a continuation with `nova_micro_int8.onnx`
- `/note <text>` → asks `[y/N]` approval before simulating note creation
- `/open <app>` → asks `[y/N]` approval before simulating app launch
- `exit` / `quit` → exits cleanly

## Local Web Chat (`runtime/web/`)

Install the web server dependencies in the project environment and start the app from the repository root:

```powershell
D:\ProgrammingCourse\PROJECT_NOVA\.venv\Scripts\python.exe -m pip install fastapi "uvicorn[standard]"
D:\ProgrammingCourse\PROJECT_NOVA\.venv\Scripts\python.exe -m uvicorn runtime.web.server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. The default Ollama agent uses the local model and can search saved messages across previous conversations; recent messages from the active conversation are included automatically. Uploaded RAG documents can be removed from the sidebar after confirmation. The app also offers per-reply read-aloud, voice input, file upload, a fixed desktop chat-history sidebar, a mobile navigation drawer, and a browser-persisted light/dark theme. The optional NOVA-Micro mode uses `export/nova_micro_int8.onnx` and `export/nova_bpe_4k.json` locally; it remains experimental and is trained for story continuation, not general assistant answers.

## Android Studio Integration (`runtime/android/`)

1. Copy `export/nova_micro_int8.onnx`, `export/nova_bpe_4k.json`, and `export/nova_config.json` into `app/src/main/assets/`.
2. Copy `NovaTokenizer.kt` and `NovaInference.kt` into `app/src/main/java/com/nova/runtime/`.
3. Add ONNX Runtime for Android to `app/build.gradle.kts`:
   ```kotlin
   implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
   ```
4. Instantiate and run off the main thread (CPU / XNNPACK friendly for Snapdragon 4 Gen 2):
   ```kotlin
   val tokJson = assets.open("nova_bpe_4k.json").bufferedReader().use { it.readText() }
   val modelBytes = assets.open("nova_micro_int8.onnx").use { it.readBytes() }
   val tokenizer = NovaTokenizer(tokJson)
   NovaInference(modelBytes, contextLength = 256, numThreads = 4).use { engine ->
       val output = engine.generate(tokenizer, "Once upon a time", maxNewTokens = 80)
   }
   ```
