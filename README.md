# Speaker Diarization + Recognition — Hybrid Voxtral/vLLM Pipeline

An advanced, production-grade speech processing and audio intelligence pipeline combining **Resemblyzer** voice embedding, **SpectralClusterer** diarization, and Mistral's **Voxtral-Mini-3B** via **vLLM** for hybrid transcription, sentiment analysis, conversation summarization, and structured metadata extraction via function calling.

---

## 🚀 Key Features

- **Hybrid Transcription Architecture**: 
  - **Mode B**: Full audio processing for precise word-level timestamps and complete coverage (capturing post-diarization tails).
  - **Mode A**: Per-segment isolated transcription for high text quality and elimination of cross-segment hallucinations.
  - **Smart Merge**: Automatically anchors Mode B temporal boundaries with Mode A verified text.
- **Diarization**: Unsupervised speaker clustering using deep voice embeddings (`Resemblyzer` + `SpectralClusterer`).
- **Deep Audio Understanding**:
  - Per-speaker and overall sentiment scoring with emotional arcs.
  - Structured conversation summaries (headline, key points, conclusion).
  - Automated open queries (topics, tone, dialect/register recognition, key moments).
  - Strict JSON schema validation via OpenAI-compatible **vLLM Function Calling**.

---

## 🛠️ System Architecture

```
Audio File
    │
    ├─► Resemblyzer + SpectralClusterer  →  (speaker, t_start, t_end) segments
    │
    ├─► HYBRID TRANSCRIPTION
    │       ├─ Mode B  →  word timestamps + full coverage  (boundaries)
    │       └─ Mode A  →  isolated-segment transcription   (text quality)
    │               └─► merge: B boundaries + A text  →  final transcript
    │
    └─► AUDIO UNDERSTANDING
            ├─ Sentiment scores  (per-speaker float + label)
            ├─ Conversation summary
            ├─ Topics / tone / dialect / key moment
            └─ Structured metadata via function calling
```

---

## 📦 Prerequisites & Installation

1. **Start the vLLM server** with Voxtral support in your terminal:
   ```bash
   pip install vllm[audio]
   python -m vllm.entrypoints.openai.api_server \
       --model mistralai/Voxtral-Mini-3B-2507 \
       --host 0.0.0.0 --port 8000
   ```

2. **Install Python dependencies** in your environment (Google Colab or local Jupyter Notebook):
   ```bash
   pip install -q webrtcvad spectralcluster pydub resemblyzer openai librosa matplotlib
   ```

---

## ⚙️ Configuration

Configure your audio file path, language, and merging hyperparameters in the global config cell:

```python
AUDIO_FILE      = '/content/audio_sample_191.wav'
LANGUAGE        = 'ar'                          # ISO 639-1 (e.g. 'ar', 'en')
VLLM_BASE_URL   = 'http://localhost:8000/v1'
VOXTRAL_MODEL   = 'mistralai/Voxtral-Mini-3B-2507'
EMBED_RATE      = 16                            # Resemblyzer embeddings/sec
DEVICE          = 'cpu'                         # 'cuda' if GPU available

# Diarization
MIN_CLUSTERS    = 2
MAX_CLUSTERS    = 10

# Hybrid merge
MIN_SEGMENT_SEC = 0.5    # drop segments shorter than this before Mode A
PAD_MS          = 200    # padding around each segment slice (ms)
OVERLAP_SEC     = 0.3    # max gap for boundary matching
```

---

## 📋 Notebook Structure

1. **Dependencies & Setup**: Installs required audio and clustering libraries.
2. **Global Configuration**: Sets paths, model endpoints, and thresholds.
3. **Audio Utilities**: Waveform/spectrogram plotting, base64 data URI conversion, and vLLM message builders.
4. **Diarization**: Extracts voice embeddings via Resemblyzer and clusters speaker turns using SpectralClusterer.
5. **vLLM Client**: Initializes the OpenAI-compatible client pointing to the local vLLM server.
6. **Hybrid Transcription**: Executes Mode B (timestamps) and Mode A (isolated turns), then merges them intelligently.
7. **Audio Understanding**: Leverages Voxtral for sentiment scoring, summarization, dialect analysis, and function calling.
8. **Consolidated Pipeline Output**: Prints a clean, formatted report combining transcriptions, sentiments, summaries, and metadata.

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
