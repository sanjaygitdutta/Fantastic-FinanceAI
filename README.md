# 💹 FinaceAI v5.0: Multimodal Forensic Terminal

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![UI: Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Engine: Gemini 2.5](https://img.shields.io/badge/Engine-Gemini_2.5_Flash-4285F4.svg)](https://deepmind.google/technologies/gemini/)

**FinaceAI** is an institutional-grade multimodal engine designed for forensic analysis of financial earnings calls. It synchronously processes **Video, Audio, Slides, and Transcripts** to detect hidden market signals, factual contradictions, and executive sentiment with high-precision temporal alignment.

---

## 🚀 Key Intelligence Features

- **⚡ Interactive Synchronicity**: Forensic chart-to-video seeking. Click any "sentiment dip" on the timeline to seek the video player to that exact second.
- **🔍 Multimodal Anomaly Detection**: Automatically flags "Modal Dissonance" — moments where verbal positivity contradicts high vocal tension or negative facial expressions.
- **🤖 Multimodal RAG (Chat)**: A deep-context conversational agent that answers complex queries about the call using fused transcript and slide data.
- **📉 Prediction & Confidence**: Bayesian-driven stock movement predictions with 95% bootstrap confidence intervals.
- **🏛️ SEC Compliance Audit**: Automated detection of safe harbor violations and guidance hedging.
- **📊 Portfolio Aggregator**: Cross-asset comparison dashboard for tracking sentiment performance across global sectors.

---

## 🏗️ System Architecture

FinaceAI uses a high-concurrency, asynchronous worker architecture powered by **FastAPI**, **Celery**, **Redis**, and **PostgreSQL**.

```mermaid
graph TD
    A[Earnings Video + Slide PDF] --> B[FastAPI API]
    B --> C[Redis Queue]
    C --> D[Celery Worker Cluster]
    
    subgraph "Modality Extraction"
        D --> D1[Audio: Pitch/Tension]
        D --> D2[Video: Facial Emotion]
        D --> D3[Text: Whisper Transcript]
        D --> D4[Slides: Gemini Vision]
    end
    
    subgraph "Reasoning Engine"
        D1 & D2 & D3 & D4 --> E[Fusion: Temporal Alignment]
        E --> F[Anomaly Detector]
        F --> G[Fact Checker]
        G --> H[Prediction Engine]
    end
    
    H --> I[PostgreSQL Database]
    I --> J[Streamlit Forensic Terminal]
```

---

## 🛠️ Tech Stack

- **Core**: Python 3.10+, FastAPI, SQLAlchemy.
- **AI/ML**: Google Gemini 2.5 Flash (Vision & Reasoning), OpenAI Whisper (Audio), DeepFace (Emotion), Pyannote.audio (Diarization).
- **Data**: Pandas, NumPy, Scikit-Learn.
- **Orchestration**: Docker, Celery, Redis.
- **Database**: PostgreSQL (Historical Analysis & persistence).
- **UI/UX**: Streamlit, Plotly, ReportLab (PDF Reporting).

---

## 🕹️ Getting Started

### 1. Prerequisites
Ensure you have **Docker** and **Docker Compose** installed.

### 2. Environment Setup
Create a `.env` file in the root directory:
```env
GEMINI_API_KEY=your_gemini_key
DATABASE_URL=postgresql://admin:password@db:5432/finaceai
REDIS_URL=redis://redis:6379/0
```

### 3. Launch the Engine
Run the entire ecosystem with a single command:
```bash
docker compose up --build
```
Once initialized, access the **Forensic Terminal** at `http://localhost:8501`.

---

## 📈 Future Roadmap (Phase 6)

- **Vision 2.0**: Full Gemini 2.0 Pro Vision integration for chart-data extraction.
- **Global Intelligence**: Real-time translation and localized sentiment for international markets.
- **Supply Chain Propagation**: Graph-based risk tracking from OEMs to suppliers.
- **Portfolio Stress-Testing**: Simulation of multimodal signal impact on quant portfolios.

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---
**FINACE_AI // KERNEL v5.0.0 // INSTITUTIONAL_ALPHA**
