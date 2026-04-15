# 🧾 AI Invoice Extractor (Gemini 2.5 Flash)

An intelligent, lightning-fast, and 100% reliable tool for extracting structured data from invoices and receipts. Powered by Google's **Gemini 2.5 Flash** vision model and **Native Structured Outputs (Pydantic)**, this project maps the visual layout of messy PDFs and images directly into a strict JSON schema in a single pass.

It includes both a sleek **Web Interface (FastAPI)** and a high-volume **Command Line Interface (CLI)** for batch processing.

## ✨ Features
* **100% Reliable JSON:** Uses Pydantic data models and Gemini's native `response_schema` to guarantee output structure and data types (no more Regex parsing or hallucinated keys).
* **Single-Stage Extraction:** Reads tabular data (like line items) directly from the image without destroying the visual layout first, resulting in maximum accuracy.
* **Multi-Format Support:** Processes `.pdf`, `.jpg`, `.jpeg`, `.png`, `.webp`, and `.tiff` files.
* **Dual Interfaces:** * A responsive, interactive Web UI for visual inspection and manual uploads.
  * A powerful CLI script for processing entire folders of invoices unattended.
* **Bulletproof Free-Tier Handling:** Built-in exponential backoff and auto-retry logic to gracefully handle Google API rate limits (`429`) and server-busy (`503`) errors.

## 🚀 Prerequisites
* Python 3.9+
* A free Google Gemini API Key (Get one at [Google AI Studio](https://aistudio.google.com/))

## 🛠️ Installation

1. Clone the repository:
   ```bash
   git clone [https://github.com/yourusername/invoice-extractor.git](https://github.com/yourusername/invoice-extractor.git)
   cd invoice-extractor