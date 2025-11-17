AmbedkarGPT-Intern-Task

Simple command-line Q&A system (RAG) using:
- LangChain
- Chroma (local vector DB)
- HuggingFace embeddings (sentence-transformers/all-MiniLM-L6-v2)
- Ollama (Mistral 7B) as the local LLM

Pre-requisites
1. Python 3.8+
2. Install Ollama and pull mistral:
   ```bash
   # install ollama (Linux/macOS)
   curl -fsSL https://ollama.ai/install.sh | sh

   # pull Mistral 7B locally
   ollama pull mistral
