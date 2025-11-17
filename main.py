import os
import argparse
import logging
from typing import Optional

# LangChain imports
from langchain.document_loaders import TextLoader
from langchain.text_splitters import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.llms import Ollama
from langchain.chains import RetrievalQA

# Basic logging
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(LOG_DIR, "ambedkar_rag.log"),
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
console.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logging.getLogger().addHandler(console)
logger = logging.getLogger(__name__)

# Constants
SPEECH_FILE = "speech.txt"
CHROMA_DIR = "chroma_db"  # local persistent folder for Chroma


def build_vector_store(
    speech_path: str = SPEECH_FILE,
    chroma_dir: str = CHROMA_DIR,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    persist: bool = True,
):
    """
    Load speech.txt, split into chunks, create embeddings and store into Chroma.
    """
    logger.info("Building vector store from %s", speech_path)

    if not os.path.exists(speech_path):
        logger.error("Speech file not found: %s", speech_path)
        raise FileNotFoundError(f"{speech_path} not found")

    # 1) Load documents
    loader = TextLoader(speech_path, encoding="utf-8")
    docs = loader.load()
    logger.info("Loaded %d documents", len(docs))

    # 2) Split into chunks
    splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)
    logger.info("Split into %d chunks (chunk_size=%d, overlap=%d)", len(chunks), chunk_size, chunk_overlap)

    # 3) Create embeddings
    # Uses sentence-transformers/all-MiniLM-L6-v2 locally
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    logger.info("HuggingFaceEmbeddings loaded (all-MiniLM-L6-v2)")

    # 4) Create/restore Chroma DB
    vectordb = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=chroma_dir)
    if persist:
        vectordb.persist()
        logger.info("Chroma DB persisted to %s", chroma_dir)
    else:
        logger.info("Chroma DB created in-memory (not persisted)")

    return vectordb


def load_vector_store(chroma_dir: str = CHROMA_DIR, embedding_model: Optional[str] = None):
    """
    Load an existing Chroma DB. If not present, raise an exception.
    """
    if not os.path.exists(chroma_dir):
        logger.error("Chroma directory %s does not exist. Run with --build to create it.", chroma_dir)
        raise FileNotFoundError(f"Chroma directory {chroma_dir} not found. Please run --build first.")
    # Use same embeddings to be consistent
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = Chroma(persist_directory=chroma_dir, embedding_function=embeddings)
    logger.info("Loaded Chroma DB from %s", chroma_dir)
    return vectordb


def get_retrieval_qa(vectordb: Chroma, ollama_base_url: str = "http://localhost:11434", model_name: str = "mistral"):
    """
    Build a RetrievalQA chain using Ollama LLM and the provided vector DB.
    Requires Ollama to be running locally with the model pulled (mistral).
    """
    logger.info("Initializing Ollama LLM (model=%s, base_url=%s)", model_name, ollama_base_url)
    llm = Ollama(model=model_name, base_url=ollama_base_url, verbose=False)
    retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    qa_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever, return_source_documents=True)
    logger.info("RetrievalQA chain built (k=3)")
    return qa_chain


def ask_question(chain: RetrievalQA, question: str):
    """
    Ask a question using the retrieval QA chain.
    Returns dict: {'result': answer_text, 'source_documents': [...]}
    """
    logger.info("Asking question: %s", question)
    try:
        res = chain({"query": question})
        answer = res.get("result") or res.get("answer") or ""
        docs = res.get("source_documents", [])
        logger.info("Answer: %s", answer)
        logger.info("Retrieved %d source documents", len(docs))
        return {"answer": answer, "source_documents": docs}
    except Exception as e:
        logger.exception("Error during query: %s", e)
        raise


def interactive_loop(chain: RetrievalQA):
    """
    Simple REPL for user to ask multiple questions.
    """
    print("\nAmbedkarGPT - Interactive Q&A")
    print("Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            q = input("Question> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break
        if q.lower() in ("exit", "quit", ""):
            print("Goodbye.")
            break
        out = ask_question(chain, q)
        print("\nAnswer:\n", out["answer"])
        print("\nRetrieved sources:")
        for i, d in enumerate(out["source_documents"], 1):
            txt = d.page_content if hasattr(d, "page_content") else str(d)
            print(f"--- Source {i} ---\n{txt[:500]}...\n")
        print("-" * 40)


def parse_args():
    parser = argparse.ArgumentParser(description="AmbedkarGPT - Simple RAG Q&A (LangChain + Chroma + Ollama)")
    parser.add_argument("--build", action="store_true", help="Build (or rebuild) the vector store from speech.txt")
    parser.add_argument("--chroma-dir", type=str, default=CHROMA_DIR, help="Chroma DB folder (default: chroma_db)")
    parser.add_argument("--ask", type=str, help="Ask a single question and exit")
    parser.add_argument("--query", type=str, help="Alias for --ask")
    parser.add_argument("--interactive", action="store_true", help="Start interactive Q&A (REPL)")
    parser.add_argument("--ollama-url", type=str, default="http://localhost:11434", help="Ollama base URL (default http://localhost:11434)")
    parser.add_argument("--model", type=str, default="mistral", help="Ollama model name (default 'mistral')")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Chunk size for text splitter")
    parser.add_argument("--chunk-overlap", type=int, default=200, help="Chunk overlap for text splitter")
    parser.add_argument("--no-persist", action="store_true", help="Don't persist Chroma DB (in-memory)")
    return parser.parse_args()


def main():
    args = parse_args()

    try:
        if args.build:
            # Build vectordb fresh
            vectordb = build_vector_store(
                speech_path=SPEECH_FILE,
                chroma_dir=args.chroma_dir,
                chunk_size=args.chunk_size,
                chunk_overlap=args.chunk_overlap,
                persist=not args.no_persist,
            )
        else:
            vectordb = load_vector_store(chroma_dir=args.chroma_dir)

        # Build RetrievalQA chain
        qa_chain = get_retrieval_qa(vectordb, ollama_base_url=args.ollama_url, model_name=args.model)

        # Single question if provided
        q = args.ask or args.query
        if q:
            out = ask_question(qa_chain, q)
            print("\nAnswer:\n", out["answer"])
            print("\nRetrieved sources:")
            for i, d in enumerate(out["source_documents"], 1):
                txt = d.page_content if hasattr(d, "page_content") else str(d)
                print(f"--- Source {i} ---\n{txt[:500]}...\n")
            return

        # Interactive mode
        if args.interactive or not q:
            interactive_loop(qa_chain)

    except Exception as e:
        logger.exception("Fatal error: %s", e)
        print("Error:", e)


if __name__ == "__main__":
    main()
