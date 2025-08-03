from langchain.document_loaders import UnstructuredURLLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from app.core.config import CHUNK_SIZE, CHUNK_OVERLAP

def load_and_chunk(url: str):
    loader = UnstructuredURLLoader(urls=[url])
    documents = loader.load()
    print(f"📄 Loaded {len(documents)} documents")

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(documents)
    print(f"🧩 Split into {len(chunks)} chunks")

    return chunks
