"""
embeddings.py — Inicialização de Embeddings e Vector Store.

Responsável por:
- Carregar o modelo de embeddings local (HuggingFace)
- Realizar chunking dos documentos da base de conhecimento
- Criar e popular o ChromaDB em memória
- Fornecer o retriever configurado para o pipeline RAG
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

import config
from knowledge_base import get_all_documents_for_indexing


class LocalEmbeddings(Embeddings):
    """
    Wrapper para embeddings locais usando sentence-transformers.

    Carrega o modelo HuggingFace localmente, sem necessidade de
    API keys externas. Ideal para prototipagem.
    """

    def __init__(self, model_name: str = config.EMBEDDING_MODEL_NAME) -> None:
        """Inicializa o modelo de embeddings local."""
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self._model_name = model_name

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Gera embeddings para uma lista de documentos."""
        embeddings = self._model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        """Gera embedding para uma única query."""
        embedding = self._model.encode([text], show_progress_bar=False)
        return embedding[0].tolist()


def _create_documents() -> list[Document]:
    """
    Converte os dados da base de conhecimento em objetos Document
    do LangChain, aplicando chunking com RecursiveCharacterTextSplitter.

    Returns:
        Lista de Documents prontos para indexação.
    """
    raw_docs = get_all_documents_for_indexing()

    # Cria objetos Document com metadados
    langchain_docs: list[Document] = []
    for doc_data in raw_docs:
        content = doc_data.pop("content")
        metadata = {k: v for k, v in doc_data.items()}
        langchain_docs.append(Document(page_content=content, metadata=metadata))

    # Aplica chunking apenas nos documentos longos (apólices)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", ", ", " ", ""],
    )

    chunked_docs: list[Document] = []
    for doc in langchain_docs:
        if len(doc.page_content) > config.CHUNK_SIZE:
            # Documentos longos são divididos em chunks
            chunks = text_splitter.split_documents([doc])
            chunked_docs.extend(chunks)
        else:
            # FAQs e docs curtos ficam inteiros
            chunked_docs.append(doc)

    return chunked_docs


def build_vector_store() -> Chroma:
    """
    Constrói o vector store ChromaDB em memória com todos os
    documentos da base de conhecimento.

    Returns:
        Instância do Chroma populada e pronta para buscas.
    """
    print("📚 Carregando base de conhecimento...")
    documents = _create_documents()

    print(f"🔢 {len(documents)} chunks preparados para indexação.")
    print(f"🧠 Carregando modelo de embeddings '{config.EMBEDDING_MODEL_NAME}'...")

    embeddings_model = LocalEmbeddings()

    print("💾 Indexando documentos no ChromaDB (em memória)...")
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings_model,
        collection_name="insurance_knowledge_base",
    )

    doc_count = vector_store._collection.count()
    print(f"✅ Vector store pronto! {doc_count} documentos indexados.\n")

    return vector_store
