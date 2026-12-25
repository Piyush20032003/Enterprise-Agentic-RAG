
import time

from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

from app.core.config import get_settings


# Load application settings
settings = get_settings()


_embeddings = None
_vectorstore = None


# Hugging Face embedding model
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# Embedding dimensions
EMBEDDING_DIMENSIONS = {
    "sentence-transformers/all-minilm-l6-v2": 384,
    "all-minilm-l6-v2": 384,
}


# --------------------------------------------------
# 1. GET EMBEDDING DIMENSION
# --------------------------------------------------

def get_embedding_dimension(model_name: str | None = None) -> int:

    name = (
        model_name or DEFAULT_EMBEDDING_MODEL
    ).strip().lower()

    if name in EMBEDDING_DIMENSIONS:
        return EMBEDDING_DIMENSIONS[name]

    raise ValueError(
        f"Unsupported embedding model: {name}. "
        "Add its dimension to EMBEDDING_DIMENSIONS."
    )


# --------------------------------------------------
# 2. INITIALIZE HUGGING FACE EMBEDDINGS
# --------------------------------------------------

def get_embeddings():

    global _embeddings

    if _embeddings is None:

        _embeddings = HuggingFaceEmbeddings(

            model_name=DEFAULT_EMBEDDING_MODEL,

            model_kwargs={
                "device": "cpu"
            },

            encode_kwargs={
                "normalize_embeddings": True,
                "batch_size": 32
            }
        )

    return _embeddings


# --------------------------------------------------
# 3. INITIALIZE PINECONE CLIENT
# --------------------------------------------------

def get_pinecone_client():

    if not settings.pinecone_api_key:
        raise RuntimeError(
            "PINECONE_API_KEY is missing from environment variables."
        )

    pc = Pinecone(
        api_key=settings.pinecone_api_key
    )

    return pc


# --------------------------------------------------
# 4. CREATE OR VALIDATE PINECONE INDEX
# --------------------------------------------------

def ensure_index():

    pc = get_pinecone_client()

    index_name = settings.pinecone_index_name

    desired_dimension = get_embedding_dimension()

    # Get existing indexes
    existing_indexes = [
        index["name"]
        for index in pc.list_indexes()
    ]

    # Check whether index exists
    if index_name in existing_indexes:

        index_info = pc.describe_index(index_name)

        current_dimension = getattr(
            index_info,
            "dimension",
            None
        )

        # Validate dimensions
        if current_dimension != desired_dimension:

            raise ValueError(
                f"Pinecone index dimension mismatch! "
                f"Existing: {current_dimension}, "
                f"Required: {desired_dimension}. "
                f"Please create a new Pinecone index "
                f"with {desired_dimension} dimensions."
            )

    else:

        # Create new index
        pc.create_index(

            name=index_name,

            dimension=desired_dimension,

            metric="cosine",

            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

        # Wait until index is ready
        while True:

            index_status = pc.describe_index(
                index_name
            )

            if index_status.status["ready"]:
                break

            time.sleep(1)

    return pc.Index(index_name)


# --------------------------------------------------
# 5. INITIALIZE PINECONE VECTOR STORE
# --------------------------------------------------

def get_vectorstore():

    global _vectorstore

    if _vectorstore is None:

        # Initialize Pinecone index
        index = ensure_index()

        # Initialize Hugging Face embeddings
        embeddings = get_embeddings()

        # Connect Pinecone with Hugging Face
        _vectorstore = PineconeVectorStore(

            index=index,

            embedding=embeddings,

            namespace=settings.pinecone_namespace
        )

    return _vectorstore


# --------------------------------------------------
# 6. GET RETRIEVER
# --------------------------------------------------

def get_retriever():

    vectorstore = get_vectorstore()

    retriever = vectorstore.as_retriever(

        search_kwargs={
            "k": settings.top_k
        }
    )

    return retriever


# --------------------------------------------------
# 7. ADD DOCUMENTS TO PINECONE
# --------------------------------------------------

def add_documents(chunks):

    if not chunks:
        raise ValueError(
            "No document chunks provided."
        )

    vectorstore = get_vectorstore()

    ids = vectorstore.add_documents(
        documents=chunks
    )

    return ids


# --------------------------------------------------
# 8. SIMILARITY SEARCH
# --------------------------------------------------

def similarity_search(query: str, k: int | None = None):

    vectorstore = get_vectorstore()

    results = vectorstore.similarity_search(

        query=query,

        k=k or settings.top_k
    )

    return results


# --------------------------------------------------
# 9. SIMILARITY SEARCH WITH SCORES
# --------------------------------------------------

def similarity_search_with_score(
    query: str,
    k: int | None = None
):

    vectorstore = get_vectorstore()

    results = vectorstore.similarity_search_with_score(

        query=query,

        k=k or settings.top_k
    )

    return results


# --------------------------------------------------
# 10. DELETE DOCUMENTS
# --------------------------------------------------

def delete_documents(ids: list[str]):

    if not ids:
        raise ValueError(
            "No document IDs provided."
        )

    vectorstore = get_vectorstore()

    vectorstore.delete(ids=ids)


# --------------------------------------------------
# 11. DELETE NAMESPACE
# --------------------------------------------------

def clear_namespace():

    index = ensure_index()

    index.delete(delete_all=True, namespace=settings.pinecone_namespace)

    print(
        f"Namespace '{settings.pinecone_namespace}' cleared successfully."
    )
