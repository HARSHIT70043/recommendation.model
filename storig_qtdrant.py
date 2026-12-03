import sys
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models


# Make the outputs folder importable.
PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR / "outputs"))

from model_catalog_50 import CATALOG


COLLECTION = "model_catalog_50"


def main():
    # Reads GOOGLE_API_KEY or GEMINI_API_KEY from your environment.
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2-preview"
    )

    # Connect to your already running Qdrant container.
    client = QdrantClient(url="http://localhost:6333")

    # Create the collection if needed, using the embedding's vector size.
    if not client.collection_exists(COLLECTION):
        vector_size = len(embeddings.embed_query("model catalog setup"))

        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION,
        embedding=embeddings,
    )

    # Store the catalog once. Stable IDs let you upsert the same entries later.
    stored_count = client.count(
        collection_name=COLLECTION,
        exact=True,
    ).count

    if stored_count == 0:
        documents = [
            Document(
                page_content=(
                    f"Model: {item['name']}. "
                    f"Provider: {item['provider']}. "
                    f"Model ID: {item['model_id']}. "
                    f"Description: {item['description']}"
                ),
                metadata={
                    "provider": item["provider"],
                    "model_id": item["model_id"],
                    "active": item["active"],
                },
            )
            for item in CATALOG
        ]

        ids = [
            str(uuid5(NAMESPACE_URL, f"{item['provider']}:{item['model_id']}"))
            for item in CATALOG
        ]

        vector_store.add_documents(documents=documents, ids=ids)
        print(f"Stored {len(documents)} catalog records in Qdrant.")
    else:
        print(f"Qdrant already has {stored_count} records; skipped storing.")

    # Similarity search: LangChain embeds this query and searches Qdrant.
    query = input("What do you need a model for? ").strip()

    results = vector_store.similarity_search_with_score(
        query=query,
        k=3,
        filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.active",
                    match=models.MatchValue(value=True),
                )
            ]
        ),
    )

    print("\nRecommended models:")
    for document, score in results:
        print(
            f"\n{document.metadata['provider']} — "
            f"{document.metadata['model_id']} "
            f"(similarity score: {score:.3f})"
        )
        print(document.page_content)


if __name__ == "__main__":
    main()