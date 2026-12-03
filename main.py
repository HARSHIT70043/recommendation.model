import json
import os
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from openai import OpenAI
from qdrant_client import QdrantClient, models

from model_catalog_50 import CATALOG

# ---------- config ----------
load_dotenv(Path(__file__).resolve().parent / ".env", override=True)

API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise SystemExit("No API key found. Put GEMINI_API_KEY=... in the .env file.")

COLLECTION = "model_catalog_50"
EMBEDDING_MODEL = "gemini-embedding-2-preview"   # same model for storing and searching
CHAT_MODEL = "gemini-3.8-flash"                  # single model, no retries / fallbacks
QDRANT_URL = "http://localhost:6333"
TOP_K = 3                                     

SYSTEM_PROMPT = """
You are an AI model recommendation assistant.

You will receive:
1. The user's request.
2. The top 10 candidate models retrieved from Qdrant.

Rules:
- Recommend ONLY models that appear in the candidate list. Never use any other model.
- Copy provider, name, and model_id exactly from the candidate list.
- Do not invent capabilities, versions, prices, or availability.
- If none of the candidates fit, set "recommendation" to null and explain why.
- Do not answer the user's underlying task; only recommend a model.
- "alternatives" must also come only from the candidate list.

Return valid JSON only:
{
  "recommendation": {"provider": "", "name": "", "model_id": "", "reason": ""},
  "alternatives": [{"provider": "", "name": "", "model_id": ""}],
  "needs_clarification": false,
  "clarification_question": null
}
"""


# ---------- catalog + Qdrant ----------
def dedupe(catalog):
    """Keep one entry per provider:model_id (the last one wins)."""
    unique = {}
    for item in catalog:
        unique[(item["provider"], item["model_id"])] = item
    return list(unique.values())


def build_vector_store(catalog):
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=API_KEY,
    )
    client = QdrantClient(url=QDRANT_URL, check_compatibility=False)

    if not client.collection_exists(COLLECTION):
        size = len(embeddings.embed_query("model catalog setup"))
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
        )

    store = QdrantVectorStore(client=client, collection_name=COLLECTION, embedding=embeddings)

    docs, ids = [], []
    for item in catalog:
        docs.append(
            Document(
                page_content=(
                    f"Model: {item['name']}. Provider: {item['provider']}. "
                    f"Description: {item['description']}"
                ),
                metadata={
                    "provider": item["provider"],
                    "name": item["name"],
                    "model_id": item["model_id"],
                    "active": item["active"],
                    "description": item["description"],   # so the LLM can judge fit
                },
            )
        )
        ids.append(str(uuid5(NAMESPACE_URL, f"{item['provider']}:{item['model_id']}")))

    store.add_documents(documents=docs, ids=ids)   # upsert: safe to run every time
    print(f"Synced {len(docs)} models to Qdrant.")
    return store


def search(store, query, k=TOP_K):
    return store.similarity_search_with_score(
        query=query,
        k=k,
        filter=models.Filter(
            must=[models.FieldCondition(key="metadata.active", match=models.MatchValue(value=True))]
        ),
    )


# ---------- LLM recommendation ----------
def recommend(query, results):
    """Ask the LLM to pick from the top-10 Qdrant matches only. One call, no retries."""
    llm = OpenAI(
        api_key=API_KEY,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )

    candidates = [{**doc.metadata, "similarity": round(score, 3)} for doc, score in results]
    user_message = (
        f"User request:\n{query}\n\n"
        f"Top {len(candidates)} candidate models:\n{json.dumps(candidates, indent=2)}"
    )

    try:
        response = llm.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            response_format={"type": "json_object"},
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        print(f"\nLLM step failed ({type(e).__name__}: {e}). Showing Qdrant matches only.")
        return None


# ---------- main ----------
def main():
    catalog = dedupe(CATALOG)
    store = build_vector_store(catalog)

    query = input("Similarity Search for your fucking Question  with recommended model to it💀 ").strip()
    results = search(store, query)

    print(f"\nTop {len(results)} Qdrant matches:")
    for doc, score in results:
        print(f"  {score:.3f}  {doc.metadata['provider']} - {doc.metadata['model_id']}")

    answer = recommend(query, results)
    if answer:
        print("\nRecommendation:")
        print(json.dumps(answer, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()