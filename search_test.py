
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
import time

# 1. Load our local embedding model
model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5",
    device="cpu",
    local_files_only=True,
    model_kwargs={"use_safetensors": True}
)

# 2. Connect to our existing vector database
client = QdrantClient(path="./qdrant_storage")

# 3. Ask the user for a search query
query = input("Enter your search question: ")

# 4. Start measuring search latency
start_time = time.perf_counter()

# 5. Convert the question into an embedding
query_embedding = model.encode(
    "Represent this sentence for searching relevant passages: " + query,
    normalize_embeddings=True
)

# 6. Search Qdrant for the top 3 relevant documents
results = client.query_points(
    collection_name="enterprise_documents",
    query=query_embedding.tolist(),
    limit=3,
    with_payload=True
).points

# 7. Calculate search latency
end_time = time.perf_counter()
latency_ms = (end_time - start_time) * 1000

# 8. Display the search results
print("\n--- Search Results ---\n")

for rank, result in enumerate(results, start=1):
    print(f"Rank: {rank}")
    print(f"Similarity score: {result.score:.4f}")
    print(f"Department: {result.payload['department']}")
    print(f"Document: {result.payload['text']}")
    print("-" * 50)

print(f"\nSearch latency: {latency_ms:.2f} ms")

# 9. Close the database connection
client.close()
