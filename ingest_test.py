
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models

# 1. Load our local embedding model
model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5",
    device="cpu",
    local_files_only=True,
    model_kwargs={"use_safetensors": True}
)

# 2. Connect to our local vector database
client = QdrantClient(path="./qdrant_storage")

# 3. Prepare sample enterprise documents
documents = [
    {
        "id": 1,
        "department": "HR",
        "text": "Employees receive 20 days of annual leave per year."
    },
    {
        "id": 2,
        "department": "IT",
        "text": "Employees must use multi-factor authentication."
    },
    {
        "id": 3,
        "department": "Finance",
        "text": "Expense claims must be submitted within 30 days."
    },
    {
        "id": 4,
        "department": "IT",
        "text": "Employees can reset passwords through the IT helpdesk."
    },
    {
        "id": 5,
        "department": "HR",
        "text": "New employees must complete mandatory onboarding training."
    }
]

# 4. Generate embeddings
texts = [doc["text"] for doc in documents]

embeddings = model.encode(
    texts,
    normalize_embeddings=True
)

# 5. Prepare vector database records
points = [
    models.PointStruct(
        id=doc["id"],
        vector=embedding.tolist(),
        payload={
            "text": doc["text"],
            "department": doc["department"]
        }
    )
    for doc, embedding in zip(documents, embeddings)
]

# 6. Insert documents into Qdrant
client.upsert(
    collection_name="enterprise_documents",
    points=points
)

# 7. Verify stored documents
count = client.count(
    collection_name="enterprise_documents",
    exact=True
).count

print("Documents processed:", len(documents))
print("Embedding shape:", embeddings.shape)
print("Documents stored in Qdrant:", count)

# 8. Close the database connection
client.close()
