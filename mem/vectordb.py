from datetime import datetime
from typing import Optional
from uuid import uuid4
from pydantic import BaseModel
import chromadb
from chromadb.config import Settings
import asyncio
import os

# Using PersistentClient for local storage
CHROMA_PATH = "./chroma_db"
client = chromadb.PersistentClient(path=CHROMA_PATH)
COLLECTION_NAME = "memories"


class EmbeddedMemory(BaseModel):
    user_id: int
    memory_text: str
    categories: list[str]
    date: str
    embedding: list[float]


class RetrievedMemory(BaseModel):
    point_id: str
    user_id: int
    memory_text: str
    categories: list[str]
    date: str
    score: float


async def create_memory_collection():
    await asyncio.to_thread(
        client.get_or_create_collection,
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )
    print("Collection prepared")


async def insert_memories(memories: list[EmbeddedMemory]):
    collection = await asyncio.to_thread(client.get_collection, name=COLLECTION_NAME)
    
    ids = [uuid4().hex for _ in memories]
    embeddings = [m.embedding for m in memories]
    metadatas = [
        {
            "user_id": m.user_id,
            "categories": m.categories,
            "memory_text": m.memory_text,
            "date": m.date,
        }
        for m in memories
    ]
    documents = [m.memory_text for m in memories]
    
    await asyncio.to_thread(
        collection.add,
        ids=ids,
        embeddings=embeddings,
        metadatas=metadatas,
        documents=documents
    )


async def search_memories(
    search_vector: list[float],
    user_id: int,
    categories: Optional[list[str]] = None,
):
    collection = await asyncio.to_thread(client.get_collection, name=COLLECTION_NAME)
    
    where = {"user_id": user_id}
    
    if categories and len(categories) > 0:
        if len(categories) == 1:
            category_filter = {"categories": {"$contains": categories[0]}}
        else:
            category_filter = {"$or": [{"categories": {"$contains": cat}} for cat in categories]}
        
        where = {"$and": [where, category_filter]}

    # ChromaDB query is a blocking call
    results = await asyncio.to_thread(
        collection.query,
        query_embeddings=[search_vector],
        n_results=2,
        where=where,
        include=["metadatas", "distances", "documents"]
    )
    
    retrieved_memories = []
    if results["ids"] and len(results["ids"][0]) > 0:
        for i in range(len(results["ids"][0])):
            # ChromaDB distance is 1 - cosine similarity for 'cosine' space (most implementations)
            # We want score where 1.0 is perfect match.
            score = 1.0 - results["distances"][0][i]
            
            metadata = results["metadatas"][0][i]
            retrieved_memories.append(RetrievedMemory(
                point_id=results["ids"][0][i],
                user_id=metadata["user_id"],
                memory_text=metadata["memory_text"],
                categories=metadata["categories"] if isinstance(metadata["categories"], list) else [],
                date=metadata["date"],
                score=score
            ))
            
    return retrieved_memories


async def delete_user_records(user_id):
    collection = await asyncio.to_thread(client.get_collection, name=COLLECTION_NAME)
    await asyncio.to_thread(collection.delete, where={"user_id": user_id})


async def delete_records(point_ids):
    collection = await asyncio.to_thread(client.get_collection, name=COLLECTION_NAME)
    await asyncio.to_thread(collection.delete, ids=point_ids)


async def fetch_all_user_records(user_id):
    collection = await asyncio.to_thread(client.get_collection, name=COLLECTION_NAME)
    results = await asyncio.to_thread(collection.get, where={"user_id": user_id}, include=["metadatas"])
    
    retrieved_memories = []
    for i in range(len(results["ids"])):
        metadata = results["metadatas"][i]
        retrieved_memories.append(RetrievedMemory(
            point_id=results["ids"][i],
            user_id=metadata["user_id"],
            memory_text=metadata["memory_text"],
            categories=metadata["categories"] if isinstance(metadata["categories"], list) else [],
            date=metadata["date"],
            score=1.0
        ))
    return retrieved_memories


async def get_all_categories(user_id):
    collection = await asyncio.to_thread(client.get_collection, name=COLLECTION_NAME)
    results = await asyncio.to_thread(collection.get, where={"user_id": user_id}, include=["metadatas"])
    
    unique_categories = set()
    for metadata in results["metadatas"]:
        cats = metadata.get("categories", [])
        if isinstance(cats, list):
            for cat in cats:
                unique_categories.add(cat)
        elif isinstance(cats, str):
            unique_categories.add(cats)
            
    return list(unique_categories)


def stringify_retrieved_point(retrieved_memory: RetrievedMemory):
    return f"""{retrieved_memory.memory_text} (Categories: {retrieved_memory.categories}) Relevance: {retrieved_memory.score:.2f}"""


if __name__ == "__main__":
    asyncio.run(create_memory_collection())
