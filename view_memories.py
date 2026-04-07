import asyncio
import sys
from mem.vectordb import fetch_all_user_records, client, COLLECTION_NAME

async def view_all_memories(user_id=None):
    if user_id is None:
        # If no user_id, we need to get all data. 
        # ChromaDB direct access for inspection:
        collection = client.get_collection(name=COLLECTION_NAME)
        results = collection.get(include=["metadatas", "documents"])
        
        if not results["ids"]:
            print("No memories found in the database.")
            return

        print(f"\n--- Total Memories in Database: {len(results['ids'])} ---")
        for i in range(len(results["ids"])):
            print(f"\nID: {results['ids'][i]}")
            print(f"User: {results['metadatas'][i].get('user_id')}")
            print(f"Memory: {results['documents'][i]}")
            print(f"Categories: {results['metadatas'][i].get('categories')}")
            print(f"Date: {results['metadatas'][i].get('date')}")
            print("-" * 30)
    else:
        print(f"\n--- Memories for User {user_id} ---")
        memories = await fetch_all_user_records(user_id)
        if not memories:
            print(f"No memories found for user {user_id}.")
            return
            
        for m in memories:
            print(f"\nID: {m.point_id}")
            print(f"Memory: {m.memory_text}")
            print(f"Categories: {m.categories}")
            print(f"Date: {m.date}")
            print("-" * 30)

if __name__ == "__main__":
    target_user = None
    if len(sys.argv) > 1:
        try:
            target_user = int(sys.argv[1])
        except ValueError:
            print("Please provide a valid integer for user_id")
            sys.exit(1)
            
    asyncio.run(view_all_memories(target_user))
