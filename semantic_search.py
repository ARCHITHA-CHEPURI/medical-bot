import os
import argparse
import rag_engine

def perform_search(vectorstore, query, k=4):
    print(f"\nPerforming semantic search for: '{query}' (top-{k})")
    
    # Use FAISS directly for score-based retrieval
    results = vectorstore.similarity_search_with_score(query, k=k)
    
    print("\n" + "="*50)
    print(f"{'#':<3} | {'Score':<8} | {'Source':<30} | {'Snippet'}")
    print("-" * 100)
    
    for i, (doc, score) in enumerate(results):
        source = os.path.basename(doc.metadata.get("source", "Unknown"))
        page = doc.metadata.get("page", "Unknown")
        snippet = doc.page_content.strip().replace("\n", " ")[:60] + "..."
        
        print(f"{i+1:<3} | {score:<8.4f} | {f'{source} (p{page})':<30} | {snippet}")
    
    print("="*50 + "\n")
    return results

def main():
    parser = argparse.ArgumentParser(description="Perform top-k semantic search on the medical vector store.")
    parser.add_argument("query", type=str, nargs="?", help="The search query (optional, will prompt if not provided)")
    parser.add_argument("-k", type=int, default=4, help="Number of results to return (default: 4)")
    
    args = parser.parse_args()
    
    # Load vectorstore and embeddings consistently with the main system
    # We only need the vectorstore for this tool
    vectorstore, _ = rag_engine.load_system()
    if not vectorstore:
        return
        
    query = args.query
    if not query:
        query = input("Enter your search query: ")
        
    if query.strip():
        perform_search(vectorstore, query, k=args.k)
    else:
        print("Empty query provided. Exiting.")

if __name__ == "__main__":
    main()
