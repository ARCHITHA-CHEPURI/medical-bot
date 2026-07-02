import os
import rag_engine

def display_response(answer, metadata, citations):
    """Formats and displays the answer and its metrics in the terminal."""
    print("\n================ ASSISTANT ================")
    print(answer)
    print("\n---------------- METRICS ----------------")
    print(f"  - Retrieval Precision (Similarity): {metadata.get('retrieval_precision', 'N/A')}%")
    print(f"  - LLM Self-Confidence Score: {metadata.get('confidence_score', 'N/A')}%")
    print(f"  - Full Answer Found: {'Yes' if metadata.get('is_accurate') == True else 'No/Partial'}")
    print(f"  - LLM Reasoning: {metadata.get('reasoning', 'N/A')}")
    print("\n[Citations Used]:")
    for citation in citations:
        print(f"  - {citation}")
    print("===========================================\n")

def main():
    # Load the vector store and LLM from the rag_engine module
    vectorstore, llm = rag_engine.load_system()
    if not vectorstore or not llm:
        return
        
    print("\nMedical RAG System Ready!")
    print("Type 'quit' or 'exit' to stop.")
    
    while True:
        question = input("\nUser: ")
        if question.lower() in ["quit", "exit"]:
            break
            
        if not question.strip():
            continue
            
        # Call the standalone RAG engine
        answer, metadata, citations = rag_engine.ask_question(vectorstore, llm, question)
        
        # Display the formatted response
        display_response(answer, metadata, citations)

if __name__ == "__main__":
    main()
