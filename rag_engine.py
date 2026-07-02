import os
import json
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
try:
    from langchain_ollama import OllamaLLM as Ollama
except ImportError:
    from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate

# Configuration
VECTOR_DB_DIR = "vectorstore.faiss"
OLLAMA_MODEL = "llama3.2:1b"

def load_system():
    """Initializes the FAISS vector store and Ollama LLM."""
    if not os.path.exists(VECTOR_DB_DIR):
        print(f"Error: {VECTOR_DB_DIR} not found. Please run ingest.py first.")
        return None, None
        
    print("Initializing embedding model...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    print("Loading FAISS vector store...")
    vectorstore = FAISS.load_local(VECTOR_DB_DIR, embeddings, allow_dangerous_deserialization=True)
    
    print(f"Connecting to Ollama (model: {OLLAMA_MODEL})...")
    # Slightly increased temperature for better synthesis in the 1B model
    llm = Ollama(model=OLLAMA_MODEL, temperature=0.2)
    
    return vectorstore, llm

def ask_question(vectorstore, llm, question):
    """
    Performs retrieval, generates an answer with the LLM, 
    and returns the answer along with retrieval and confidence metrics.
    """
    print("\n--- Retrieving context ---")
    
    # Retrieve top 6 chunks for better context coverage on broad questions
    docs_with_scores = vectorstore.similarity_search_with_score(question, k=6)
    
    if not docs_with_scores:
        return "No relevant context found in the documents.", {}, []
        
    # Prepare context string, citations, and calculate similarity metrics
    context_text = ""
    citations = []
    total_score = 0
    
    for i, (doc, score) in enumerate(docs_with_scores):
        context_text += f"\n[Document {i+1}]:\n{doc.page_content}\n"
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")
        citations.append(f"Source: {os.path.basename(source)}, Page: {page}")
        total_score += score
        
    avg_distance = total_score / len(docs_with_scores)
    # Heuristic: Convert L2 distance to a "Retrieval Precision" percentage
    retrieval_precision = max(0, min(100, int((1.0 - avg_distance / 2.0) * 100)))

    # Strict Prompting with Metrics requirement
    prompt_template = """
    You are a medical assistant. Use the provided context to answer the user question.
    
    INSTRUCTIONS:
    1. Look for any information in the context related to the question.
    2. Give a helpful answer based on those details. 
    3. If the context has NO relevant info at all, tell the user you can only answer from the provided docs.
    4. Do not make up facts.
    
    Format your response as:
    [Your detailed answer here]
    
    ###METADATA###
    {{"confidence_score": 90, "is_accurate": true, "reasoning": "Explain why based on context"}}
    
    CONTEXT:
    {context}
    
    USER QUESTION: {question}
    
    ANSWER:
    """
    
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=prompt_template
    )
    
    formatted_prompt = prompt.format(context=context_text, question=question)
    
    print("\n--- Generating Answer ---")
    raw_response = llm.invoke(formatted_prompt).strip()
    
    # Very Robust Parsing
    answer = ""
    metadata = {"confidence_score": 0, "is_accurate": False, "reasoning": "Unknown error"}

    if "###METADATA###" in raw_response:
        parts = raw_response.split("###METADATA###", 1)
        # Check text BEFORE the marker
        answer_before = parts[0].strip()
        metadata_str = parts[1].strip()
        
        # Hunt for JSON anywhere in the metadata string
        import re
        json_match = re.search(r'\{.*\}', metadata_str, re.DOTALL)
        
        if json_match:
            try:
                metadata = json.loads(json_match.group())
            except:
                metadata["reasoning"] = "JSON error"
            
            # Answer might be before JSON or after it in the second part
            text_around_json = (metadata_str[:json_match.start()] + " " + metadata_str[json_match.end():]).strip()
            
            if answer_before:
                answer = answer_before
            else:
                # If no text before marker, use the text found around the JSON
                answer = text_around_json
        else:
            # No JSON found, but marker exists
            answer = answer_before if answer_before else metadata_str
            metadata["reasoning"] = "No JSON found in metadata"
    
    # If no metadata marker at all, the whole thing is the answer
    if not answer and not "###METADATA###" in raw_response:
        answer = raw_response
        metadata["reasoning"] = "No marker found, interpreted whole text"

    # Cleanup: If answer is just a JSON string, clear it
    if answer.startswith('{') and answer.endswith('}'):
        answer = ""

    # Final logic for synthesis/helpful fallback
    if len(answer) < 10:
        if metadata.get("is_accurate") is False:
            answer = "The provided documents do not contain specific information to fully answer this request."
        else:
            answer = "I searched the documents but couldn't synthesize a clear answer. Please try rephrasing."

    # Add calculated retrieval precision to metadata
    metadata['retrieval_precision'] = retrieval_precision
    
    return answer, metadata, list(set(citations))
