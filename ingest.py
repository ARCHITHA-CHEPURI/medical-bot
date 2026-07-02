import os
import glob
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Configuration
DATA_DIR = "DATA"
VECTOR_DB_DIR = "vectorstore.faiss"

def ingest_pdfs():
    print(f"Checking for PDFs in {DATA_DIR}...")
    pdf_files = glob.glob(os.path.join(DATA_DIR, "*.pdf"))
    
    if not pdf_files:
        print(f"No PDF files found in {DATA_DIR}.")
        return

    documents = []
    for pdf_file in pdf_files:
        print(f"Loading {pdf_file}...")
        try:
            loader = PyPDFLoader(pdf_file)
            documents.extend(loader.load())
        except Exception as e:
            print(f"Error loading {pdf_file}: {e}")

    if not documents:
        print("No documents were loaded. Exiting.")
        return

    print(f"Total pages loaded: {len(documents)}")

    # Chunking
    print("Chunking documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Total chunks created: {len(chunks)}")

    import json
    
    # Save Ingestion Output
    print("Saving ingestion output to ingestion_output.json...")
    ingestion_data = [{"page_content": chunk.page_content, "metadata": chunk.metadata} for chunk in chunks]
    with open("ingestion_output.json", "w", encoding="utf-8") as f:
        json.dump(ingestion_data, f, indent=4)

    # Embeddings
    print("Initializing embedding model (all-MiniLM-L6-v2)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    print("Computing embeddings for chunks...")
    chunk_texts = [chunk.page_content for chunk in chunks]
    computed_embeddings = embeddings.embed_documents(chunk_texts)
    
    print("Saving embeddings to embeddings.json...")
    embeddings_data = [{"text": text, "embedding": emb} for text, emb in zip(chunk_texts, computed_embeddings)]
    with open("embeddings.json", "w", encoding="utf-8") as f:
        json.dump(embeddings_data, f, indent=4)

    # Entity and Relationship Extraction
    print("Initializing spaCy for Entity and Relationship Extraction...")
    import spacy
    import subprocess
    import json
    
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        print("Downloading spaCy model en_core_web_sm...")
        subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"], check=True)
        nlp = spacy.load("en_core_web_sm")

    all_entities = set()
    all_relationships = []
    
    print("Extracting entities and relationships (this may take a moment)...")
    for i, chunk in enumerate(chunks):
        doc = nlp(chunk.page_content)
        
        # Extract Entities using NER with filtering for medical context
        for ent in doc.ents:
            text = ent.text.strip().replace("\n", " ")
            
            # Filter out short entities, purely digits, URLs
            if len(text) < 3 or text.isdigit() or "http" in text.lower() or "www" in text.lower():
                continue
                
            # Filter out non-medical or irrelevant entity types
            # Added PERSON as it often captures researcher names in this context
            if ent.label_ in ["DATE", "TIME", "PERCENT", "MONEY", "QUANTITY", "CARDINAL", "ORDINAL", "LOC", "GPE", "FAC", "LANGUAGE", "PERSON"]:
                continue
                
            # Filter out common authors or words with short initials (e.g., "Smith J", "Smith SS")
            words = text.split()
            if len(words) >= 2 and len(words[-1]) <= 2 and words[-1].isupper():
                continue
            
            # Additional heuristic: skip if text contains common publication terms or document structure
            skip_terms = [
                "al.", "journal", "press", "university", "department", "hospital", "institute", 
                "inc.", "ltd", "organization", "association", "society", "doi", "issn", 
                "creative commons", "license", "copyright", "author", "editor",
                "table", "box", "figure", "fig.", "page", "section", "chapter", "reference", "appendix", "guideline"
            ]
            if any(term in text.lower() for term in skip_terms):
                continue
                
            # Ensure the entity contains at least one noun and no verbs to remove conversational noise
            ent_doc = nlp(text)
            has_noun = any(t.pos_ in ["NOUN", "PROPN"] for t in ent_doc)
            has_verb = any(t.pos_ == "VERB" for t in ent_doc)
            
            if not has_noun or has_verb:
                continue
                
            all_entities.add(text)
            
        # Extract basic relationships based on Subject-Verb-Object pattern
        for token in doc:
            if token.pos_ == "VERB":
                subjects = [child.text for child in token.children if "subj" in child.dep_]
                objects = [child.text for child in token.children if "obj" in child.dep_]
                
                for subject in subjects:
                    for obj in objects:
                        all_relationships.append({
                            "source": subject,
                            "relation": token.lemma_,
                            "target": obj
                        })
            
    print("Saving entities to entity_extraction.json...")
    with open("entity_extraction.json", "w", encoding="utf-8") as f:
        json.dump({"entities": list(all_entities)}, f, indent=4)
        
    print("Saving relationships to relation_output.json...")
    # Deduplicate relationships
    unique_rels = []
    seen = set()
    for rel in all_relationships:
        rel_tuple = (rel["source"].lower(), rel["relation"].lower(), rel["target"].lower())
        if rel_tuple not in seen:
            seen.add(rel_tuple)
            unique_rels.append(rel)
                
    with open("relation_output.json", "w", encoding="utf-8") as f:
        json.dump({"relationships": unique_rels}, f, indent=4)

    # Create and save FAISS index
    print("Building FAISS vector store...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    
    print(f"Saving FAISS index to {VECTOR_DB_DIR}...")
    vectorstore.save_local(VECTOR_DB_DIR)
    
    print("Ingestion complete!")

if __name__ == "__main__":
    ingest_pdfs()
