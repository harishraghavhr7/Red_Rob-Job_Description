import os
import re
import json
import pickle
import argparse
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

def clean_text(text):
    if not text:
        return ""
    return text.strip().replace("\n", " ").replace("\r", "")

def get_candidate_text(cand):
    """
    Extracts and joins all relevant text fields from a candidate profile 
    for semantic embedding generation.
    """
    prof = cand.get('profile', {})
    summary = clean_text(prof.get('summary', ''))
    headline = clean_text(prof.get('headline', ''))
    current_title = clean_text(prof.get('current_title', ''))
    
    skills = " ".join([s.get('name', '') for s in cand.get('skills', []) if s.get('name')])
    
    history_parts = []
    for h in cand.get('career_history', []):
        history_parts.append(clean_text(h.get('title', '')))
        history_parts.append(clean_text(h.get('description', '')))
    history_text = " ".join(history_parts)
    
    text_parts = [headline, current_title, summary, skills, history_text]
    return " ".join([p for p in text_parts if p])

def main():
    parser = argparse.ArgumentParser(description="Build precomputed artifacts for RED_ROB ranking pipeline")
    parser.add_argument("--candidates", type=str, default="candidates.jsonl", help="Path to candidates.jsonl")
    parser.add_argument("--out", type=str, default="preloads", help="Output preloads directory")
    parser.add_argument("--model-name", type=str, default="BAAI/bge-large-en-v1.5", help="SentenceTransformer model name")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for embedding generation")
    
    args = parser.parse_args()
    
    os.makedirs(args.out, exist_ok=True)
    
    print("Reading candidates from JSONL...")
    candidate_texts = []
    bm25_corpus = []
    
    with open(args.candidates, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            cand = json.loads(line)
            
            # 1. Prepare text for BGE embeddings
            cand_text = get_candidate_text(cand)
            candidate_texts.append(cand_text)
            
            # 2. Prepare tokens for BM25 (lowercase alphanumeric tokens)
            tokens = [t.lower() for t in re.findall(r'\b\w+\b', cand_text)]
            bm25_corpus.append(tokens)
            
            if (idx + 1) % 10000 == 0:
                print(f"  Processed {idx + 1} candidates...")
                
    print(f"Total candidates loaded: {len(candidate_texts)}")
    
    # -------------------------------------------------------------
    # Step 1: Build & Save BM25 Index
    # -------------------------------------------------------------
    print("\n--- Step 1: Building BM25 Index ---")
    bm25_obj = BM25Okapi(bm25_corpus)
    bm25_pkl_path = os.path.join(args.out, "bm25_index.pkl")
    print(f"Saving BM25 index to {bm25_pkl_path}...")
    with open(bm25_pkl_path, 'wb') as pf:
        pickle.dump({"bm25": bm25_obj}, pf, protocol=pickle.HIGHEST_PROTOCOL)
    print("BM25 index saved successfully!")
    
    # -------------------------------------------------------------
    # Step 2: Generate & Save Dense Embeddings
    # -------------------------------------------------------------
    print("\n--- Step 2: Generating Candidate Embeddings ---")
    print(f"Loading SentenceTransformer model: {args.model_name}...")
    # Run on GPU if available, else CPU
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    model = SentenceTransformer(args.model_name, device=device)
    
    print(f"Generating embeddings for {len(candidate_texts)} candidates (batch_size={args.batch_size})...")
    # bge-large-en-v1.5 doesn't need search prefixes for document encoding, only for query encoding
    embeddings = model.encode(
        candidate_texts, 
        batch_size=args.batch_size, 
        show_progress_bar=True, 
        normalize_embeddings=True
    )
    
    embeddings_npy_path = os.path.join(args.out, "candidate_embeddings.npy")
    print(f"Saving embeddings matrix to {embeddings_npy_path}...")
    np.save(embeddings_npy_path, embeddings)
    print("Candidate embeddings saved successfully!")
    print("\nPre-computation complete! All artifacts saved in the preloads directory.")

if __name__ == "__main__":
    main()
