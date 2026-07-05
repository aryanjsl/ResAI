import sys
import json
import numpy as np
from typing import List, Dict, Any, Optional
import utils
import embeddings

def search_papers(query: str, papers: Optional[List[Dict[str, Any]]] = None, k: int = 5) -> List[Dict[str, Any]]:
    """
    Performs semantic or keyword similarity search on research papers.
    Returns the top k matched papers with similarity scores.
    """
    if papers is None:
        papers = utils.load_papers()
        
    if not papers:
        return []
        
    # 1. Load or create embeddings
    paper_embs = embeddings.load_or_create_embeddings(papers)
    
    # 2. Embed the query
    engine = embeddings.get_embedding_engine()
    query_emb = engine.generate_query_embedding(query)
    
    # 3. Calculate similarity
    paper_embs = np.array(paper_embs)
    query_emb = np.array(query_emb)
    
    # If mode is keyword overlap, do a high-quality word-based overlap scoring
    if engine.mode == "keyword_overlap":
        scores = []
        query_words = set(query.lower().split())
        for paper in papers:
            title_words = set(paper["title"].lower().split())
            abstract_words = set(paper["abstract"].lower().split())
            # Weight title overlap higher
            title_score = len(query_words.intersection(title_words)) * 3.0
            abstract_score = len(query_words.intersection(abstract_words)) * 1.0
            scores.append(title_score + abstract_score)
        scores = np.array(scores)
    else:
        # Cosine similarity
        norms = np.linalg.norm(paper_embs, axis=1, keepdims=True)
        norms[norms == 0] = 1e-9
        norm_paper_embs = paper_embs / norms
        
        query_norm = np.linalg.norm(query_emb)
        if query_norm == 0:
            query_norm = 1e-9
        norm_query_emb = query_emb / query_norm
        
        scores = np.dot(norm_paper_embs, norm_query_emb)
    
    # 4. Rank results
    top_indices = np.argsort(scores)[::-1][:k]
    
    results = []
    for idx in top_indices:
        # Check if score is high enough if we are using word-overlap (at least 1 word overlaps or query is empty)
        if engine.mode == "keyword_overlap" and len(query.strip()) > 0 and scores[idx] == 0:
            continue
            
        paper = papers[idx]
        score = float(scores[idx])
        paper_copy = paper.copy()
        paper_copy["score"] = round(score, 4)
        results.append(paper_copy)
        
    # If no results found in keyword overlap mode, return top 3 papers anyway as default
    if not results and engine.mode == "keyword_overlap":
        for paper in papers[:k]:
            paper_copy = paper.copy()
            paper_copy["score"] = 0.0
            results.append(paper_copy)
            
    return results

def main():
    if len(sys.argv) < 2:
        print(json.dumps({"error": "No query provided"}))
        sys.exit(1)
        
    query = sys.argv[1]
    results = search_papers(query)
    print(json.dumps(results))

if __name__ == "__main__":
    main()
