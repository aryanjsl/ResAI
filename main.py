import os
import sys
import json
import urllib.request
import numpy as np
from typing import List, Dict, Any, Optional, Tuple

import config
import utils
import embeddings
import search

def display_welcome_banner() -> None:
    print("\n=========================================")
    print(" AI Research Paper Semantic Search")
    print("=========================================")

def get_gemini_summary_and_keywords(abstract: str) -> Optional[Tuple[str, List[str]]]:
    """
    Calls the Gemini API using the built-in urllib module for zero dependencies and maximum speed.
    Uses 'gemini-3.5-flash' for high-quality text summarization and keyword extraction.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None
        
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent?key={api_key}"
        prompt = (
            f"You are an expert AI research assistant. Analyze the following research paper abstract.\n\n"
            f"Abstract:\n{abstract}\n\n"
            f"Provide your response in raw JSON format with exactly two keys:\n"
            f'1. "summary": A high-quality abstractive summary of 3 concise sentences explaining the core problem, methodology, and key contribution.\n'
            f'2. "keywords": A list of exactly 5 precise technical keyphrases extracted from the abstract.\n\n'
            f"Return ONLY valid JSON. Do not include markdown formatting, backticks, or any explanation."
        )
        
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json"
            }
        }
        
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "aistudio-build"}
        )
        
        with urllib.request.urlopen(req, timeout=10) as response:
            res_data = json.loads(response.read().decode("utf-8"))
            raw_text = res_data["candidates"][0]["content"]["parts"][0]["text"].strip()
            # Parse the inner JSON
            parsed = json.loads(raw_text)
            summary = parsed.get("summary", "")
            keywords = parsed.get("keywords", [])
            return summary, keywords
    except Exception:
        return None

def generate_local_summary(abstract: str) -> str:
    """Generates a summary using local rules or fallback models if available."""
    try:
        from summarizer import SummarizerEngine
        engine = SummarizerEngine()
        return engine.summarize(abstract)
    except Exception:
        sentences = [s.strip() for s in abstract.split(".") if s.strip()]
        if len(sentences) >= 3:
            return ". ".join(sentences[:2]) + ". " + sentences[-1] + "."
        return abstract

def generate_local_keywords(abstract: str) -> List[str]:
    """Extracts keywords using KeyBERT or a local frequency TF-IDF helper."""
    try:
        from keywords import KeywordEngine
        engine = KeywordEngine()
        kw_tuples = engine.extract_keywords(abstract, top_n=5)
        return [kw for kw, _ in kw_tuples]
    except Exception:
        stop_words = {"the", "a", "of", "and", "in", "to", "for", "is", "we", "with", "that", "this", "on", "as", "are", "by", "an", "be"}
        words = [w.strip(".,;:()\"'").lower() for w in abstract.split()]
        words = [w for w in words if len(w) > 3 and w not in stop_words]
        freq = {}
        for w in words:
            freq[w] = freq.get(w, 0) + 1
        sorted_kws = sorted(freq.items(), key=lambda x: x[1], reverse=True)
        return [item[0] for item in sorted_kws[:5]]

def run_cli() -> None:
    # First, make sure papers and embeddings cache are initialized silently or cleanly
    papers = utils.load_papers()
    embeddings.load_or_create_embeddings(papers)
    
    while True:
        display_welcome_banner()
        print("\nEnter your search query:")
        try:
            query = input("> ")
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
            
        if not query.strip():
            continue
            
        results = search.search_papers(query, papers=papers, k=config.TOP_K)
        
        if not results:
            print("\nNo matching papers found.")
            # Search again?
            print("\nSearch again? (y/n):")
            try:
                again = input("> ").strip().lower()
            except (KeyboardInterrupt, EOFError):
                print("\nGoodbye!")
                break
            if again != 'y' and again != 'yes':
                break
            continue
            
        print("\nTop 5 Matching Papers\n")
        for idx, paper in enumerate(results[:5], 1):
            score_val = paper.get("score", 0.0)
            score_str = f"({score_val:.2f})" if score_val > 0.0 else ""
            title = paper["title"]
            title_part = f"{idx}. {title}"
            print(f"{title_part.ljust(50)} {score_str}")
            
        print("\nEnter paper number to summarize (1-5) or press Enter to exit:")
        try:
            selection = input("> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
            
        if not selection:
            # Search again?
            print("\nSearch again? (y/n):")
            try:
                again = input("> ").strip().lower()
            except (KeyboardInterrupt, EOFError):
                print("\nGoodbye!")
                break
            if again != 'y' and again != 'yes':
                break
            continue
            
        try:
            selected_idx = int(selection)
            if 1 <= selected_idx <= len(results):
                paper = results[selected_idx - 1]
                
                print("\n-----------------------------------------")
                print("Title:")
                print(paper["title"])
                print("\nSummary:")
                
                # Fetch summary and keywords
                summary = None
                keywords = []
                
                if "GEMINI_API_KEY" in os.environ:
                    # Silent API call
                    result = get_gemini_summary_and_keywords(paper["abstract"])
                    if result:
                        summary, keywords = result
                        
                if not summary:
                    summary = generate_local_summary(paper["abstract"])
                    keywords = generate_local_keywords(paper["abstract"])
                    
                print(summary)
                print("\nKeywords:")
                print(", ".join(keywords))
                
            else:
                print("\nInvalid index selected.")
        except ValueError:
            print("\nInvalid selection format.")
            
        print("\nSearch again? (y/n):")
        try:
            again = input("> ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
        if again != 'y' and again != 'yes':
            break

if __name__ == "__main__":
    try:
        run_cli()
    except KeyboardInterrupt:
        print("\nGoodbye!")
