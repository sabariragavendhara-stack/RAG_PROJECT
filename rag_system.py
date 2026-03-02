import time
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
import faiss

# ---------------------------
# Part 1: Internal IT Documents
# ---------------------------
documents = [
    "If system is slow, restart the computer",
    "Password reset can be done using company portal",
    "If internet is not working, check router connection",
    "Install antivirus if malware is detected",
    "Clear browser cache if website is not loading",
    "Update system if software is outdated",
    "Check LAN cable if network is disconnected"
]

# ---------------------------
# Part 2: Create Embeddings
# ---------------------------
model = SentenceTransformer('all-MiniLM-L6-v2')
doc_embeddings = model.encode(documents)

dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(doc_embeddings))

# ---------------------------
# Part 3: TF-IDF for Keyword Search
# ---------------------------
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)

# ---------------------------
# Part 4: Noise Detection (R5)
# ---------------------------
def is_noise(query):
    if len(query.split()) < 2:
        return True
    if query.lower() in ["hi", "hello", "test"]:
        return True
    return False

# ---------------------------
# Part 5: Hybrid Search (R1)
# ---------------------------
def hybrid_search(query, top_k=2):
    query_embedding = model.encode([query])
    D, I = index.search(np.array(query_embedding), top_k)

    query_tfidf = vectorizer.transform([query])
    keyword_scores = (tfidf_matrix @ query_tfidf.T).toarray().flatten()

    results = []
    for i in range(len(documents)):
        semantic_score = 1 / (1 + np.linalg.norm(doc_embeddings[i] - query_embedding))
        keyword_score = keyword_scores[i]
        hybrid_score = semantic_score + keyword_score
        results.append((i, hybrid_score))

    results = sorted(results, key=lambda x: x[1], reverse=True)
    return results[:top_k]

# ---------------------------
# Part 6: Strict Threshold (R2)
# ---------------------------
THRESHOLD = 0.5

def strict_filter(results):
    filtered = []
    for idx, score in results:
        if score >= THRESHOLD:
            filtered.append((idx, score))
    return filtered

# ---------------------------
# Part 7: Citation Scoring (R3)
# ---------------------------
def get_citations(results):
    citations = []
    for idx, score in results:
        citations.append((documents[idx], round(score, 3)))
    return citations

# ---------------------------
# Part 8: Latency Logging (R4)
# ---------------------------
def rag_system(query):
    start_time = time.time()

    if is_noise(query):
        print("Noise detected. Ask a proper IT question.")
        return

    results = hybrid_search(query)
    filtered_results = strict_filter(results)

    if not filtered_results:
        print("No reliable answer found.")
        return

    citations = get_citations(filtered_results)

    print("\nAnswer Sources:")
    for doc, score in citations:
        print(f"- {doc} (Score: {score})")

    end_time = time.time()
    print(f"Latency: {end_time - start_time:.3f} seconds")


# ---------------------------
# Part 9: Test
# ---------------------------
if __name__ == "__main__":
    while True:
        query = input("\nAsk IT Question (type exit to stop): ")
        if query.lower() == "exit":
            break
        rag_system(query)