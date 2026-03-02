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
    "Close unused applications to improve system performance",
    "Update operating system regularly for better performance",
    "If computer hangs frequently, check for malware",
    "Install antivirus and run full system scan",

    "Password reset can be done using company self-service portal",
    "If account is locked, wait 15 minutes or contact IT support",
    "Use strong passwords with letters numbers and symbols",
    "Do not share your password with anyone",

    "If internet is not working, check router and LAN cable",
    "Restart the router if network connection is slow",
    "Check VPN connection if company network is not accessible",
    "Ensure WiFi is enabled on your device",

    "Reinstall application if it is not opening",
    "Clear cache if software is running slowly",
    "Update the software to the latest version",
    "Check system requirements before installing software",

    "Clear browser cache if website is not loading",
    "Disable browser extensions if pages are slow",
    "Update browser to latest version",
    "Try opening the website in another browser",

    "Check power cable if computer is not turning on",
    "Reconnect keyboard or mouse if not working",
    "Update drivers if hardware is not detected",
    "Check printer connection if printing fails",

    "Check internet connection if email is not syncing",
    "Verify email settings if unable to send or receive emails",
    "Clear mailbox storage if inbox is full",

    "Do not click unknown email links to avoid phishing",
    "Lock your system when leaving your desk",
    "Install security updates regularly",

    "Restart the system to fix temporary issues",
    "Contact IT helpdesk if problem persists",
    "Create a support ticket for unresolved issues"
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
def hybrid_search(query, top_k=3):
    # Semantic search using FAISS
    query_embedding = model.encode([query])
    distances, indices = index.search(np.array(query_embedding), top_k)

    # Convert distance to similarity score
    semantic_scores = 1 / (1 + distances[0])

    # Keyword search
    query_tfidf = vectorizer.transform([query])
    keyword_scores = (tfidf_matrix @ query_tfidf.T).toarray().flatten()

    results = []
    for i, idx in enumerate(indices[0]):
        hybrid_score = semantic_scores[i] + keyword_scores[idx]
        results.append((idx, hybrid_score))

    # Sort by hybrid score
    results = sorted(results, key=lambda x: x[1], reverse=True)
    return results

# ---------------------------
# Part 6: Strict Threshold (R2)
# ---------------------------
THRESHOLD = 0.9

def strict_filter(results):
    return [(idx, score) for idx, score in results if score >= THRESHOLD]

# ---------------------------
# Part 7: Citation Scoring (R3)
# ---------------------------
def get_citations(results):
    return [(documents[idx], round(score, 3)) for idx, score in results]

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