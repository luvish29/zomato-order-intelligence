import json
import numpy as np
import pandas as pd
import chromadb

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

DATA = Path("data")
REPORTS = Path("reports")
MODELS = Path("models")
DB_PATH = "chroma_db"

REPORTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

# --------------------------------------------------
# 1. TICKET TRIAGE
# --------------------------------------------------

tickets = pd.read_csv(DATA / "tickets.csv")
X = tickets["text"].fillna("")
y = tickets["category"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

classifier = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True
    )),
    ("model", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

classifier.fit(X_train, y_train)
test_predictions = classifier.predict(X_test)

triage_accuracy = accuracy_score(y_test, test_predictions)
triage_report = classification_report(
    y_test, test_predictions, output_dict=True, zero_division=0
)

# Train final classifier on all available tickets
classifier.fit(X, y)

tickets["predicted_category"] = classifier.predict(X)
tickets["prediction_confidence"] = classifier.predict_proba(X).max(axis=1)

tickets.to_csv(DATA / "ticket_triage_predictions.csv", index=False)

import joblib
joblib.dump(classifier, MODELS / "ticket_triage_model.joblib")

# --------------------------------------------------
# 2. CHROMADB KNOWLEDGE BASE
# --------------------------------------------------

documents = json.load(open(DATA / "help_center.json"))

client = chromadb.PersistentClient(path=DB_PATH)

try:
    client.delete_collection("zomato_help_center")
except Exception:
    pass

collection = client.create_collection(
    name="zomato_help_center",
    metadata={"hnsw:space": "cosine"}
)

# Combined word and character TF-IDF embeddings
vectorizer = FeatureUnion([
    ("word", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        sublinear_tf=True
    )),
    ("character", TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True
    ))
])

doc_ids = [doc["doc_id"] for doc in documents]
doc_texts = [doc["text"] for doc in documents]
doc_vectors = vectorizer.fit_transform(doc_texts).toarray().astype(float).tolist()

collection.add(
    ids=doc_ids,
    documents=doc_texts,
    embeddings=doc_vectors,
    metadatas=[{"doc_id": doc_id} for doc_id in doc_ids]
)

# --------------------------------------------------
# 3. RETRIEVAL AND GUARDED RAG ANSWERS
# --------------------------------------------------

def retrieve_answer(question):
    # Expand common customer phrases with policy-related synonyms.
    synonym_map = {
        "cancelled": "cancellation cancelled",
        "canceled": "cancellation canceled",
        "money": "refund payment amount",
        "comes back": "refund returned payment credited",
        "money back": "refund returned payment credited",
        "how long": "time duration working days",
        "received": "credited returned",
        "reimbursement": "refund payment"
    }

    expanded_question = question.lower()
    for phrase, expansion in synonym_map.items():
        if phrase in expanded_question:
            expanded_question += " " + expansion

    query_vector = vectorizer.transform(
        [expanded_question]
    ).toarray().astype(float).tolist()

    result = collection.query(
        query_embeddings=query_vector,
        n_results=1
    )

    if not result["ids"] or not result["ids"][0]:
        return {
            "answer": "I couldn't find a relevant policy. Please contact customer support.",
            "doc_id": None,
            "distance": None,
            "grounded": False
        }

    doc_id = result["ids"][0][0]
    text = result["documents"][0][0]
    distance = float(result["distances"][0][0])

    # Conservative retrieval guardrail
    if distance > 0.85:
        return {
            "answer": "I couldn't find a sufficiently relevant policy. Please contact customer support.",
            "doc_id": doc_id,
            "distance": distance,
            "grounded": False
        }

    return {
        "answer": f"According to policy {doc_id}: {text}",
        "doc_id": doc_id,
        "distance": distance,
        "grounded": True
    }


# --------------------------------------------------
# 4. GOLDEN SET EVALUATION
# --------------------------------------------------

golden_set = json.load(open(DATA / "golden_set.json"))
evaluation = []

for item in golden_set:
    result = retrieve_answer(item["question"])

    evaluation.append({
        "question": item["question"],
        "expected_doc_id": item["expected_doc_id"],
        "retrieved_doc_id": result["doc_id"],
        "correct": result["doc_id"] == item["expected_doc_id"],
        "grounded": result["grounded"],
        "distance": result["distance"],
        "answer": result["answer"]
    })

evaluation_df = pd.DataFrame(evaluation)
evaluation_df.to_csv(
    REPORTS / "rag_golden_set_evaluation.csv",
    index=False
)

golden_accuracy = float(evaluation_df["correct"].mean())
grounded_rate = float(evaluation_df["grounded"].mean())

# --------------------------------------------------
# 5. SAVE METRICS
# --------------------------------------------------

metrics = {
    "ticket_triage": {
        "training_tickets": len(X_train),
        "testing_tickets": len(X_test),
        "accuracy": float(triage_accuracy),
        "classification_report": triage_report
    },
    "knowledge_base": {
        "documents_indexed": len(documents),
        "chromadb_collection": "zomato_help_center"
    },
    "rag_evaluation": {
        "golden_questions": len(golden_set),
        "retrieval_accuracy": golden_accuracy,
        "grounded_answer_rate": grounded_rate
    },
    "guardrails": [
        "Answers use retrieved help-center policy text.",
        "Weak retrieval returns a support-contact fallback.",
        "The assistant does not invent refund promises or policy details."
    ]
}

with open(REPORTS / "support_assistant_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nSUPPORT ASSISTANT COMPLETED")
print(json.dumps(metrics, indent=4))

print("\nGOLDEN SET RESULTS")
print(evaluation_df[
    ["expected_doc_id", "retrieved_doc_id", "correct", "grounded"]
].to_string(index=False))

# --------------------------------------------------
# 6. EXAMPLE INTERACTION
# --------------------------------------------------

question = "How long until my cancelled order's money comes back?"
print("\nEXAMPLE QUESTION:", question)
print("ANSWER:", retrieve_answer(question)["answer"])
