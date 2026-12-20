# Customer Support Assistant Report

## 1. Overview
The support assistant combines ticket classification, help-centre retrieval and policy-grounded response logic.

It uses deterministic retrieval and response rules. It is not a generative LLM-based assistant.

## 2. Ticket Classification
- Total support tickets: 600
- Training tickets: 480
- Testing tickets: 120
- Classifier: TF-IDF features with Logistic Regression
- Evaluated test accuracy: 100% on the synthetic dataset

Ticket categories include account, delivery delay, food quality, payment failure, refund and wrong item.

## 3. Knowledge Base and Retrieval
- Help-centre documents: 18
- Golden-set questions: 16
- Vector database: ChromaDB
- Retrieval evaluation accuracy: 62.5%
- Grounded-answer rate: 87.5%

The assistant uses a fallback when retrieval is weak.

## 4. Guardrails
Responses are constrained by retrieved help-centre policies. The system is designed to avoid inventing refund promises or unsupported policy details.

## 5. Outputs
- ticket_triage_predictions.csv
- support_assistant_metrics.json
- rag_golden_set_evaluation.csv
- ticket_triage_model.joblib

## 6. Limitations
The ticket dataset is synthetic, so the perfect classification accuracy may be optimistic. Retrieval accuracy also indicates that relevant documents are not always retrieved. The assistant should be evaluated on independently collected support tickets and a larger, more diverse question set before operational use.
