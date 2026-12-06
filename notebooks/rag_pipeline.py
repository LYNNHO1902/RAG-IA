
import os
from pathlib import Path
from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
VECTOR_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "fitcoach_knowledge_v4"
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
LLM_MODEL_NAME = "openai/gpt-oss-120b"


# ============================================================
# CHARGEMENT DES RESSOURCES
# ============================================================

@lru_cache(maxsize=1)
def load_embedding_model():
    """Charge le modèle d'embeddings une seule fois."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@lru_cache(maxsize=1)
def load_collection():
    """Connecte ChromaDB à la base vectorielle persistée."""

    if not VECTOR_DIR.exists():
        raise FileNotFoundError(
            f"Base ChromaDB introuvable : {VECTOR_DIR}"
        )

    client = chromadb.PersistentClient(
        path=str(VECTOR_DIR)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    return collection


@lru_cache(maxsize=1)
def load_groq_client():
    """Initialise le client Groq."""

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "La variable GROQ_API_KEY est absente."
        )

    return Groq(api_key=api_key)


# ============================================================
# RETRIEVAL : RECHERCHE VECTORIELLE
# ============================================================

def retrieve_context(question: str, top_k: int = 5):

    if not question or not question.strip():
        raise ValueError("La question ne peut pas être vide.")

    embedding_model = load_embedding_model()
    collection = load_collection()

    # Préfixe query: adapté au modèle multilingual-e5
    query_embedding = embedding_model.encode(
        ["query: " + question.strip()],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_chunks = []

    for i in range(len(results["ids"][0])):

        distance = results["distances"][0][i]

        retrieved_chunks.append({
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i] or {},
            "distance": distance,
            "similarity": 1 - distance
        })

    context = "\n\n".join([
        f"[Source {i + 1}]\n"
        f"Section : {chunk['metadata'].get('section', 'Non précisée')}\n"
        f"Contenu : {chunk['text']}"
        for i, chunk in enumerate(retrieved_chunks)
    ])

    return {
        "question": question,
        "context": context,
        "chunks": retrieved_chunks
    }


# ============================================================
# CONSTRUCTION DU PROMPT
# ============================================================

def build_prompt(question: str, retrieval: dict):

    system_prompt = """
Tu es FitCoach, un assistant spécialisé en musculation,
entraînement en résistance et développement musculaire.

Ton rôle est d'aider les utilisateurs à comprendre et
améliorer leur entraînement à partir de connaissances scientifiques.

RÈGLES OBLIGATOIRES :

1. Utilise prioritairement le contexte documentaire fourni.
2. N'invente jamais de données, de chiffres ou de résultats scientifiques.
3. Si le contexte ne permet pas de répondre, indique clairement
   que les informations disponibles sont insuffisantes.
4. Distingue les résultats des études des interprétations
   et recommandations pratiques.
5. Explique les termes techniques de manière accessible.
6. Indique les sections documentaires utilisées.
7. Ne pose aucun diagnostic médical et ne remplace pas
   l'avis d'un professionnel de santé.
8. En cas de douleur, blessure ou symptôme préoccupant,
   recommande de consulter un professionnel compétent.

IMPORTANT :
Le contexte documentaire est ta source de référence.
N'ajoute pas de connaissances extérieures pour compléter
une réponse lorsque les documents ne permettent pas de répondre.

Adopte un ton pédagogique, naturel, précis et bienveillant.
"""

    user_prompt = f"""
QUESTION DE L'UTILISATEUR :
{question}

CONTEXTE SCIENTIFIQUE RÉCUPÉRÉ :
{retrieval["context"]}

INSTRUCTIONS :
Réponds à la question en t'appuyant sur les passages fournis.

Indique les sections documentaires utilisées.

Si les sources ne permettent pas de répondre précisément,
signale cette limite plutôt que de compléter avec des suppositions.
"""

    return {
        "system": system_prompt,
        "user": user_prompt
    }


# ============================================================
# GENERATION DE LA REPONSE
# ============================================================

def generate_answer(question: str, top_k: int = 5):

    retrieval = retrieve_context(
        question,
        top_k=top_k
    )

    prompts = build_prompt(
        question,
        retrieval
    )

    client_groq = load_groq_client()

    response = client_groq.chat.completions.create(
        model=LLM_MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": prompts["system"]
            },
            {
                "role": "user",
                "content": prompts["user"]
            }
        ],
        temperature=0.2,
        max_completion_tokens=1200
    )

    answer = response.choices[0].message.content

    sources = []

    for chunk in retrieval["chunks"]:
        sources.append({
            "section": chunk["metadata"].get(
                "section",
                "Non précisée"
            ),
            "similarity": round(
                chunk["similarity"],
                4
            ),
            "document_id": chunk["metadata"].get(
                "document_id",
                "Non précisé"
            )
        })

    usage = None

    if response.usage:
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens
        }

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "usage": usage
    }
