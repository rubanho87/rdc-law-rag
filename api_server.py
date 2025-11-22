"""
API FastAPI pour l'assistant juridique RDC (RAG + Ollama).

Endpoints :
- POST /ask : pose une question juridique et renvoie une réponse + le contexte utilisé.

⚠️ Cet outil donne des informations générales à partir des textes de loi.
Il ne remplace pas un avocat ou un juriste professionnel.
"""

from pathlib import Path
from typing import List, Dict, Any

import chromadb
import requests
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

# -------------------------------------------------------------------
# Config de base
# -------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "chroma_db"

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
OLLAMA_MODEL_NAME = "llama3"
OLLAMA_URL = "http://localhost:11434/api/chat"

FRIENDLY_CODE_LABELS = {
    "travail": "Code du travail (RDC)",
    "penal": "Code pénal (RDC)",
    "procedure_penale": "Code de procédure pénale (RDC)",
    "famille": "Code de la famille (RDC)",
    "enfant": "Code de l’enfant (RDC)",
    "foncier": "Droit foncier (RDC)",
    "numerique": "Loi sur le numérique / cybersécurité (RDC)",
    "finance": "Code financier / fiscal (RDC)",
    "constitution": "Constitution de la RDC",
    "electorale": "Loi électorale (RDC)",
    "code_miniers": "Code minier (RDC)",
}

# -------------------------------------------------------------------
# Chargement des gros objets AU MOMENT DE L'IMPORT
# (plus simple que les events startup pour l'instant)
# -------------------------------------------------------------------
print("🧠 Chargement du modèle d'embedding...")
embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

print("🔗 Connexion à la base vectorielle Chroma...")
client = chromadb.PersistentClient(path=str(DB_DIR))
chroma_collection = client.get_collection(name="drc_law")

print("✅ Modèle + base vectorielle chargés.")


# -------------------------------------------------------------------
# Modèles Pydantic
# -------------------------------------------------------------------
class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    context: List[Dict[str, Any]]  # on renvoie la liste brute de chunks


# -------------------------------------------------------------------
# Fonctions utilitaires (RAG + appel Ollama)
# -------------------------------------------------------------------
def search_law_articles(question: str, top_k: int = 8) -> List[Dict[str, Any]]:
    """
    Utilise le modèle d'embedding + Chroma pour trouver les extraits pertinents.
    """
    q_emb = embed_model.encode([question]).tolist()

    results = chroma_collection.query(
        query_embeddings=q_emb,
        n_results=top_k,
    )

    docs_list = results.get("documents", [[]])[0]
    metas_list = results.get("metadatas", [[]])[0]

    chunks: List[Dict[str, Any]] = []
    for doc, meta in zip(docs_list, metas_list):
        code = meta.get("code", "?")
        code_label = FRIENDLY_CODE_LABELS.get(code, code)
        chunks.append(
            {
                "code": code,
                "code_label": code_label,
                "file": meta.get("file", "?"),
                "page": meta.get("page"),
                "chunk_index": meta.get("chunk_index"),
                "text": doc,
            }
        )

    return chunks


def build_context_text(chunks: List[Dict[str, Any]]) -> str:
    """
    Construit un bloc de texte CONTEXTE qui sera envoyé au modèle.
    """
    if not chunks:
        return (
            "Aucun texte de loi pertinent n'a été retrouvé dans la base pour cette question. "
            "Le modèle doit signaler qu'il ne dispose pas d'articles précis dans ce contexte "
            "et rester très prudent."
        )

    parts = []
    for i, ch in enumerate(chunks, start=1):
        header = (
            f"[{i}] Source: {ch['code_label']} | "
            f"Fichier: {ch['file']} | Page: {ch.get('page')}"
        )
        body = ch["text"].strip()
        parts.append(header + "\n" + body)

    return "\n\n".join(parts)


def call_ollama(system_prompt: str, user_prompt: str) -> str:
    """
    Appel à l'API d'Ollama avec température basse pour rester factuel.
    """
    payload = {
        "model": OLLAMA_MODEL_NAME,
        "stream": False,
        "options": {
            "temperature": 0.2,
        },
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
    except requests.exceptions.RequestException as e:
        return f"❌ Erreur de connexion à Ollama : {e}"

    if response.status_code != 200:
        return f"❌ Réponse non valide d'Ollama ({response.status_code}) : {response.text}"

    data = response.json()
    message = data.get("message", {})
    content = message.get("content", "")

    if not content:
        return "❌ Ollama a répondu mais sans contenu texte."

    return content.strip()


# -------------------------------------------------------------------
# Création de l'app FastAPI
# -------------------------------------------------------------------
app = FastAPI(
    title="RDC Law RAG API",
    description=(
        "Assistant juridique informatif pour la RDC basé sur RAG + modèle local (Ollama). "
        "Ne remplace pas un avocat ou un juriste professionnel."
    ),
    version="0.1.0",
)


@app.post("/ask", response_model=AskResponse)
def ask_law_question(payload: AskRequest):
    """
    Pose une question juridique et renvoie :
    - la réponse rédigée par le modèle
    - les extraits de contexte qui ont été utilisés
    """
    question = payload.question.strip()

    # 1) RAG
    chunks = search_law_articles(question, top_k=8)
    context_text = build_context_text(chunks)

    # 2) Prompts
    system_prompt = (
        "Tu es un assistant juridique informatif spécialisé dans le droit de la "
        "République Démocratique du Congo.\n\n"
        "Tu expliques en langage simple ce que disent les textes de loi fournis dans le CONTEXTE.\n"
        "Tu ne remplaces pas un avocat.\n"
        "Tu réponds uniquement à partir du CONTEXTE, sans inventer d'articles, de montants ou de sanctions.\n"
        "Si aucun article ne traite directement la situation, tu le dis clairement.\n"
        "Tu termines toujours par : "
        "'Pour confirmer vos droits et obligations, consultez un avocat ou un juriste professionnel.'\n"
    )

    user_prompt = (
        "Voici la question de l'utilisateur :\n"
        f"{question}\n\n"
        "Voici des extraits de lois et codes de la RDC qui peuvent être pertinents (CONTEXTE) :\n\n"
        f"{context_text}\n\n"
        "TÂCHE :\n"
        "1. Résume en une phrase simple la situation de l'utilisateur.\n"
        "2. Indique le ou les domaines du droit concernés.\n"
        "3. Cite les articles ou extraits pertinents (ou dis clairement qu'aucun article ne traite "
        "directement ce cas dans le CONTEXTE).\n"
        "4. Explique en français simple les implications juridiques possibles.\n"
        "5. Résume les risques ou sanctions possibles, uniquement s'ils apparaissent dans le CONTEXTE.\n"
        "6. Propose des conseils pratiques et prudents (garder des preuves, chercher un accord, "
        "se renseigner auprès d'une autorité, etc.), sans promettre de résultat.\n"
        "7. Termine par : 'Pour confirmer vos droits et obligations, consultez un avocat ou un juriste professionnel.'\n"
    )

    # 3) Appel au modèle local
    answer = call_ollama(system_prompt, user_prompt)

    return AskResponse(answer=answer, context=chunks)
