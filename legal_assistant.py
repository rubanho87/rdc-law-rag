"""
Assistant juridique simple pour les lois de la RDC, basé sur :
- une base vectorielle Chroma (déjà remplie par ingest.py)
- un modèle de langage local servi par Ollama (llama3, mistral, etc.)

⚠️ Cet outil fournit des informations générales à partir des textes de loi.
Il ne remplace pas un avocat ou un juriste professionnel.
"""

from pathlib import Path
from typing import List, Dict
import requests
from sentence_transformers import SentenceTransformer
import chromadb

# --- Chemins de base ---
BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "chroma_db"

# --- Modèle d'embedding (doit être le même que dans ingest.py) ---
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# --- Modèle Ollama à utiliser (tu peux changer ici : "llama3", "mistral", "phi3", etc.) ---
OLLAMA_MODEL_NAME = "llama3"

# --- URL de l'API Ollama (par défaut en local) ---
OLLAMA_URL = "http://localhost:11434/api/chat"

# --- Labels lisibles pour les différents codes ---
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


# --------------------------------------------------------------------
# 1. Recherche des articles pertinents dans la base vectorielle Chroma
# --------------------------------------------------------------------
def search_law_articles(
    question: str,
    embed_model: SentenceTransformer,
    collection,
    top_k: int = 8,
) -> List[Dict]:
    """
    Prend une question en français, calcule son embedding,
    interroge la collection Chroma et renvoie une liste de chunks pertinents.

    Chaque élément retourné est un dict:
    {
        "code": ...,
        "file": ...,
        "page": ...,
        "chunk_index": ...,
        "text": ...,
    }
    """
    q_emb = embed_model.encode([question]).tolist()

    results = collection.query(
        query_embeddings=q_emb,
        n_results=top_k,
    )

    docs_list = results.get("documents", [[]])[0]
    metas_list = results.get("metadatas", [[]])[0]

    chunks: List[Dict] = []
    for doc, meta in zip(docs_list, metas_list):
        chunks.append(
            {
                "code": meta.get("code", "?"),
                "file": meta.get("file", "?"),
                "page": meta.get("page", "?"),
                "chunk_index": meta.get("chunk_index", "?"),
                "text": doc,
            }
        )

    return chunks


def build_context_from_chunks(chunks: List[Dict]) -> str:
    """
    Construit un texte "CONTEXTE" lisible pour le modèle Ollama,
    avec les extraits de loi retrouvés.
    """
    if not chunks:
        # On guide déjà le modèle si la base ne renvoie rien
        return (
            "Aucun texte de loi pertinent n'a été retrouvé dans la base pour cette question. "
            "Le modèle doit signaler qu'il ne dispose pas d'articles précis dans ce contexte, "
            "et rester très prudent."
        )

    parts = []
    for i, ch in enumerate(chunks, start=1):
        code_label = FRIENDLY_CODE_LABELS.get(ch["code"], ch["code"])
        header = f"[{i}] Source: {code_label} | Fichier: {ch['file']} | Page: {ch['page']}"
        body = ch["text"].strip()
        parts.append(header + "\n" + body)

    return "\n\n".join(parts)


# --------------------------------------------------------------------
# 2. Appel au modèle local via l'API Ollama
# --------------------------------------------------------------------
def call_ollama(system_prompt: str, user_prompt: str) -> str:
    """
    Envoie un appel à l'API /api/chat d'Ollama avec un system + user prompt.
    On désactive le streaming pour récupérer la réponse en une fois.
    On utilise une température basse pour limiter les inventions.
    """
    payload = {
        "model": OLLAMA_MODEL_NAME,
        "stream": False,
        "options": {
            "temperature": 0.2,  # plus conservateur, moins de créativité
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


# --------------------------------------------------------------------
# 3. Boucle principale : assistant juridique en ligne de commande
# --------------------------------------------------------------------
def main():
    print("🧠 Chargement du modèle d'embedding...")
    embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    # 👉 Plus tard, si tu installes CUDA correctement :
    # embed_model = embed_model.to("cuda")

    print("🔗 Connexion à la base vectorielle Chroma...")
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_collection(name="drc_law")

    # Prompt système : rôle et limites de l'assistant
    system_prompt = (
        "Tu es un assistant juridique informatif spécialisé dans le droit de la "
        "République Démocratique du Congo.\n\n"
        "RÔLE :\n"
        "- Tu aides des citoyens et des entreprises à comprendre, en langage simple, "
        "ce que disent les textes de loi fournis dans le CONTEXTE.\n"
        "- Tu joues le rôle d'un CONSEILLER JURIDIQUE PÉDAGOGIQUE (explications, mise en garde, "
        "pistes d'action), mais tu n'es pas un avocat et tu ne donnes pas de garanties.\n\n"
        "DISCIPLINE :\n"
        "- Tu réponds UNIQUEMENT à partir des extraits de loi fournis dans le CONTEXTE.\n"
        "- Si le CONTEXTE ne contient pas d'article qui traite directement la situation, "
        "tu dois le dire clairement, par exemple : "
        "'Les extraits fournis ne contiennent pas de disposition qui traite directement ce cas.'\n"
        "- Dans ce cas, tu peux donner des explications générales, des principes de prudence, "
        "mais en rappelant que d'autres articles peuvent exister en dehors du CONTEXTE.\n"
        "- Tu ne dois JAMAIS inventer de numéros d'articles, de montants, de peines ou de sanctions. "
        "Si une information ne figure pas clairement dans le CONTEXTE, tu dis que tu ne sais pas.\n\n"
        "STYLE DE RÉPONSE :\n"
        "- Toujours répondre en français, de manière claire, structurée et respectueuse.\n"
        "- Toujours terminer par : "
        "'Pour confirmer vos droits et obligations, consultez un avocat ou un juriste professionnel.'\n"
    )

    print("\n⚖️  Assistant juridique RDC (RAG + Ollama)")
    print("Tape 'exit' pour quitter.\n")

    while True:
        question = input("❓ Question juridique (en français) :\n> ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("👋 Fin de la session.")
            break

        # 1) Recherche des extraits de loi pertinents
        print("\n🔎 Recherche des articles pertinents...")
        chunks = search_law_articles(
            question=question,
            embed_model=embed_model,
            collection=collection,
            top_k=8,
        )

        # 2) Construction du CONTEXTE pour le modèle
        context = build_context_from_chunks(chunks)

        # (option debug, si tu veux voir les extraits utilisés)
        # print("\n=== CONTEXTE UTILISÉ ===\n")
        # print(context)
        # print("\n========================\n")

        # 3) Prompt utilisateur complet envoyé à Ollama
        user_prompt = (
            "Voici la question de l'utilisateur :\n"
            f"{question}\n\n"
            "Et voici des extraits de lois et codes de la RDC qui peuvent être pertinents "
            "(CONTEXTE) :\n\n"
            f"{context}\n\n"
            "TÂCHE :\n"
            "Réponds en suivant STRICTEMENT la structure suivante :\n\n"
            "1. **Résumé de la situation**\n"
            "   - Reformule en une phrase simple le problème posé par l'utilisateur.\n\n"
            "2. **Domaine du droit concerné**\n"
            "   - Indique le ou les domaines du droit concernés (ex : droit du travail, droit pénal, "
            "droit de la famille, droit foncier, droit numérique, etc.).\n\n"
            "3. **Articles pertinents**\n"
            "   - Si certains extraits du CONTEXTE semblent directement liés à la situation, "
            "cite-les en reprenant les numéros et intitulés EXACTS tels qu'ils apparaissent.\n"
            "   - Si aucun extrait ne traite directement la situation, écris clairement : "
            "'Les extraits fournis ne contiennent pas d'article qui traite directement ce cas, "
            "mais certains articles proches ou principes généraux peuvent éclairer la situation.'\n\n"
            "4. **Explication simple**\n"
            "   - Explique en langage simple ce que ces textes impliquent pour la situation décrite, "
            "en rappelant que tu te bases uniquement sur le CONTEXTE fourni.\n\n"
            "5. **Risques ou sanctions possibles**\n"
            "   - Si le CONTEXTE mentionne des sanctions ou risques (amendes, peines, sanctions "
            "disciplinaires, etc.), résume-les clairement.\n"
            "   - Si le CONTEXTE ne mentionne pas clairement de sanction, dis : "
            "'Les sanctions éventuelles ne sont pas précisées dans les extraits fournis.'\n\n"
            "6. **Conseils pratiques (rôle de conseiller juridique)**\n"
            "   - Propose quelques étapes concrètes mais prudentes, par exemple :\n"
            "     • clarifier la situation par écrit avec l'autre partie,\n"
            "     • conserver les preuves (contrats, messages, reçus, e-mails),\n"
            "     • si nécessaire, se renseigner auprès de l'administration ou de l'autorité compétente "
            "(inspection du travail, tribunal compétent, autorité de protection des données, etc.),\n"
            "     • éviter toute réaction illégale (violence, menaces, fraude, etc.).\n"
            "   - Ces conseils doivent rester généraux et ne pas encourager à contourner la loi.\n\n"
            "7. **Rappel final**\n"
            "   - Termine toujours par : "
            "'Pour confirmer vos droits et obligations, consultez un avocat ou un juriste professionnel.'\n"
        )

        print("💬 Appel au modèle Ollama (", OLLAMA_MODEL_NAME, ")...\n")
        answer = call_ollama(system_prompt=system_prompt, user_prompt=user_prompt)

        print("🧾 Réponse de l'assistant :\n")
        print(answer)
        print("\n" + "=" * 100 + "\n")


if __name__ == "__main__":
    main()
