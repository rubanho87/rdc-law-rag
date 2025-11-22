from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb

BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "chroma_db"

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def main():
    # Charger le modèle d'embedding (même que pour l'ingestion)
    print("🧠 Chargement du modèle d'embedding...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    # Se connecter à la base vectorielle existante
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_collection(name="drc_law")

    print("\n🔎 Test de recherche dans les lois de la RDC")
    print("Tape 'exit' pour quitter.\n")

    while True:
        question = input("❓ Question juridique :\n> ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        # Embedding de la question
        q_emb = model.encode([question]).tolist()

        # Recherche des 5 chunks les plus proches
        results = collection.query(
            query_embeddings=q_emb,
            n_results=5,
        )

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]

        print("\n📌 Extraits trouvés :\n")
        for i, (doc, meta) in enumerate(zip(docs, metas), start=1):
            code = meta.get("code", "?")
            file = meta.get("file", "?")
            page = meta.get("page", "?")
            chunk_idx = meta.get("chunk_index", "?")

            print(f"[{i}] Code: {code} | Fichier: {file} | Page: {page} | Chunk: {chunk_idx}")
            print(doc[:500], "...")
            print("-" * 80)


if __name__ == "__main__":
    main()
