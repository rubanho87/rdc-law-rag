from pathlib import Path
from typing import List, Dict
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
from tqdm import tqdm

# Répertoires
BASE_DIR = Path(__file__).resolve().parent
CORPUS_DIR = BASE_DIR / "corpus"
DB_DIR = BASE_DIR / "chroma_db"

# Modèle d'embedding multilingue (français, etc.)
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Paramètres de découpe + batch
CHUNK_SIZE = 600        # caractères max par chunk
CHUNK_OVERLAP = 150     # chevauchement entre chunks
BATCH_SIZE = 32         # nombre de chunks par batch pour l'insertion


def chunk_text(text: str, max_chars: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    Découpe un texte en morceaux de max_chars, avec un chevauchement.
    On travaille sur du texte déjà "raisonnable" (page par page).
    """
    chunks = []
    text = text.replace("\r", " ").replace("\n", " ")
    length = len(text)

    if length <= max_chars:
        if text.strip():
            return [text.strip()]
        return []

    start = 0
    while start < length:
        end = min(start + max_chars, length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == length:
            break
        start = max(0, end - overlap)

    return chunks


def iter_pdf_chunks() -> Dict:
    """
    Génère les chunks *au fil de l'eau* (page par page),
    sans jamais tout garder en mémoire.
    """
    if not CORPUS_DIR.exists():
        raise FileNotFoundError(f"Le dossier corpus n'existe pas : {CORPUS_DIR}")

    law_folders = [p for p in CORPUS_DIR.iterdir() if p.is_dir()]

    for law_folder in law_folders:
        code_name = law_folder.name  # ex: "penal", "travail"
        pdf_files = list(law_folder.glob("*.pdf"))

        print(f"\n📁 Code: {code_name} | PDFs trouvés: {len(pdf_files)}")

        for pdf_path in tqdm(pdf_files, desc=f"  → Lecture des PDF de {code_name}"):
            try:
                reader = PdfReader(str(pdf_path))
            except Exception as e:
                print(f"    ⚠️ Erreur d'ouverture {pdf_path.name}: {e}")
                continue

            for page_index, page in enumerate(reader.pages):
                try:
                    page_text = page.extract_text()
                except Exception as e:
                    print(f"    ⚠️ Erreur de lecture page {page_index} dans {pdf_path.name}: {e}")
                    continue

                if not page_text or not page_text.strip():
                    continue  # page blanche ou scannée sans texte

                page_chunks = chunk_text(page_text)

                for chunk_index, chunk in enumerate(page_chunks):
                    chunk_id = f"{code_name}_{pdf_path.stem}_p{page_index}_c{chunk_index}"
                    metadata = {
                        "code": code_name,
                        "file": pdf_path.name,
                        "page": page_index,
                        "chunk_index": chunk_index,
                    }
                    yield {
                        "id": chunk_id,
                        "text": chunk,
                        "metadata": metadata,
                    }


def main():
    # 1. Charger le modèle d'embedding
    print("\n🧠 Chargement du modèle d'embedding...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    # 👉 Si un jour tu installes PyTorch CUDA correctement, tu pourras faire :
    # model = model.to("cuda")

    # 2. Initialiser ChromaDB
    DB_DIR.mkdir(exist_ok=True)
    client = chromadb.PersistentClient(path=str(DB_DIR))

    # On repart propre
    try:
        client.delete_collection("drc_law")
    except Exception:
        pass

    collection = client.create_collection(name="drc_law")

    # 3. Ingestion en streaming par petits batches
    batch_texts = []
    batch_ids = []
    batch_metas = []
    total_chunks = 0

    print("\n📥 Début de l'ingestion des PDF (mode mémoire léger)...")

    for item in iter_pdf_chunks():
        batch_texts.append(item["text"])
        batch_ids.append(item["id"])
        batch_metas.append(item["metadata"])

        # Quand on a BATCH_SIZE chunks, on calcule les embeddings + on envoie à Chroma
        if len(batch_texts) >= BATCH_SIZE:
            embeddings = model.encode(batch_texts, show_progress_bar=False).tolist()
            collection.add(
                ids=batch_ids,
                documents=batch_texts,
                metadatas=batch_metas,
                embeddings=embeddings,
            )
            total_chunks += len(batch_texts)
            # On vide le batch de la RAM
            batch_texts, batch_ids, batch_metas = [], [], []

    # Reste du dernier batch
    if batch_texts:
        embeddings = model.encode(batch_texts, show_progress_bar=False).tolist()
        collection.add(
            ids=batch_ids,
            documents=batch_texts,
            metadatas=batch_metas,
            embeddings=embeddings,
        )
        total_chunks += len(batch_texts)

    print(f"\n✅ Ingestion terminée. Nombre total de chunks insérés : {total_chunks}")


if __name__ == "__main__":
    main()
