# 🇨🇩 RDC-Law-RAG

**RDC-Law-RAG** est un assistant juridique local pour le droit congolais basé sur :

- la technique **RAG** (Retrieval-Augmented Generation) ;
- une base vectorielle locale (**ChromaDB**) construite à partir des PDF des codes et lois de la RDC ;
- un modèle de langage léger tournant en local via **Ollama** (par ex. `llama3`).

L’objectif est de **faciliter l’accès au droit** pour les citoyens, entreprises et juristes en RDC, sans dépendre d’un cloud externe, tout en restant prudent : l’outil fournit des **informations générales**, il **ne remplace pas un avocat**.

---

## ✨ Fonctionnalités

- 🔍 **Recherche juridique sémantique** dans plusieurs corpus :
  - Code du travail, Code pénal, Code de la famille, Code minier, lois sur le numérique, etc.
- ⚖️ **Assistant juridique** en français :
  - comprend la question de l’utilisateur ;
  - identifie le domaine du droit (travail, pénal, famille, foncier, numérique…) ;
  - remonte les extraits de loi pertinents ;
  - explique en langage simple les droits, obligations et risques possibles ;
  - propose quelques conseils pratiques (garder des preuves, contacter l’autorité compétente, etc.) ;
  - rappelle toujours de consulter un professionnel.
- 🧠 **Modèle local (SLM)** via Ollama :
  - pas d’envoi des données vers des API externes ;
  - possibilité de changer facilement de modèle (`llama3`, `mistral`, `phi3`, etc.).
- 🌐 **API REST FastAPI** :
  - endpoint `POST /ask` pour poser une question juridique et recevoir :
    - une réponse structurée en texte,
    - la liste des extraits de loi utilisés comme contexte.
- 💻 **Interface web Streamlit** :
  - champ de saisie pour la question ;
  - choix du type d’utilisateur (citoyen, entreprise, étudiant, etc.) ;
  - visualisation claire de la réponse ;
  - panneau “Contexte juridique utilisé” avec les articles retrouvés.

---

## 🏗️ Architecture

```text
PDF des lois (corpus/)
        │
        ▼
 Extraction texte + découpe en chunks  (ingest.py)
        │
        ▼
  Embeddings (Sentence-Transformers)
        │
        ▼
Base vectorielle locale (ChromaDB)
        │
        ▼
Question utilisateur ──► RAG (similarité) ──► extraits de lois pertinents
        │                                   │
        └────────── prompt + CONTEXTE ◄─────┘
                           │
                           ▼
        Modèle local via Ollama (llama3, etc.)
                           │
                           ▼
          Réponse structurée (API FastAPI + UI Streamlit)
