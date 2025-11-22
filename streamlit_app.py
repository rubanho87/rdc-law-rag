"""
Interface Streamlit pour l'assistant juridique RDC-Law-RAG.

Cette app :
- affiche une zone de saisie pour la question juridique ;
- envoie la question à l'API FastAPI (POST /ask) ;
- affiche la réponse de l'assistant ;
- montre le contexte juridique utilisé (extraits de lois).
"""

import textwrap
import requests
import streamlit as st


def call_api(question: str, api_url: str) -> dict:
    """
    Appelle l'endpoint /ask de l'API avec la question de l'utilisateur.

    Retourne le JSON (dict) ou lève une exception si problème.
    """
    payload = {"question": question}
    response = requests.post(api_url, json=payload, timeout=120)
    response.raise_for_status()
    return response.json()


def main():
    # -------------------------------------------------
    # Configuration de la page
    # -------------------------------------------------
    st.set_page_config(
        page_title="RDC-Law-RAG - Assistant juridique",
        page_icon="⚖️",
        layout="wide",
    )

    # CSS léger pour donner un air plus pro
    st.markdown(
        """
        <style>
        .main {
            background-color: #f8fafc;
        }
        .big-title {
            font-size: 2.1rem;
            font-weight: 700;
            margin-bottom: 0.1rem;
        }
        .sub-title {
            font-size: 0.95rem;
            color: #4b5563;
            margin-bottom: 1.2rem;
        }
        .question-box textarea {
            font-size: 0.95rem !important;
        }
        .stMarkdown p {
            font-size: 0.95rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

        # -------------------------------------------------
    # Sidebar : infos, réglages
    # -------------------------------------------------
    st.sidebar.title("⚙️ Paramètres")

    # URL de l'API (local par défaut)
    default_api_url = "http://127.0.0.1:8000/ask"
    api_url = st.sidebar.text_input(
        "URL de l'API",
        value=default_api_url,
        help="URL de l'API FastAPI /ask (en local ou déployée).",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        """
        **À utiliser pour :**
        - Tester des cas concrets (travail, famille, pénal…)
        - Préparer des recherches ou des formations
        - Sensibiliser sur les risques juridiques

        ⚠️ Ne remplace pas un conseil d'avocat.
        """
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("👨‍💻 Projet : **RDC-Law-RAG**")

    # -------------------------------------------------
    # En-tête
    # -------------------------------------------------
    st.markdown(
        """
        <div>
            <div class="big-title">⚖️ RDC-Law-RAG – Assistant juridique pour le droit congolais</div>
            <div class="sub-title">
                Cet assistant utilise les <b>codes et lois de la RDC</b> indexés dans une base vectorielle (ChromaDB)
                et un <b>modèle local</b> via Ollama pour fournir des explications générales en français simple.<br>
                <b>Il ne remplace pas</b> un avocat ni un juriste professionnel.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # -------------------------------------------------
    # Layout principal
    # -------------------------------------------------
    col_left, col_right = st.columns([1.7, 1.3])

    # -------------------- Colonne gauche --------------------
    with col_left:
        st.subheader("Posez votre question juridique")

        # Type d'utilisateur
        user_type = st.selectbox(
            "Vous êtes :",
            ["Citoyen / particulier", "Entreprise / organisation", "Étudiant en droit", "Autre"],
        )

        # Domaine ciblé (juste un hint envoyé dans la question pour l'instant)
        domain_hint = st.multiselect(
            "Domaines de droit à privilégier (optionnel) :",
            ["Droit du travail", "Droit pénal", "Droit de la famille", "Droit foncier", "Droit numérique"],
            help="Permet d'orienter la recherche, sans filtrer strictement les textes.",
        )

        st.markdown('<div class="question-box">', unsafe_allow_html=True)
        question = st.text_area(
            "Question (en français) :",
            placeholder="Exemple : Mon employeur ne me paie pas depuis trois mois, quels sont mes droits ?",
            height=150,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        analyse_clicked = st.button("🔍 Analyser ma question", type="primary")

        if analyse_clicked:
            if not question.strip():
                st.warning("Veuillez saisir une question.")
            elif not api_url.strip():
                st.error("L'URL de l'API est vide. Vérifiez la configuration dans la barre latérale.")
            else:
                # Préparer une question enrichie avec le contexte utilisateur
                enriched_question_parts = [question.strip()]
                if user_type:
                    enriched_question_parts.append(f"(Profil utilisateur : {user_type}.)")
                if domain_hint:
                    enriched_question_parts.append(
                        "Domaines de droit à privilégier : " + ", ".join(domain_hint) + "."
                    )
                enriched_question = " ".join(enriched_question_parts)

                with st.spinner("Analyse de votre question et recherche dans les lois de la RDC..."):
                    try:
                        data = call_api(enriched_question, api_url.strip())
                    except Exception as e:
                        st.error(f"Erreur lors de l'appel à l'API : {e}")
                    else:
                        answer = data.get("answer", "")
                        st.subheader("🧾 Réponse de l'assistant")

                        # Messages contextuels selon le type d'utilisateur
                        if user_type == "Entreprise / organisation":
                            st.info(
                                "🧩 Contexte : la réponse est interprétée comme une situation liée à une entreprise ou une organisation."
                            )
                        elif user_type == "Étudiant en droit":
                            st.info(
                                "📚 Cette réponse peut servir de base de réflexion, mais vérifiez toujours les textes complets et la jurisprudence."
                            )

                        st.markdown(answer, unsafe_allow_html=True)

                        # Sauvegarde du contexte dans la session
                        st.session_state["last_context"] = data.get("context", [])
                        st.session_state.setdefault("history", []).insert(
                            0, question.strip()
                        )

        # Historique très simple (en bas à gauche)
        st.markdown("---")
        st.markdown("### 🕒 Historique récent")
        history = st.session_state.get("history", [])[:5]
        if not history:
            st.caption("Aucune question pour l'instant.")
        else:
            for q in history:
                st.caption(f"• {q}")

    # -------------------- Colonne droite --------------------
    with col_right:
        st.subheader("📚 Contexte juridique utilisé")

        context_chunks = st.session_state.get("last_context", [])

        if not context_chunks:
            st.write(
                "Aucun contexte disponible pour l'instant. Posez d'abord une question pour voir "
                "les extraits de lois utilisés."
            )
        else:
            for idx, ch in enumerate(context_chunks, start=1):
                code_label = ch.get("code_label", ch.get("code", "?"))
                file = ch.get("file", "?")
                page = ch.get("page", "?")
                raw_text = ch.get("text", "")

                short_preview = textwrap.shorten(
                    raw_text.replace("\n", " "), width=260, placeholder="..."
                )

                with st.expander(f"[{idx}] {code_label} — p. {page}"):
                    st.markdown(f"**Source :** `{file}`, page **{page}**")
                    st.markdown("**Extrait complet :**")
                    st.write(raw_text)
                    st.caption(f"Résumé : {short_preview}")

        st.markdown("---")
        st.subheader("ℹ️ À propos")
        st.markdown(
            """
            - Ce prototype fonctionne avec une base vectorielle **ChromaDB** et un modèle local via **Ollama**.
            - Il sert à **expliquer** les textes, pas à trancher un litige ou remplacer un avocat.
            - Pour toute décision importante, rapprochez-vous d’un **avocat** ou d’un **juriste**.
            """
        )

    # -------------------------------------------------
    # Petit footer
    # -------------------------------------------------
    st.markdown("---")
    st.caption(
        "RDC-Law-RAG • Assistant juridique expérimental – Merci de vérifier systématiquement les informations auprès des textes officiels et des professionnels du droit."
    )


if __name__ == "__main__":
    main()
