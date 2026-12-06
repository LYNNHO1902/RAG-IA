
import time
import streamlit as st

from rag_pipeline import generate_answer


# ============================================================
# CONFIGURATION STREAMLIT
# ============================================================

st.set_page_config(
    page_title="FitCoach AI",
    page_icon="💪",
    layout="centered"
)


# ============================================================
# INITIALISATION DE LA SESSION
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("💪 FitCoach AI")

    st.write(
        "Assistant intelligent spécialisé en musculation "
        "et entraînement en résistance."
    )

    st.divider()

    st.subheader("Configuration")

    top_k = st.slider(
        "Nombre de passages récupérés",
        min_value=1,
        max_value=10,
        value=5
    )

    st.caption(
        "Nombre de passages documentaires transmis au LLM."
    )

    st.divider()

    if st.button(
        "🗑️ Nouvelle conversation",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.caption("FitCoach AI · RAG · ChromaDB · Groq")


# ============================================================
# HEADER
# ============================================================

st.title("💪 FitCoach")

st.markdown(
    """
    Pose tes questions sur la musculation, l'hypertrophie,
    la force et l'entraînement en résistance.

    Les réponses s'appuient sur une base documentaire scientifique.
    """
)

st.divider()


# ============================================================
# AFFICHAGE DE L'HISTORIQUE
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Affichage des sources pour les réponses de l'assistant
        if message["role"] == "assistant":

            if message.get("sources"):

                with st.expander("📚 Sources documentaires"):

                    for index, source in enumerate(
                        message["sources"],
                        start=1
                    ):

                        similarity = source["similarity"] * 100

                        st.markdown(
                            f"**Source {index} : "
                            f"{source['section']}**"
                        )

                        st.progress(
                            min(
                                max(source["similarity"], 0.0),
                                1.0
                            )
                        )

                        st.caption(
                            f"Similarité : {similarity:.2f}%"
                        )

                        st.caption(
                            f"Document : {source['document_id']}"
                        )

            if message.get("metrics"):

                metrics = message["metrics"]

                with st.expander("⚙️ Informations techniques"):

                    st.write(
                        f"Temps de traitement : "
                        f"{metrics['elapsed']:.2f} secondes"
                    )

                    if metrics.get("usage"):

                        st.write(
                            f"Tokens utilisés : "
                            f"{metrics['usage']['total_tokens']}"
                        )

                        st.write(
                            f"Tokens en entrée : "
                            f"{metrics['usage']['prompt_tokens']}"
                        )

                        st.write(
                            f"Tokens en sortie : "
                            f"{metrics['usage']['completion_tokens']}"
                        )


# ============================================================
# ZONE DE SAISIE
# ============================================================

question = st.chat_input(
    "Pose ta question sur l'entraînement..."
)


# ============================================================
# TRAITEMENT DE LA QUESTION
# ============================================================

if question:

    # Affichage immédiat de la question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Génération de la réponse
    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Analyse des documents et génération de la réponse..."
            ):

                start_time = time.perf_counter()

                result = generate_answer(
                    question,
                    top_k=top_k
                )

                elapsed = time.perf_counter() - start_time

            answer = result["answer"]

            st.markdown(answer)

            # Sources documentaires
            if result["sources"]:

                with st.expander("📚 Sources documentaires"):

                    for index, source in enumerate(
                        result["sources"],
                        start=1
                    ):

                        similarity = source["similarity"] * 100

                        st.markdown(
                            f"**Source {index} : "
                            f"{source['section']}**"
                        )

                        st.progress(
                            min(
                                max(source["similarity"], 0.0),
                                1.0
                            )
                        )

                        st.caption(
                            f"Similarité : {similarity:.2f}%"
                        )

                        st.caption(
                            f"Document : {source['document_id']}"
                        )

            # Informations techniques
            with st.expander("⚙️ Informations techniques"):

                st.write(
                    f"Temps de traitement : {elapsed:.2f} secondes"
                )

                if result["usage"]:

                    usage = result["usage"]

                    st.write(
                        f"Tokens utilisés : {usage['total_tokens']}"
                    )

                    st.write(
                        f"Tokens en entrée : {usage['prompt_tokens']}"
                    )

                    st.write(
                        f"Tokens en sortie : {usage['completion_tokens']}"
                    )

            # Sauvegarde de la réponse dans l'historique
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": result["sources"],
                "metrics": {
                    "elapsed": elapsed,
                    "usage": result["usage"]
                }
            })

        except Exception as error:

            error_message = (
                "Une erreur est survenue pendant le traitement "
                "de ta question. Vérifie la configuration "
                "et les logs de l'application."
            )

            st.error(error_message)

            st.exception(error)

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message
            })
