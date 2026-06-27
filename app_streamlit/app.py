from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app_streamlit.config import DEFAULT_EMBEDDING_MODEL, DEFAULT_LLM_MODELS, DEFAULT_TOP_K, PDF_FILES, UPLOADS_DIR
from app_streamlit.ingest import build_processed_files
from app_streamlit.llm_client import MissingApiKeyError
from app_streamlit.rag import answer_question
from app_streamlit.tools import ejecutar_agente
from app_streamlit.enaho_data import (
    available_modules,
    dataset_overview,
    download_all_modules,
    generate_income_domain_chart,
    mean_by_domain,
    poverty_distribution,
    read_module_metadata,
)
from app_streamlit.vector_db import build_collection, semantic_search


st.set_page_config(page_title="Asistente ENAHO 2025", page_icon="ENAHO", layout="wide")


@st.cache_resource(show_spinner=False)
def ensure_vectorstore():
    try:
        return semantic_search("ENAHO", top_k=1)
    except Exception:
        pages, chunks = build_processed_files()
        build_collection(chunks=chunks, reset=True)
        return {"pages": len(pages), "chunks": len(chunks)}


st.title("Asistente Inteligente ENAHO 2025")
st.caption("RAG + ChromaDB + OpenCode Go + agente con herramientas")

with st.sidebar:
    st.header("Configuracion")
    model = st.selectbox("LLM", DEFAULT_LLM_MODELS, index=0)
    embedding_model = st.selectbox("Embeddings", [DEFAULT_EMBEDDING_MODEL], index=0)
    top_k = st.slider("Top-k", min_value=3, max_value=8, value=DEFAULT_TOP_K)
    uploaded_files = st.file_uploader("Subir PDFs adicionales", type=["pdf"], accept_multiple_files=True)
    if uploaded_files:
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        for uploaded_file in uploaded_files:
            target = UPLOADS_DIR / uploaded_file.name
            target.write_bytes(uploaded_file.getbuffer())
        st.success(f"{len(uploaded_files)} archivo(s) cargado(s). Presiona reconstruir vector DB.")
    if st.button("Reconstruir vector DB"):
        with st.spinner("Extrayendo PDFs y creando ChromaDB..."):
            uploaded_paths = sorted(Path(UPLOADS_DIR).glob("*.pdf"))
            pages, chunks = build_processed_files(pdf_files=PDF_FILES + uploaded_paths)
            build_collection(model_name=embedding_model, chunks=chunks, reset=True)
            st.success(f"Listo: {len(pages)} paginas, {len(chunks)} chunks")

ensure_vectorstore()

tab_rag, tab_agent, tab_sources, tab_data = st.tabs(["Preguntas RAG", "Agente", "Fuentes", "Datos ENAHO"])

with tab_rag:
    question = st.text_area("Pregunta sobre ENAHO 2025", "Que contiene la documentacion sumaria ENAHO 2025?")
    if st.button("Responder", type="primary"):
        try:
            with st.spinner("Recuperando fuentes y consultando LLM..."):
                response = answer_question(question, model=model, embedding_model=embedding_model, top_k=top_k)
            st.subheader("Respuesta")
            st.write(response.answer)
            if response.queries:
                with st.expander("Consultas tecnicas generadas antes de buscar"):
                    for query in response.queries:
                        st.write(f"- {query}")
            if response.variable_candidates:
                with st.expander("Variables candidatas detectadas en Sumaria"):
                    st.dataframe(response.variable_candidates, use_container_width=True)
            st.subheader("Fuentes recuperadas")
            for source in response.sources:
                label = f"{source['source']} pagina {source['page_start']} distancia {source['distance']:.4f}"
                if source.get("query"):
                    label += f" | query: {source['query'][:45]}"
                with st.expander(label):
                    st.write(source["text"])
        except MissingApiKeyError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Error: {exc}")

with tab_agent:
    instruction = st.text_area("Instruccion para el agente", "Genera un grafico de ingresos por dominio con la Sumaria ENAHO 2024")
    if st.button("Ejecutar agente"):
        try:
            with st.spinner("Ejecutando herramienta..."):
                result = ejecutar_agente(instruction, model=model, embedding_model=embedding_model)
            st.info(f"Herramienta usada: {result['tool']}")
            if result.get("trace"):
                with st.expander("Pasos del agente", expanded=True):
                    for step in result["trace"]:
                        st.write(f"- {step}")
                    if result.get("plan"):
                        st.json(result["plan"])
            st.write(result["answer"])
            if result.get("file"):
                file_path = Path(result["file"])
                if file_path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    st.image(str(file_path), caption=file_path.name, use_container_width=True)
                with open(result["file"], "rb") as f:
                    label = "Descargar grafico" if file_path.suffix.lower() in {".png", ".jpg", ".jpeg"} else "Descargar archivo"
                    st.download_button(label, f, file_name=file_path.name)
            if result.get("sources"):
                with st.expander("Fuentes documentales consultadas"):
                    for source in result["sources"]:
                        st.markdown(f"**{source['source']} pagina {source['page_start']}** - distancia `{source['distance']:.4f}`")
                        st.write(source["text"][:1200])
        except MissingApiKeyError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Error: {exc}")

with tab_sources:
    source_query = st.text_input("Buscar fuentes", "variables de ingreso")
    if st.button("Buscar fuentes"):
        try:
            results = semantic_search(source_query, model_name=embedding_model, top_k=top_k)
            for row in results:
                with st.expander(f"{row['source']} pagina {row['page_start']} distancia {row['distance']:.4f}"):
                    st.write(row["text"])
        except Exception as exc:
            st.error(f"Error: {exc}")

with tab_data:
    st.subheader("ENAHO 2024 - Modulo 34 Sumaria")
    st.caption("Datos descargados desde el portal de Microdatos INEI usando metadatos del paquete R `enaho`.")
    if st.button("Descargar/cargar Sumaria 2024"):
        with st.spinner("Descargando o leyendo Sumaria 2024..."):
            overview = dataset_overview()
        st.success(f"Dataset listo: {overview['rows']:,} filas")
        st.json(overview)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Distribucion de pobreza"):
            st.dataframe(poverty_distribution(), use_container_width=True)
    with col2:
        if st.button("Ingreso por dominio"):
            df_income = mean_by_domain("inghog2d")
            st.dataframe(df_income, use_container_width=True)
            chart_path, _ = generate_income_domain_chart("inghog2d")
            st.image(str(chart_path), caption="Ingreso promedio ponderado por dominio")

    st.divider()
    st.subheader("Todos los modulos ENAHO 2024 anual")
    st.caption("Descarga comprimida estimada: ~425 MB. Los archivos quedan en `data/enaho_tabular/` y no se suben a Git.")
    if st.button("Ver catalogo de modulos"):
        st.dataframe(available_modules(), use_container_width=True)
    if st.button("Descargar todos los modulos 2024"):
        with st.spinner("Descargando y extrayendo todos los modulos disponibles. Puede tardar varios minutos..."):
            result = download_all_modules(force=False)
        st.dataframe(result, use_container_width=True)
    selected_module = st.selectbox("Inspeccionar modulo", ["05", "34", "01", "02", "03", "04", "07", "37", "77", "85"])
    if st.button("Leer metadatos del modulo"):
        with st.spinner("Descargando si falta y leyendo metadatos..."):
            st.dataframe(read_module_metadata(selected_module), use_container_width=True)
