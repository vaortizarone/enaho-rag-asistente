from __future__ import annotations

import json
import re
from dataclasses import dataclass

import pandas as pd

from app_streamlit.config import DEFAULT_EMBEDDING_MODEL, DEFAULT_LLM_MODELS, DEFAULT_TOP_K
from app_streamlit.enaho_data import search_sumaria_variables
from app_streamlit.ingest import read_chunks
from app_streamlit.llm_client import chat_completion
from app_streamlit.vector_db import semantic_search


@dataclass(frozen=True)
class RagResponse:
    answer: str
    sources: list[dict]
    queries: list[str]
    variable_candidates: list[dict]


SYSTEM_PROMPT = """Eres un asistente tecnico especializado en documentacion ENAHO 2025.
Responde en espanol, con precision y sin inventar informacion.
Usa el contexto recuperado y el catalogo estructurado de variables cuando este disponible.
Si el contexto no alcanza, dilo claramente.
Incluye referencias breves a fuente y pagina cuando sea posible."""


def build_context(sources: list[dict]) -> str:
    blocks = []
    for index, source in enumerate(sources, start=1):
        blocks.append(
            "\n".join(
                [
                    f"[Fuente {index}] {source['source']} pagina {source['page_start']} distancia {source['distance']:.4f}",
                    source["text"],
                ]
            )
        )
    return "\n\n".join(blocks)


def variable_context(candidates: list[dict]) -> str:
    if not candidates:
        return "No se encontraron variables candidatas en el catalogo estructurado de Sumaria."
    lines = ["Variables candidatas del catalogo estructurado de Sumaria 2024:"]
    for idx, row in enumerate(candidates, start=1):
        lines.append(
            f"[{idx}] {str(row.get('variable', '')).upper()}: {row.get('label', '')} "
            f"(score={row.get('score', '')})"
        )
    return "\n".join(lines)


def get_variable_candidates(question: str, queries: list[str], limit: int = 8) -> list[dict]:
    frames = []
    for query in [question, *queries]:
        try:
            frame = search_sumaria_variables(query, limit=limit)
        except Exception:
            continue
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return []
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values("score", ascending=False).drop_duplicates("variable")
    return merged.head(limit).to_dict(orient="records")


def _extract_json_list(text: str) -> list[str]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", text, flags=re.DOTALL)
        if not match:
            return []
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []
    if isinstance(data, list):
        return [str(item).strip() for item in data if str(item).strip()]
    return []


def expand_query(question: str, model: str = DEFAULT_LLM_MODELS[0]) -> list[str]:
    prompt = f"""Convierte la pregunta del usuario en consultas tecnicas para buscar en el diccionario ENAHO.

Pregunta:
{question}

Objetivo:
- Incluir sinonimos tecnicos y nombres probables de variables/categorias.
- Si el usuario usa un concepto general, traducelo a terminos del cuestionario ENAHO.
- No respondas la pregunta; solo genera consultas de busqueda.

Ejemplos de expansion:
- trabajador dependiente -> empleado, obrero, patrono, ocupacion principal, categoria ocupacional, P507, P510, P511A, RUC, contrato
- trabajador familiar no remunerado -> trabajador familiar no remunerado, P555, categoria ocupacional, empleo e ingresos
- pobreza -> pobreza, linea de pobreza, factor07, sumaria, gasto per capita

Devuelve solo un JSON array de 3 a 5 strings.
"""
    raw = chat_completion(
        prompt=prompt,
        model=model,
        system="Eres un experto en busqueda documental ENAHO. Devuelve solo JSON valido.",
        temperature=0.1,
        max_tokens=900,
    )
    queries = _extract_json_list(raw)
    if not queries:
        queries = [question]
    if question not in queries:
        queries.insert(0, question)
    return queries[:5]


def multi_query_search(
    queries: list[str],
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict]:
    seen: set[str] = set()
    rows: list[dict] = []
    per_query_k = max(2, min(top_k, 4))
    for query in queries:
        for row in lexical_search(query, limit=3):
            row_id = row["id"]
            if row_id in seen:
                continue
            seen.add(row_id)
            rows.append(row)
        for row in semantic_search(query, model_name=embedding_model, top_k=per_query_k):
            row_id = row["id"]
            if row_id in seen:
                continue
            seen.add(row_id)
            row = dict(row)
            row["query"] = query
            rows.append(row)
    rows.sort(key=lambda item: (item.get("rank_group", 1), item["distance"]))
    return rows[:top_k]


def lexical_search(query: str, limit: int = 3) -> list[dict]:
    query_lower = query.lower()
    tokens = [token.lower() for token in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{2,}", query)]
    variable_tokens = [token for token in tokens if any(char.isdigit() for char in token) or token.isupper()]
    important = set(tokens + variable_tokens)
    if not important:
        return []

    scored = []
    for chunk in read_chunks():
        text_lower = chunk.text.lower()
        score = 0
        for token in important:
            if token in text_lower:
                score += 3 if token in variable_tokens else 1
        if query_lower in text_lower:
            score += 5
        source_lower = chunk.source.lower()
        if "sumaria" in source_lower and any(term in query_lower for term in ["factor07", "factor", "expansion", "expansión", "ponder", "hogar"]):
            score += 8
        if "sumaria" in source_lower and "factor07" in text_lower:
            score += 8
        if score:
            scored.append((score, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    rows = []
    for score, chunk in scored[:limit]:
        rows.append(
            {
                "id": chunk.chunk_id,
                "text": chunk.text,
                "distance": 0.0,
                "source": chunk.source,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "doc_id": chunk.doc_id,
                "query": query,
                "rank_group": 0,
                "lexical_score": score,
            }
        )
    return rows


def answer_question(
    question: str,
    model: str = DEFAULT_LLM_MODELS[0],
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    top_k: int = DEFAULT_TOP_K,
) -> RagResponse:
    queries = expand_query(question, model=model)
    variable_candidates = get_variable_candidates(question, queries)
    sources = multi_query_search(queries, embedding_model=embedding_model, top_k=top_k)
    context = build_context(sources)
    variables = variable_context(variable_candidates)
    prompt = f"""Pregunta del usuario:
{question}

Consultas tecnicas usadas para recuperar contexto:
{json.dumps(queries, ensure_ascii=False, indent=2)}

Catalogo estructurado de variables:
{variables}

Contexto recuperado:
{context}

Instrucciones:
- Responde con una explicacion clara y concisa.
- Si el catalogo estructurado contiene una variable candidata directamente relevante, usala como evidencia primaria para nombres/etiquetas de variables.
- Cita fuentes como (Fuente 1, pagina X) cuando uses informacion del contexto.
- Si usas inferencia conceptual, separala de lo que dice explicitamente la documentacion.
- Si hay ambiguedad, indica que se debe revisar la documentacion original.
"""
    answer = chat_completion(prompt=prompt, model=model, system=SYSTEM_PROMPT)
    return RagResponse(answer=answer, sources=sources, queries=queries, variable_candidates=variable_candidates)


if __name__ == "__main__":
    rows = semantic_search("Que contiene la documentacion sumaria ENAHO 2025?", top_k=3)
    for row in rows:
        print(row["source"], row["page_start"], round(row["distance"], 4), row["text"][:120])
