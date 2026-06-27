from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from fpdf import FPDF

from app_streamlit.config import DEFAULT_EMBEDDING_MODEL, DEFAULT_LLM_MODELS, REPORTS_DIR, ensure_dirs
from app_streamlit.enaho_data import (
    available_modules,
    dataset_overview,
    download_all_modules,
    generate_category_mean_chart,
    generate_domain_mean_chart,
    generate_food_home_department_chart,
    generate_department_mean_chart,
    generate_households_department_chart,
    generate_poverty_chart,
    generate_income_domain_chart,
    households_by_department,
    mean_by_domain,
    poverty_distribution,
    read_module_metadata,
    search_sumaria_variables,
    sumaria_variable_catalog,
)
from app_streamlit.llm_client import chat_completion
from app_streamlit.vector_db import semantic_search


def buscar_documentacion(
    pregunta: str,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    top_k: int = 5,
) -> list[dict]:
    return semantic_search(pregunta, model_name=embedding_model, top_k=top_k)


def generar_resumen(
    tema: str,
    model: str = DEFAULT_LLM_MODELS[0],
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    top_k: int = 6,
) -> str:
    sources = buscar_documentacion(tema, embedding_model=embedding_model, top_k=top_k)
    context = "\n\n".join(
        f"Fuente: {row['source']} pagina {row['page_start']}\n{row['text']}" for row in sources
    )
    prompt = f"""Genera un resumen tecnico sobre: {tema}

Contexto:
{context}

El resumen debe incluir ideas principales, utilidad para ENAHO 2025 y fuentes consultadas."""
    return chat_completion(
        prompt=prompt,
        model=model,
        system="Resume documentacion tecnica ENAHO con rigor y sin inventar datos.",
        max_tokens=900,
    )


def generar_reporte_pdf(contenido: str, titulo: str = "Reporte ENAHO 2025") -> Path:
    ensure_dirs()
    filename = f"reporte_enaho_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    path = REPORTS_DIR / filename
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.multi_cell(0, 8, titulo)
    pdf.ln(3)
    pdf.set_font("Helvetica", size=10)
    safe_text = contenido.encode("latin-1", errors="replace").decode("latin-1")
    pdf.multi_cell(0, 5, safe_text)
    pdf.output(str(path))
    return path


def analizar_sumaria_2024() -> str:
    overview = dataset_overview()
    poverty = poverty_distribution()
    income = mean_by_domain("inghog2d").head(5)
    lines = [
        "Analisis tabular ENAHO 2024 - Modulo 34 Sumaria",
        f"Filas: {overview['rows']:,}",
        f"Ingreso promedio ponderado del hogar (inghog2d): {overview['mean_income']:.2f}",
        f"Gasto promedio ponderado del hogar (gashog2d): {overview['mean_expense']:.2f}",
        "",
        "Distribucion de pobreza ponderada:",
    ]
    for _, row in poverty.iterrows():
        lines.append(f"- {row['categoria']}: {row['share']:.1%}")
    lines.append("")
    lines.append("Dominios con mayor ingreso promedio ponderado:")
    for _, row in income.iterrows():
        lines.append(f"- {row['dominio_nombre']}: {row['mean_inghog2d']:.2f}")
    return "\n".join(lines)


def generar_grafico_ingresos() -> tuple[str, Path]:
    path, df = generate_income_domain_chart("inghog2d")
    top = df.iloc[0]
    text = (
        "Grafico generado: ingreso promedio ponderado del hogar por dominio. "
        f"El mayor promedio aparece en {top['dominio_nombre']} con {top['mean_inghog2d']:.2f}."
    )
    return text, path


def generar_grafico_variable_por_dominio(variable: str) -> tuple[str, Path]:
    path, df = generate_domain_mean_chart(variable)
    value_col = f"mean_{variable}"
    top = df.iloc[0]
    label = {
        "inghog2d": "ingreso promedio ponderado del hogar",
        "gashog2d": "gasto promedio ponderado del hogar",
    }.get(variable, f"promedio ponderado de {variable}")
    text = f"Grafico generado: {label} por dominio. El mayor promedio aparece en {top['dominio_nombre']} con {top[value_col]:.2f}."
    return text, path


def generar_grafico_pobreza() -> tuple[str, Path]:
    path, df = generate_poverty_chart()
    poor_share = df.loc[df["categoria"].isin(["Pobre extremo", "Pobre no extremo"]), "share"].sum()
    return f"Grafico generado: distribucion ponderada de pobreza. Pobreza total estimada: {poor_share:.1%}.", path


def generar_grafico_hogares_departamento() -> tuple[str, Path]:
    path, df = generate_households_department_chart()
    top = df.iloc[0]
    total = df["hogares_expandidos"].sum()
    text = (
        "Grafico generado: total de hogares expandidos por departamento usando factor07 de la Sumaria 2024. "
        f"Total nacional expandido: {total:,.0f} hogares. Mayor valor: {top['departamento']} con {top['hogares_expandidos']:,.0f} hogares."
    )
    return text, path


def generar_grafico_alimentos_hogar_departamento() -> tuple[str, Path]:
    path, df = generate_food_home_department_chart()
    value_col = "mean_gru11hd"
    top = df.iloc[0]
    text = (
        "Grafico generado: gasto promedio ponderado en alimentos dentro del hogar por departamento. "
        "Variable usada: GRU11HD (Grupo 1: Alimentos dentro del hogar - Gasto). "
        "Ponderador: factor07. "
        f"Mayor promedio: {top['departamento']} con {top[value_col]:,.2f}."
    )
    return text, path


def generar_grafico_promedio_departamento(variable: str, label: str | None = None) -> tuple[str, Path]:
    variable = variable.lower()
    title = f"ENAHO 2024: promedio ponderado de {label or variable} por departamento"
    path, df = generate_department_mean_chart(variable, title=title)
    value_col = f"mean_{variable}"
    top = df.iloc[0]
    text = (
        f"Grafico generado: promedio ponderado de {label or variable} por departamento. "
        f"Variable usada: {variable.upper()}. Ponderador: factor07. "
        f"Mayor promedio: {top['departamento']} con {top[value_col]:,.2f}."
    )
    return text, path


def generar_grafico_promedio_dominio(variable: str, label: str | None = None) -> tuple[str, Path]:
    variable = variable.lower()
    path, df = generate_domain_mean_chart(variable)
    value_col = f"mean_{variable}"
    top = df.iloc[0]
    text = (
        f"Grafico generado: promedio ponderado de {label or variable} por macrozona/dominio. "
        f"Variable usada: {variable.upper()}. Ponderador: factor07. "
        f"Mayor promedio: {top['dominio_nombre']} con {top[value_col]:,.2f}."
    )
    return text, path


def generar_grafico_promedio_por_categoria(
    variable: str,
    category: str,
    label: str | None = None,
    monthly: bool = False,
) -> tuple[str, Path]:
    variable = variable.lower()
    category = category.lower()
    divide_by = 12 if monthly else None
    path, df = generate_category_mean_chart(variable, category, divide_by=divide_by)
    value_col = f"mean_{variable}"
    top = df.sort_values(value_col, ascending=False).iloc[0]
    period = "mensual" if monthly else "anual"
    text = (
        f"Grafico de barras generado con datos tabulares ENAHO 2024: promedio ponderado {period} de {label or variable} por {category}. "
        f"Variable usada: {variable.upper()}. Grupo: {category.upper()}. Ponderador: factor07. "
        f"Mayor promedio: {top['categoria']} con {top[value_col]:,.2f}."
    )
    return text, path


def catalogar_modulos_2024() -> str:
    df = available_modules()
    downloaded = int(df["downloaded"].sum())
    total = len(df)
    lines = [f"Catalogo ENAHO 2024 anual: {downloaded}/{total} modulos descargados.", ""]
    for _, row in df.iterrows():
        status = "descargado" if row["downloaded"] else "pendiente"
        lines.append(f"- Modulo {row['module']}: {row['name']} ({status})")
    return "\n".join(lines)


def describir_modulo_2024(modulo: str) -> str:
    meta = read_module_metadata(modulo)
    lines = [f"Metadatos ENAHO 2024 modulo {modulo}:"]
    for _, row in meta.iterrows():
        lines.append(f"- Archivo: {row['file']} | filas: {row['rows']} | columnas: {row['columns']}")
        if row.get("column_names"):
            lines.append(f"  Primeras columnas: {row['column_names']}")
    return "\n".join(lines)


def _extract_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return {}


def _wants_chart(text: str) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in ["grafico", "gráfico", "chart", "visualiza", "visualizar", "plot", "barra", "barras"])


def _forced_chart_action(instruccion: str) -> dict | None:
    text = instruccion.lower()
    if not _wants_chart(text):
        return None
    if "pobre" in text and ("salud" in text or "gasto" in text or "monto" in text or "promedio" in text):
        return {
            "action": "graph_sumaria_category_mean",
            "module": "34",
            "query": instruccion,
            "variable": None,
            "category": "pobreza",
            "monthly": "mensual" in text or "mes" in text,
            "reason": "Regla dura: el usuario pidio un monto/promedio por nivel de pobreza; pobreza es agrupador, no metrica.",
        }
    if "alimento" in text and "hogar" in text and "depart" in text:
        return {
            "action": "graph_food_home_department",
            "module": "34",
            "query": "GRU11HD alimentos dentro del hogar gasto promedio departamento factor07 ubigeo sumaria ENAHO",
            "reason": "Regla dura: el usuario pidio grafico de gasto promedio en alimentos dentro del hogar por departamento.",
        }
    if "hogar" in text and ("depart" in text or "ubigeo" in text or "factor07" in text):
        return {
            "action": "graph_households_department",
            "module": "34",
            "query": "ubigeo factor07 hogares departamento sumaria ENAHO",
            "reason": "Regla dura: el usuario pidio un grafico de hogares por departamento/factor07.",
        }
    if "depart" in text:
        return {
            "action": "graph_sumaria_department_mean",
            "module": "34",
            "query": instruccion,
            "variable": None,
            "reason": "Regla dura: el usuario pidio grafico por departamento; se debe usar ubigeo y una variable real de Sumaria.",
        }
    if "macro" in text or "dominio" in text:
        return {
            "action": "graph_sumaria_domain_mean",
            "module": "34",
            "query": instruccion,
            "variable": None,
            "reason": "Regla dura: el usuario pidio grafico por macrozona/dominio; se debe usar dominio y una variable real de Sumaria.",
        }
    if "pobre" in text:
        return {
            "action": "graph_poverty",
            "module": "34",
            "query": "pobreza factor07 sumaria ENAHO",
            "reason": "Regla dura: el usuario pidio un grafico de pobreza.",
        }
    if "gasto" in text:
        return {
            "action": "graph_expense_domain",
            "module": "34",
            "query": "gasto hogar dominio sumaria ENAHO",
            "reason": "Regla dura: el usuario pidio un grafico de gasto.",
        }
    if "ingreso" in text or "sueldo" in text or "renta" in text:
        return {
            "action": "graph_income_domain",
            "module": "34",
            "query": "ingreso hogar dominio sumaria ENAHO",
            "reason": "Regla dura: el usuario pidio un grafico de ingreso.",
        }
    return {
        "action": "graph_sumaria_department_mean",
        "module": "34",
        "query": instruccion,
        "variable": None,
        "reason": "Regla dura: el usuario pidio un grafico; se intentara elegir una variable real de Sumaria.",
    }


def _enforce_chart_request(instruccion: str, plan: dict) -> dict:
    forced = _forced_chart_action(instruccion)
    if not forced:
        return plan
    planned_action = plan.get("action")
    if planned_action in {"graph_sumaria_department_mean", "graph_sumaria_domain_mean"}:
        return plan
    if forced.get("action") != "graph_sumaria_department_mean" and planned_action != forced.get("action"):
        forced["llm_original_action"] = planned_action
        forced["llm_original_reason"] = plan.get("reason")
        return forced
    if not str(planned_action).startswith("graph_"):
        forced["llm_original_action"] = planned_action
        forced["llm_original_reason"] = plan.get("reason")
        return forced
    return plan


def _doc_context(sources: list[dict]) -> str:
    return "\n\n".join(
        f"Fuente {idx}: {row['source']} pagina {row['page_start']} distancia {row['distance']:.4f}\n{row['text'][:900]}"
        for idx, row in enumerate(sources, start=1)
    )


def planificar_agente(
    instruccion: str,
    sources: list[dict],
    model: str = DEFAULT_LLM_MODELS[0],
) -> dict:
    catalogo = available_modules()[["module", "name", "downloaded", "data_files"]].to_string(index=False)
    variable_candidates = search_sumaria_variables(instruccion, limit=15)
    candidates_text = variable_candidates[["variable", "label", "score"]].to_string(index=False) if not variable_candidates.empty else "Sin candidatos por busqueda textual."
    prompt = f"""Eres el planificador de un agente ENAHO.
Debes leer la pregunta, usar el contexto documental recuperado y decidir una sola herramienta.

Pregunta del usuario:
{instruccion}

Contexto documental recuperado:
{_doc_context(sources)}

Catalogo local de modulos ENAHO 2024 anual:
{catalogo}

Variables candidatas encontradas en las etiquetas reales de la Sumaria 2024:
{candidates_text}

Herramientas disponibles:
- graph_income_domain: grafico de ingreso promedio ponderado del hogar por dominio. Usa Sumaria 2024, variable inghog2d.
- graph_expense_domain: grafico de gasto promedio ponderado del hogar por dominio. Usa Sumaria 2024, variable gashog2d.
- graph_poverty: grafico de distribucion de pobreza. Usa Sumaria 2024, variable pobreza.
- graph_households_department: grafico de total de hogares por departamento. Usa Sumaria 2024, ubigeo y factor07.
- graph_food_home_department: grafico de gasto promedio en alimentos dentro del hogar por departamento. Usa Sumaria 2024, GRU11HD, ubigeo y factor07.
- graph_sumaria_department_mean: grafico generico de promedio ponderado por departamento. Requiere variable de Sumaria, usa ubigeo y factor07.
- graph_sumaria_domain_mean: grafico generico de promedio ponderado por macrozona/dominio. Requiere variable de Sumaria, usa dominio y factor07.
- graph_sumaria_category_mean: grafico generico de promedio ponderado de una variable por categoria. Requiere variable y category, usa factor07.
- analyze_sumaria: resumen tabular de ingreso, gasto y pobreza. Usa Sumaria 2024.
- module_metadata: inspecciona metadatos de un modulo. Requiere module, por ejemplo "05".
- catalog_modules: lista modulos descargados.
- documentation_answer: responde con documentacion RAG si no hace falta grafico ni tabla.
- pdf_report: genera un PDF basado en documentacion.

Reglas:
- Si el usuario pide grafico/chart/visualizacion, elige una herramienta graph_*.
- Si menciona pobreza, elige graph_poverty si pide grafico; si no, analyze_sumaria.
- Si pide hogares por departamento usando factor07, elige graph_households_department.
- Si pide gasto promedio en alimentos dentro del hogar por departamento, elige graph_food_home_department.
- Si pide un grafico por departamento de una variable que aparece en las variables candidatas, elige graph_sumaria_department_mean y coloca "variable".
- Si pide un grafico por macrozona o dominio de una variable candidata, elige graph_sumaria_domain_mean y coloca "variable".
- Si pide gasto/monto/promedio por nivel de pobreza, elige graph_sumaria_category_mean con category="pobreza" y variable de gasto correspondiente. Si dice mensual, coloca monthly=true.
- Si menciona ingreso por dominio/region/area geografica, elige graph_income_domain.
- Si menciona gasto por dominio/region/area geografica, elige graph_expense_domain.
- Si pregunta por empleo, trabajador familiar, ocupacion o remuneracion, usa documentacion para explicar y sugiere modulo 05 si pide datos.
- Devuelve solo JSON valido, sin markdown.

Formato JSON:
{{
  "action": "graph_income_domain|graph_expense_domain|graph_poverty|graph_households_department|graph_food_home_department|graph_sumaria_department_mean|graph_sumaria_domain_mean|graph_sumaria_category_mean|analyze_sumaria|module_metadata|catalog_modules|documentation_answer|pdf_report",
  "module": "05|34|...|null",
  "variable": "nombre_variable_o_null",
  "category": "pobreza|otra_categoria_o_null",
  "monthly": true,
  "query": "consulta documental refinada para RAG",
  "reason": "razon breve de decision"
}}
"""
    raw = chat_completion(
        prompt=prompt,
        model=model,
        system="Planifica herramientas para un agente ENAHO y responde JSON valido.",
        temperature=0.1,
        max_tokens=1200,
    )
    plan = _extract_json(raw)
    if not plan:
        text = instruccion.lower()
        if "alimento" in text and "hogar" in text and "depart" in text and ("graf" in text or "chart" in text):
            plan = {"action": "graph_food_home_department", "module": "34", "query": "GRU11HD alimentos dentro del hogar gasto promedio departamento factor07 ubigeo sumaria ENAHO", "reason": "fallback por alimentos hogar departamento"}
        elif "hogar" in text and "depart" in text and ("graf" in text or "chart" in text):
            plan = {"action": "graph_households_department", "module": "34", "query": "ubigeo factor07 hogares departamento sumaria ENAHO", "reason": "fallback por hogares departamento"}
        elif "pobre" in text and ("graf" in text or "chart" in text):
            plan = {"action": "graph_poverty", "module": "34", "query": "variable pobreza sumaria ENAHO", "reason": "fallback por pobreza y grafico"}
        elif "gasto" in text and ("graf" in text or "chart" in text):
            plan = {"action": "graph_expense_domain", "module": "34", "query": "gasto hogar dominio sumaria ENAHO", "reason": "fallback por gasto y grafico"}
        elif "graf" in text or "chart" in text:
            plan = {"action": "graph_income_domain", "module": "34", "query": "ingreso hogar dominio sumaria ENAHO", "reason": "fallback por grafico"}
        else:
            plan = {"action": "documentation_answer", "module": None, "query": instruccion, "reason": "fallback documental"}
    return _enforce_chart_request(instruccion, plan)


def _resolve_sumaria_variable(plan: dict, instruccion: str) -> tuple[str | None, str | None]:
    variable = plan.get("variable")
    if variable:
        catalog = sumaria_variable_catalog()
        row = catalog[catalog["variable"] == str(variable).lower()]
        if not row.empty:
            return str(row.iloc[0]["variable"]), str(row.iloc[0]["label"])
    candidates = search_sumaria_variables(instruccion, limit=1)
    if candidates.empty:
        return None, None
    return str(candidates.iloc[0]["variable"]), str(candidates.iloc[0]["label"])


def _resolve_sumaria_metric_variable(plan: dict, instruccion: str, category: str | None = None) -> tuple[str | None, str | None]:
    variable = plan.get("variable")
    category = (category or "").lower()
    excluded = {category, "pobreza", "pobrezav", "linea", "linpe", "factor07", "ubigeo", "dominio", "hogar"}
    if variable and str(variable).lower() not in excluded:
        catalog = sumaria_variable_catalog()
        row = catalog[catalog["variable"] == str(variable).lower()]
        if not row.empty:
            return str(row.iloc[0]["variable"]), str(row.iloc[0]["label"])
    candidates = search_sumaria_variables(instruccion, limit=20)
    if candidates.empty:
        return None, None
    candidates = candidates[~candidates["variable"].isin(excluded)]
    if "salud" in instruccion.lower():
        health = candidates[candidates["label"].str.contains("salud", case=False, na=False)]
        gasto = health[health["label"].str.contains("gasto", case=False, na=False)]
        if not gasto.empty:
            return str(gasto.iloc[0]["variable"]), str(gasto.iloc[0]["label"])
        if not health.empty:
            return str(health.iloc[0]["variable"]), str(health.iloc[0]["label"])
    if candidates.empty:
        return None, None
    return str(candidates.iloc[0]["variable"]), str(candidates.iloc[0]["label"])


def _sintetizar_respuesta_agente(
    instruccion: str,
    plan: dict,
    tool_output: str,
    sources: list[dict],
    model: str,
) -> str:
    prompt = f"""Usuario pidio:
{instruccion}

Plan ejecutado:
{json.dumps(plan, ensure_ascii=False)}

Resultado de herramienta:
{tool_output}

Fuentes documentales recuperadas:
{_doc_context(sources)}

Redacta la respuesta final en espanol:
- Explica brevemente que hizo el agente.
- Si el resultado de herramienta dice "grafico de barras", no lo llames grafico de lineas.
- Si uso datos tabulares, menciona que la fuente tabular ejecutada es ENAHO 2024/Sumaria 2024, aunque la documentacion PDF sea 2025.
- Si hay fuentes documentales utiles, citalas como Fuente N, pagina X.
- No inventes variables fuera del resultado de herramienta/contexto.
"""
    return chat_completion(
        prompt=prompt,
        model=model,
        system="Eres un agente ENAHO que combina RAG documental y herramientas tabulares. Responde claro y verificable.",
        max_tokens=1400,
    )


def ejecutar_agente_inteligente(
    instruccion: str,
    model: str = DEFAULT_LLM_MODELS[0],
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> dict:
    trace = []
    initial_sources = buscar_documentacion(instruccion, embedding_model=embedding_model, top_k=5)
    trace.append("Recupere documentacion relevante con ChromaDB para entender variables/modulos.")
    plan = planificar_agente(instruccion, initial_sources, model=model)
    action = plan.get("action", "documentation_answer")
    trace.append(f"Plan del LLM: {action}. Motivo: {plan.get('reason', 'sin motivo devuelto')}")

    file_path: str | None = None
    tool_output = ""
    if action == "graph_income_domain":
        tool_output, path = generar_grafico_variable_por_dominio("inghog2d")
        file_path = str(path)
    elif action == "graph_expense_domain":
        tool_output, path = generar_grafico_variable_por_dominio("gashog2d")
        file_path = str(path)
    elif action == "graph_poverty":
        tool_output, path = generar_grafico_pobreza()
        file_path = str(path)
    elif action == "graph_households_department":
        tool_output, path = generar_grafico_hogares_departamento()
        file_path = str(path)
    elif action == "graph_food_home_department":
        tool_output, path = generar_grafico_alimentos_hogar_departamento()
        file_path = str(path)
    elif action == "graph_sumaria_department_mean":
        variable, label = _resolve_sumaria_variable(plan, instruccion)
        if not variable:
            raise ValueError("El agente no pudo identificar una variable de Sumaria para graficar. Reformula indicando la variable o concepto.")
        tool_output, path = generar_grafico_promedio_departamento(variable, label=label)
        file_path = str(path)
    elif action == "graph_sumaria_domain_mean":
        variable, label = _resolve_sumaria_variable(plan, instruccion)
        if not variable:
            raise ValueError("El agente no pudo identificar una variable de Sumaria para graficar. Reformula indicando la variable o concepto.")
        tool_output, path = generar_grafico_promedio_dominio(variable, label=label)
        file_path = str(path)
    elif action == "graph_sumaria_category_mean":
        category = str(plan.get("category") or "pobreza").lower()
        variable, label = _resolve_sumaria_metric_variable(plan, instruccion, category=category)
        monthly = bool(plan.get("monthly")) or "mensual" in instruccion.lower() or "mes" in instruccion.lower()
        if not variable:
            raise ValueError("El agente no pudo identificar una variable de Sumaria para graficar. Reformula indicando la variable o concepto.")
        tool_output, path = generar_grafico_promedio_por_categoria(variable, category, label=label, monthly=monthly)
        file_path = str(path)
    elif action == "analyze_sumaria":
        tool_output = analizar_sumaria_2024()
    elif action == "module_metadata":
        module = str(plan.get("module") or "05")
        tool_output = describir_modulo_2024(module)
    elif action == "catalog_modules":
        tool_output = catalogar_modulos_2024()
    elif action == "pdf_report":
        tool_output = generar_resumen(plan.get("query") or instruccion, model=model, embedding_model=embedding_model)
        file_path = str(generar_reporte_pdf(tool_output))
    else:
        refined_query = plan.get("query") or instruccion
        sources = buscar_documentacion(refined_query, embedding_model=embedding_model, top_k=5)
        answer = _sintetizar_respuesta_agente(instruccion, plan, "Consulta documental sin herramienta tabular.", sources, model)
        return {"tool": "documentation_answer", "answer": answer, "file": None, "sources": sources, "trace": trace, "plan": plan}

    trace.append("Ejecute la herramienta seleccionada y prepare el resultado final.")
    answer = _sintetizar_respuesta_agente(instruccion, plan, tool_output, initial_sources, model)
    return {"tool": action, "answer": answer, "file": file_path, "sources": initial_sources, "trace": trace, "plan": plan}


def ejecutar_agente(
    instruccion: str,
    model: str = DEFAULT_LLM_MODELS[0],
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> dict:
    return ejecutar_agente_inteligente(instruccion, model=model, embedding_model=embedding_model)


def ejecutar_agente_legacy(
    instruccion: str,
    model: str = DEFAULT_LLM_MODELS[0],
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> dict:
    text = instruccion.lower()
    if "descarga todos" in text or "descargar todos" in text or "todos los modulos" in text:
        df = download_all_modules(force=False)
        ok = int((df["status"] == "ok").sum())
        return {"tool": "download_all_modules", "answer": f"Descarga/extraccion completada: {ok}/{len(df)} modulos OK.\n\n{df.to_string(index=False)}", "file": None}
    if "catalog" in text or "modulos" in text:
        return {"tool": "catalogar_modulos_2024", "answer": catalogar_modulos_2024(), "file": None}
    if "modulo 05" in text or "módulo 05" in text:
        return {"tool": "describir_modulo_2024", "answer": describir_modulo_2024("05"), "file": None}
    if "graf" in text or "chart" in text or "gráfico" in text:
        answer, chart_path = generar_grafico_ingresos()
        return {"tool": "generar_grafico_ingresos", "answer": answer, "file": str(chart_path)}
    if "sumaria 2024" in text or "pobreza" in text or "ingreso" in text or "gasto" in text:
        return {"tool": "analizar_sumaria_2024", "answer": analizar_sumaria_2024(), "file": None}
    if "pdf" in text or "reporte" in text:
        resumen = generar_resumen(instruccion, model=model, embedding_model=embedding_model)
        pdf_path = generar_reporte_pdf(resumen)
        return {"tool": "generar_reporte_pdf", "answer": resumen, "file": str(pdf_path)}
    if "resumen" in text or "resume" in text or "resumir" in text:
        resumen = generar_resumen(instruccion, model=model, embedding_model=embedding_model)
        return {"tool": "generar_resumen", "answer": resumen, "file": None}

    results = buscar_documentacion(instruccion, embedding_model=embedding_model)
    answer = "\n\n".join(
        f"{idx}. {row['source']} pagina {row['page_start']} distancia {row['distance']:.4f}\n{row['text'][:500]}"
        for idx, row in enumerate(results, start=1)
    )
    return {"tool": "buscar_documentacion", "answer": answer, "file": None}
