# Asistente Inteligente ENAHO 2025

Sistema RAG con agente y dashboard Streamlit para consultar documentacion tecnica de ENAHO 2025.

## Caso De Uso

El proyecto usa dos documentos oficiales:

- `Diccionario_2025.pdf` con 381 paginas.
- `Sumaria_2025-12g.pdf` con 35 paginas.

El corpus tiene 416 paginas, por lo que cumple el requisito minimo de 50 paginas de contenido.

## Stack

- Python 3.11.
- `uv` + `.venv`.
- Streamlit para dashboard.
- ChromaDB como base vectorial.
- `sentence-transformers` para embeddings.
- OpenCode Go como proveedor LLM multi-modelo.
- `fpdf2` para reportes PDF.
- `pyreadstat` para leer archivos SPSS `.sav` de ENAHO.
- `matplotlib` para graficos generados por el agente.

## Modelos

Embeddings comparados:

- `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- `intfloat/multilingual-e5-small`

LLMs usados mediante OpenCode Go:

- `deepseek-v4-flash`
- `kimi-k2.7-code`

## Configuracion

Crear entorno e instalar dependencias:

```bash
uv venv .venv --python 3.11
uv pip install -r requirements.txt
```

Crear `.env` local usando `.env.example` como plantilla:

```bash
OPENCODE_API_KEY=your_key_here
OPENCODE_BASE_URL=https://opencode.ai/zen/go/v1
OPENCODE_MODEL_FAST=deepseek-v4-flash
OPENCODE_MODEL_STRONG=kimi-k2.7-code
HF_TOKEN=your_hf_token_here
```

No subir `.env` a Git.

## Ejecucion

Construir chunks:

```bash
.venv/bin/python -m app_streamlit.ingest
```

Construir ChromaDB:

```bash
.venv/bin/python -m app_streamlit.vector_db
```

Probar recuperacion:

```bash
.venv/bin/python -m app_streamlit.rag
```

Levantar dashboard:

```bash
.venv/bin/streamlit run app_streamlit/app.py
```

## Chunking Y Evaluacion

Configuracion productiva:

- `chunk_size=800`
- `overlap=150`
- `top_k=5`

Configuraciones comparadas:

- `chunk_size=500`, `overlap=100`
- `chunk_size=1000`, `overlap=200`

Evaluacion RAG:

- Comparar `top_k=3`, `top_k=5`, `top_k=8`.
- Revisar distancia coseno de fuentes recuperadas.
- Evaluar calidad de respuesta: precision, relevancia, citas y ausencia de alucinaciones.

## Como Funciona El RAG

El RAG no es solo una busqueda directa por similitud. El flujo implementado es:

1. El LLM reformula la pregunta del usuario en 3 a 5 consultas tecnicas.
2. Se ejecuta recuperacion semantica en ChromaDB sobre los documentos PDF.
3. Se ejecuta busqueda lexica exacta para nombres de variables como `FACTOR07`, `GRU11HD`, `POBREZA`, etc.
4. Si la pregunta parece referirse a variables de Sumaria, se consulta tambien el catalogo estructurado extraido del `.sav` real.
5. Se fusionan fuentes, se priorizan coincidencias exactas y documentos de Sumaria cuando corresponde.
6. El LLM responde usando contexto documental, variables candidatas y fuentes.

Esto combina tres niveles:

- Documentacion PDF: definiciones y metodologia.
- ChromaDB: recuperacion semantica de fragmentos.
- Catalogo estructurado `.sav`: nombres y etiquetas reales de variables tabulares.

Limitacion conocida: las tablas PDF no siempre se extraen perfectamente. Por eso el catalogo estructurado del `.sav` se usa como evidencia primaria para nombres de variables, y los PDFs se usan como evidencia metodologica.

## Agente

Herramientas implementadas:

- `buscar_documentacion()` recupera chunks relevantes desde ChromaDB.
- `generar_resumen()` crea resumen tecnico con LLM.
- `generar_reporte_pdf()` exporta un reporte descargable.
- `analizar_sumaria_2024()` calcula indicadores tabulares con Sumaria ENAHO 2024.
- `generar_grafico_ingresos()` genera un grafico PNG de ingreso promedio por dominio.

El agente usa un flujo de decision en tres pasos:

1. Recupera documentacion relevante con ChromaDB para entender variables, modulos y definiciones.
2. Usa el LLM para planificar una herramienta: grafico, analisis tabular, metadatos de modulo, catalogo o respuesta documental.
3. Ejecuta la herramienta y sintetiza una respuesta final con fuentes y, si corresponde, grafico en la interfaz.

Ejemplo recomendado para la demo del agente:

```txt
Genera un grafico de ingresos por dominio con la Sumaria ENAHO 2024
```

Este ejemplo usa datos tabulares reales, no solo la documentacion RAG.

Otros ejemplos:

```txt
Haz un grafico de pobreza con datos reales de ENAHO
```

```txt
Quiero visualizar el gasto promedio por dominio
```

```txt
Hazme un grafico de total de hogares por departamento usando factor07 de la sumaria
```

```txt
Genera un grafico de gasto promedio en alimentos dentro del hogar por departamento, ponderalo por factor de expansion
```

```txt
Como identifico trabajadores familiares no remunerados y que modulo debo usar?
```

## Datos Tabulares

Se integra ENAHO 2024 anual, ultimo año anual disponible en los metadatos del paquete R `enaho` al momento de la implementacion. El paquete no contiene CSVs completos; provee funciones y metadatos para descargar bases desde el portal de Microdatos INEI.

Dataset descargado por la app:

- Encuesta: ENAHO.
- Año: 2024 anual.
- Codigo INEI: `966`.
- Modulo: `34` Sumarias.
- Archivo preferido: `Sumaria-2024-12g.sav`.

Los datos tabulares se descargan en `data/enaho_tabular/`, carpeta ignorada por Git.

Adicionalmente, el proyecto puede descargar todos los módulos disponibles de ENAHO 2024 anual desde el endpoint SPSS del INEI. En esta implementación se descargaron 30 módulos disponibles; los módulos `29` y `124` no respondieron para el anual 2024 en el endpoint usado. El tamaño local extraído aproximado es 2.9 GB, por lo que no debe versionarse.

Para MacBook M2 con 16 GB RAM, la regla es no cargar todos los módulos completos a memoria. Las herramientas leen solo metadatos o columnas específicas con `pyreadstat`.

No se requieren embeddings más grandes para los datos tabulares. Los embeddings se usan para documentación PDF; las bases `.sav` se consultan con herramientas analíticas determinísticas.

## Dashboard

La app Streamlit permite:

- Subir documentos PDF adicionales.
- Hacer preguntas sobre ENAHO 2025.
- Ver fuentes recuperadas con pagina y distancia.
- Seleccionar modelo LLM.
- Interactuar con el agente.
- Generar reportes PDF.
- Descargar/cargar Sumaria 2024 y visualizar pobreza/ingresos por dominio.
- Descargar/inspeccionar todos los módulos ENAHO 2024 disponibles.

## Seguridad

- Las API keys se leen desde `.env` o variables de entorno.
- `.env`, `.venv`, `vectorstore/`, `reports/` y `data/processed/` estan ignorados por Git.
- No se deben pegar claves en notebooks, README, codigo fuente, capturas ni demos.
