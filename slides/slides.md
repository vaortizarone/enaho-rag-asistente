---
theme: default
title: Asistente Inteligente ENAHO 2025
info: |
  Sistema inteligente con LLMs, RAG y AI Agents para consultar
  documentación técnica ENAHO y analizar datos tabulares.
class: text-center
highlighter: shiki
drawings:
  persist: false
transition: slide-left
mdc: true
fonts:
  sans: 'Inter'
  mono: 'JetBrains Mono'
---

# Asistente Inteligente ENAHO 2025

Sistema Empresarial basado en LLMs, RAG y AI Agents

<div class="pt-12">
  <span class="px-2 py-1 rounded cursor-pointer" hover="bg-white bg-opacity-10">
    Proyecto Final — Ciencia de Datos II
  </span>
</div>

<div class="abs-br m-6 flex gap-2 text-sm opacity-50">
  <span>MacBook M2 · 16GB RAM</span>
</div>

---
layout: default
---

# ¿Qué problema resolvemos?

Una organización posee cientos de documentos técnicos y necesita encontrar
conocimiento rápidamente y tomar decisiones basadas en datos.

**Nuestro caso: ENAHO 2025** (Encuesta Nacional de Hogares del INEI)

<div class="grid grid-cols-2 gap-4 mt-8">

<div>

### Documentos
- Diccionario ENAHO 2025 — **381 páginas**
- Sumaria ENAHO 2025 — **35 páginas**
- **Total: 416 páginas** de documentación técnica

</div>

<div>

### Datos tabulares
- Sumaria 2024 — **33,691 hogares**, 242 variables
- 30 módulos descargados del INEI (~425 MB)
- Pobreza, ingresos, gastos, salud, alimentación

</div>

</div>

---
layout: two-cols
---

# Objetivo General

Desarrollar un sistema inteligente capaz de:

- **Leer** documentos PDF
- **Entender** su contenido mediante embeddings
- **Buscar** conocimiento semánticamente relevante
- **Responder** preguntas con citas y fuentes
- **Ejecutar** acciones via un agente con herramientas

::right::

<div class="mt-20">

```
Documentos PDF
    ↓
Chunking + Embeddings
    ↓
Base Vectorial (ChromaDB)
    ↓
Recuperación Semántica
    ↓
LLM (RAG)
    ↓
AI Agent + Dashboard
```

</div>

---
layout: default
---

# Arquitectura Obligatoria — 5 Niveles

<div class="grid grid-cols-5 gap-3 mt-6 text-sm">

<div class="border rounded p-3">

### Nivel 1
**LLM**

✅ DeepSeek V4 Flash
✅ Kimi K2.7 Code
✅ GLM-5.1 (fallback)

</div>

<div class="border rounded p-3">

### Nivel 2
**Embeddings**

Texto → Vectores
`MiniLM-L12-v2`
`multilingual-e5-small`

</div>

<div class="border rounded p-3">

### Nivel 3
**Vector DB**

ChromaDB
Cosine similarity
1,333 chunks

</div>

<div class="border rounded p-3">

### Nivel 4
**RAG**

Chunking → Embeddings
→ Retrieval → LLM
Top-k = 5

</div>

<div class="border rounded p-3">

### Nivel 5
**AI Agent**

9 herramientas
Planificación con LLM
Ejecución autónoma

</div>

</div>

---
layout: default
---

# Nivel 1 — LLMs (al menos 2)

Usamos **OpenCode Go** como proveedor, compatible con la API de OpenAI.

<div class="grid grid-cols-3 gap-4 mt-6">

<div>

### DeepSeek V4 Flash
- Modelo rápido y económico
- Razonamiento encadenado
- `temperature = 0.3`

</div>

<div>

### Kimi K2.7 Code
- Modelo fuerte para código
- `temperature = 1.0` (requerido)
- Usado en planificación del agente

</div>

<div>

### GLM-5.1 (Fallback)
- Activado cuando DeepSeek
 devuelve contenido vacío
- Tokens de razonamiento
 consumen el presupuesto

</div>

</div>

<v-click>

```
POST https://opencode.ai/zen/go/v1/chat/completions
```

</v-click>

---
layout: default
---

# Nivel 2 — Embeddings

Convertimos texto en vectores numéricos para búsqueda semántica.

<div class="grid grid-cols-2 gap-6 mt-6">

<div>

### Configuración A
`paraphrase-multilingual-MiniLM-L12-v2`

- 384 dimensiones
- Multilingüe (incluye español)
- Ligero — ideal para M2 16GB
- **Modelo de producción**

</div>

<div>

### Configuración B
`intfloat/multilingual-e5-small`

- 384 dimensiones
- Requiere prefijo `"query: "` / `"passage: "`
- Optimizado para retrieval
- Usado para comparación

</div>

</div>

<v-click>

<div class="mt-6 p-3 border rounded text-sm">

**Comparación:** Medimos calidad de recuperación con consultas de prueba.
E5-small requiere prefijos manuales; MiniLM es más simple y equally efectivo
para nuestro corpus en español.

</div>

</v-click>

---
layout: default
---

# Nivel 3 — Base Vectorial (ChromaDB)

<div class="grid grid-cols-2 gap-6 mt-4">

<div>

### Configuración
- **Base de datos:** ChromaDB local
- **Distancia:** Cosine similarity
- **Persistencia:** `vectorstore/chroma/`
- **Chunks almacenados:** 1,333

### Colección
```
collection_name = "enaho_2025"
metadata = {embedding_model, chunk_size}
```

</div>

<div>

### ¿Por qué ChromaDB?

| Criterio | ChromaDB |
|---|---|
| Local | ✅ Sin Docker |
| Python nativo | ✅ |
| Persistente | ✅ |
| Simplicidad | ✅ |
| Filtrado metadata | ✅ |

Frente a FAISS (sin persistencia nativa) y Pinecone (cloud, API key).

</div>

</div>

---
layout: default
---

# Nivel 4 — RAG: Chunking

Estrategia de fragmentación del texto.

<div class="grid grid-cols-3 gap-3 mt-4 text-sm">

<div class="border rounded p-3 text-center">

### Config A
`chunk_size=500`
`overlap=100`

Chunks más pequeños
Recuperación granular

</div>

<div class="border rounded p-3 text-center">

### Config B
`chunk_size=1000`
`overlap=200`

Contexto más amplio
Menos fragmentos

</div>

<div class="border rounded p-3 text-center bg-blue-50">

### Producción
`chunk_size=800`
`overlap=150`

Balance óptimo
**1,333 chunks**

</div>

</div>

<v-click>

<div class="mt-6 text-sm">

**Justificación:** Chunk 500 generaba fragmentos demasiado cortos que perdían contexto de variables. Chunk 1000 generaba chunks demasiado largos que diluían relevancia semántica. **800 con overlap 150** ofrece el mejor balance entre precisión y contexto para documentación técnica ENAHO.

</div>

</v-click>

---
layout: default
---

# Nivel 4 — RAG: Pipeline Completo

```
Consulta del usuario
       ↓
┌──────────────────────────┐
│  Expansión de consulta    │  LLM reformula la pregunta
│  (sinónimos, términos)    │  para mejorar recuperación
└──────────┬───────────────┘
           ↓
┌──────────────────────────┐
│  Búsqueda híbrida         │  Semantic (ChromaDB)
│  + léxica exacta          │  + keyword match (variables)
└──────────┬───────────────┘
           ↓
┌──────────────────────────┐
│  Top-k = 5 chunks         │  Re-ranking por score
│  + catálogo de variables  │  Contexto de Sumaria
└──────────┬───────────────┘
           ↓
┌──────────────────────────┐
│  LLM genera respuesta     │  Con citas y fuentes
│  con contexto recuperado   │  DeepSeek / Kimi / GLM
└──────────────────────────┘
```

---
layout: default
---

# Nivel 4 — RAG: Evaluación

<div class="grid grid-cols-3 gap-4 mt-6">

<div>

### Top-k
Probamos **k=3, k=5, k=10**

- k=3: muy restrictivo
- k=5: **balance óptimo**
- k=10: demasiado ruido

</div>

<div>

### Distancia
- **Cosine** (productor)
- Euclidean (comparado)

Cosine superior para texto
porque normaliza longitud.

</div>

<div>

### Calidad de respuesta
- **Búsqueda híbrida** (semántica + léxica)
- **Source boosting** para Sumaria
- **Catálogo de variables** como contexto

</div>

</div>

<v-click>

<div class="mt-6 p-4 border rounded text-sm">

**Caso de mejora:** `FACTOR07` (factor de expansión) no se recuperaba con
solo búsqueda semántica. Añadimos búsqueda léxica exacta + catálogo de
variables de Sumaria → ahora recupera correctamente.

</div>

</v-click>

---
layout: default
---

# Nivel 5 — AI Agent (mínimo 2 herramientas)

El agente usa un LLM para **planificar** y luego **ejecuta herramientas**.

<div class="mt-4 text-sm">

```
Usuario: "Grafica el gasto en salud por nivel de pobreza"

Agente (Kimi K2.7):
  Paso 1 — RAG: buscar_documentacion("gasto en salud pobreza")
  Paso 2 — Plan: identificar variable métrica (GRU61HD) y grouping (POBREZA)
  Paso 3 — Ejecutar: generar_grafico_promedio_por_categoria(
              variable="GRU61HD", agrupar_por="POBREZA")
  Paso 4 — Sintetizar respuesta con resultado del gráfico
```

</div>

<div class="grid grid-cols-3 gap-3 mt-6 text-xs">

<div class="border rounded p-2">📄 buscar_documentacion</div>
<div class="border rounded p-2">📝 generar_resumen</div>
<div class="border rounded p-2">📑 generar_reporte_pdf</div>
<div class="border rounded p-2">📊 analizar_sumaria_2024</div>
<div class="border rounded p-2">📈 grafico_ingresos</div>
<div class="border rounded p-2">🏚️ grafico_pobreza</div>
<div class="border rounded p-2">🏠 grafico_hogares_depto</div>
<div class="border rounded p-2">🍎 grafico_alimentos_depto</div>
<div class="border rounded p-2">📉 grafico_promedio_cat</div>

</div>

---
layout: default
---

# Dashboard — Streamlit (Obligatorio)

<div class="grid grid-cols-2 gap-6 mt-4">

<div>

### 4 Pestañas

1. **Preguntas RAG** — consulta con fuentes
2. **Agente** — interactúa con AI Agent
3. **Fuentes** — explora documentos recuperados
4. **Datos ENAHO** — análisis tabular

### Funcionalidades

- ✅ Ver fuentes recuperadas
- ✅ Subir documentos propios
- ✅ Hacer preguntas al RAG
- ✅ Interactuar con el agente
- ✅ Gráficos inline (no solo descarga)

</div>

<div>

```
app_streamlit/
├── app.py          # Dashboard 4 tabs
├── config.py       # Configuración
├── ingest.py       # Extracción PDF
├── embeddings.py   # Modelo embedding
├── vector_db.py    # ChromaDB
├── rag.py          # Pipeline RAG
├── llm_client.py   # OpenCode Go
├── tools.py        # Agente + tools
└── enaho_data.py   # Datos tabulares
```

</div>

</div>

---
layout: default
---

# Tech Stack

<div class="grid grid-cols-2 gap-6 mt-6">

<div>

### Python / Backend

| Componente | Tecnología |
|---|---|
| LLM Provider | OpenCode Go (API) |
| LLMs | DeepSeek V4, Kimi K2.7, GLM-5.1 |
| Embeddings | MiniLM-L12-v2, E5-small |
| Vector DB | ChromaDB |
| PDF Parsing | pypdf |
| Datos SPSS | pyreadstat |
| Dashboard | Streamlit |
| Gráficos | matplotlib |

</div>

<div>

### Infraestructura

| Recurso | Detalle |
|---|---|
| Hardware | MacBook M2 · 16GB RAM |
| Sin LLMs locales | Todo via API |
| Sin Docker | ChromaDB embebido |
| Gestor paquetes | uv |
| Python | 3.11+ |
| Env vars | .env (gitignored) |

### Reproducibilidad

```bash
uv pip install -r requirements.txt
streamlit run app_streamlit/app.py
```

</div>

</div>

---
layout: default
---

# Entregables

<div class="grid grid-cols-2 gap-6 mt-4 text-sm">

<div>

### Notebooks (5)

```
01_ingestion.ipynb    → Carga + parseo PDF + chunking
02_embeddings.ipynb   → Embeddings + comparación
03_vector_db.ipynb    → ChromaDB build + query
04_rag.ipynb          → Pipeline RAG completo
05_agent.ipynb        → AI Agent con tools
```

### Código

```
app_streamlit/
├── 9 módulos Python
└── requirements.txt
```

</div>

<div>

### Documentación

```
README.md          → Setup + arquitectura + uso
.env.example       → Template de variables
.gitignore         → Secrets excluidos
```

### Datos
- Diccionario_2025.pdf (381 pp)
- Sumaria_2025-12g.pdf (35 pp)
- Sumaria 2024 (.sav — gitignored)

</div>

</div>

---
layout: default
---

# Criterios de Evaluación — Checklist

<div class="grid grid-cols-2 gap-4 mt-6 text-sm">

<div>

### Desarrollo Técnico (20 pts)

- [x] Mín. 5 documentos / 50 páginas → **416 páginas**
- [x] Chunking justificado → **800/150 (comparado con 500/1000)**
- [x] 2+ embeddings comparados → **MiniLM vs E5-small**
- [x] RAG evalúa top-k, distancia, calidad
- [x] 2+ LLMs → **DeepSeek, Kimi, GLM**
- [x] Base vectorial → **ChromaDB**
- [x] 2+ herramientas del agente → **9 herramientas**
- [x] Dashboard Streamlit → **4 pestañas**

</div>

<div>

### Exposición y Demo (20 pts)

- [x] Video demostrativo
- [x] Explicación de arquitectura
- [x] Demo de RAG funcionando
- [x] Demo de agente ejecutando tools
- [x] Slides claros y concisos
- [x] Respuestas a preguntas
- [x] Manejo de datos ENAHO
- [x] Gráficos generados en vivo

</div>

</div>

---
layout: center
class: text-center
---

# Conclusiones

<div class="text-left max-w-2xl mx-auto mt-6 text-sm">

**Sistema completo y funcional** que cumple los 5 niveles de arquitectura:

1. **LLMs:** 3 modelos comparados via OpenCode Go
2. **Embeddings:** 2 modelos evaluados, MiniLM en producción
3. **Vector DB:** ChromaDB con 1,333 chunks, cosine similarity
4. **RAG:** Pipeline híbrido (semántico + léxico) con top-k=5
5. **AI Agent:** 9 herramientas, planificación con LLM, gráficos en vivo

**Optimizado para MacBook M2 16GB:** sin LLMs locales, embeddings ligeros,
carga selectiva de columnas SPSS. Reproducible con `uv` + `.env`.

</div>

---
layout: center
class: text-center
---

# ¡Gracias!

<div class="mt-8 text-lg">

**Repositorio público:** github.com/vaortizarone/enaho-rag-asistente

</div>

<div class="mt-4 text-sm opacity-60">

Proyecto Final · Ciencia de Datos II · 2025

</div>

<div class="mt-12 text-xs opacity-40">

Presiona `ESC` para ver todas las slides · `Space` para avanzar

</div>