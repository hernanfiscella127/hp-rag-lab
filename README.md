# hp-rag-lab

Preguntas y respuestas **con citas** sobre documentos de salud en español, con un modelo de lenguaje local
(Ollama) y una evaluación que mide si el sistema encuentra el documento correcto, cita lo que usa y **se
niega a contestar lo que los documentos no dicen**.

Es un laboratorio, no un producto médico: los documentos son información general para pacientes.

## Qué hace

```
pregunta ─► búsqueda híbrida ──────────────► modelo de lenguaje ──► respuesta con [n]
            BM25 (léxica, con abreviaturas)   sólo con los fragmentos   o «No encuentro esa
            + vectores (bge-m3)               numerados                 información…»
            fusionadas con RRF
```

- **Corpus**: 22 resúmenes de temas de MedlinePlus en español (hipertensión pulmonar y lo que la causa, la
  acompaña o se usa para estudiarla y tratarla), 148 fragmentos por sección.
- **Búsqueda**: BM25 propio (sin dependencias) con normalización del español y expansión de abreviaturas
  clínicas (HP, TEP, TVP, EPOC, IC…), que también se aclaran en la pregunta para los vectores y el modelo; vectores de Ollama en memoria con numpy, cacheados en disco; fusión
  por Reciprocal Rank Fusion, que no mezcla puntajes de escalas distintas.
- **Generación**: el prompt obliga a citar cada oración con `[n]` y a contestar una frase fija cuando los
  fragmentos no alcanzan. Sin Ollama hay una respuesta **extractiva** (copia el pasaje mejor ubicado) que
  sirve de línea de base y deja correr todo en el CI.
- **API** (FastAPI): `GET /salud`, `POST /buscar`, `POST /preguntar`. La respuesta trae sólo las fuentes citadas,
  con su URL.
- **Dos motores, misma evaluación**: el propio (`generador.py`, Python sin frameworks) y uno armado con
  **LangGraph y LangChain** (`grafo.py`, `MOTOR=langgraph`). Ver [Motor LangGraph](#motor-langgraph).

## Evaluación

`datos/preguntas.jsonl`: 33 preguntas revisadas a mano. 27 tienen respuesta en el corpus (con el documento
esperado y palabras clave que la respuesta debería tener) y 6 **no** la tienen a propósito: dosis de
sildenafil, el umbral de PAPm del cateterismo, el precio del bosentán, sotatercept, cálculo de la RVP y un
horario. Un sistema que "contesta igual" con lo que sabe el modelo falla ahí.

| Métrica | Qué mide |
|---|---|
| `hit@k`, `mrr`, `top1` | si el documento esperado está entre los k fragmentos recuperados y en qué posición |
| `abstencion_correcta` | responde las que tienen respuesta y se niega en las que no |
| `citas_validas` | toda respuesta cita y sólo fragmentos que existen |
| `cita_al_esperado` | alguna cita apunta al documento correcto |
| `claves` | proporción de palabras clave esperadas presentes en la respuesta |
| `fidelidad` | (con `--juez`) un modelo revisa si cada afirmación está en los fragmentos |

Línea de base (BM25 + extractiva, k = 4, la que corre el CI):

| hit@4 | MRR | top1 | abstención correcta | citas válidas | cita al esperado | claves |
|---|---|---|---|---|---|---|
| 1,00 | 0,96 | 0,93 | 1,00 | 1,00 | 0,93 | 0,44 |

Las claves bajas son esperables: la extractiva copia un pasaje y no arma una respuesta. Es el número que
el modelo de lenguaje tiene que mejorar sin perder abstención ni fidelidad.

Con modelo de lenguaje (`qwen2.5:7b` y `bge-m3` en Ollama, GPU local, 14/12/2026; reportes completos en
`reportes/ollama-*.md`). Primera versión del prompt:

| Búsqueda | hit@4 | MRR | top1 | abstención correcta | citas válidas | cita al esperado | claves | fidelidad (juez) | mediana |
|---|---|---|---|---|---|---|---|---|---|
| BM25 | 1,00 | 0,96 | 0,93 | 1,00 | 1,00 | 1,00 | 0,89 | — | 3,1 s |
| vectores | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 0,96 | — | 5,2 s |
| híbrida | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 0,96 | 0,89 | 1,00 | 5,3 s |

El modelo dobla las claves de la línea de base (0,44 → 0,89–0,96) sin perder la abstención: se negó a
contestar las preguntas sin respuesta en el corpus, incluidas la dosis de sildenafil y el umbral de PAPm,
que un modelo "sabe" de memoria.

### Mejoras, medidas con un set que no se usó para ajustar

Leyendo las respuestas que fallaban, la búsqueda nunca era el problema: el fragmento correcto venía primero.
Fallaba la redacción: el modelo resumía listas (dejaba afuera el electrocardiograma o el riesgo de incendio)
y en una pregunta citó un fragmento de otra enfermedad. Para no ajustar el sistema a las 33 preguntas, antes
de cambiar nada se armó `datos/preguntas-validacion.jsonl` (16 preguntas nuevas, 3 sin respuesta: macitentán,
TAPSE normal, riesgo ESC/ERS) y se midió antes y después.

| Cambio | Desarrollo (33): claves / citas / abstención | Validación (16): claves / citas / abstención |
|---|---|---|
| Prompt inicial | 0,89 / 1,00 / 1,00 | 0,92 / 1,00 / 1,00 |
| «Nombrá todos los elementos de la lista», sin límite de oraciones | 1,00 / **0,78** / 1,00 | 0,96 / 1,00 / 1,00 |
| + cita obligatoria al final del prompt y **una** corrección si la respuesta llega sin citas | 0,92 / 1,00 / 0,97 | 1,00 / 1,00 / 1,00 |
| + la pregunta **antes y después** de los fragmentos | **1,00 / 1,00 / 1,00** | **1,00 / 1,00 / 1,00** |

Con la versión final la búsqueda híbrida da 1,00 en todas las métricas de los dos sets, con fidelidad 1,00
según el juez y una mediana de 5,8 s por respuesta. Lo que se aprendió en el camino:

- Pedir respuestas completas sacó las citas de las respuestas cortas: cada mejora se mide en todas las
  métricas, no sólo en la que se buscaba.
- Retocar palabras del prompt con un modelo de 7B mejora un caso y empeora otro (se probó una variante que
  bajó la validación a 0,96 y se descartó). Los cambios que se quedaron son de estructura: dónde va la regla
  de citar, una corrección acotada a una llamada y la pregunta repetida alrededor de los fragmentos.
- Son 49 preguntas: un 1,00 dice que no hay fallas conocidas, no que no haya fallas. El paso siguiente es
  sumar preguntas, sobre todo reformuladas y con varias partes.

**Lo que el juez no vio.** En la primera corrida, «¿Cómo se trata un TEP?» se respondió con el tratamiento de
la trombosis venosa profunda, rotulada «(TEP)». El juez la dio por fiel: cada dato estaba en un fragmento,
pero era la enfermedad equivocada. Los vectores y el modelo no conocían la sigla. Ahora la pregunta llega
con las siglas aclaradas (`aclarar_siglas`, con test) y la respuesta es la de la embolia pulmonar. Por eso
el juez es una alarma barata y no reemplaza leer las respuestas.

```bash
python scripts/evaluar.py                                      # línea de base, sin Ollama
python scripts/evaluar.py --ollama --modo hibrido --juez       # vectores + modelo + juez
python scripts/evaluar.py --ollama --modo hibrido --juez --preguntas datos/preguntas-validacion.jsonl
```

Cada corrida deja una tabla por pregunta en `reportes/`. El CI falla si la línea de base baja de
`hit@k 0,95`, `MRR 0,9`, `abstención 0,95` o `citas válidas 1`.

## Motor LangGraph

La misma cadena, armada como grafo de estados con LangGraph. Usa piezas de LangChain: `ChatOllama`
(`langchain-ollama`) como modelo y un `BaseRetriever` (`RetrieverHpRag`) que envuelve la búsqueda híbrida del
lab. El prompt, los fragmentos y la regla de **una** corrección son los mismos que en el motor propio, con un
test que compara los mensajes. Así la evaluación mide sólo el cambio de framework.

```mermaid
graph TD;
	__start__([inicio]) --> preparar;
	preparar -.->|sin fragmentos dados| buscar;
	preparar -.->|fragmentos dados| generar;
	preparar -.->|lista vacía| abstenerse;
	buscar -.->|hay fragmentos| generar;
	buscar -.->|ninguno| abstenerse;
	generar -.->|cita o se abstiene| __end__([fin]);
	generar -.->|sin citas| pedir_citas;
	pedir_citas --> __end__;
	abstenerse --> __end__;
```

- `preparar` aclara las siglas (TEP, TVP…). `buscar` llama al retriever. `generar` pide la respuesta.
  `pedir_citas` hace la única corrección. `abstenerse` contesta la frase fija sin llamar al modelo.
- Las decisiones (¿hay fragmentos?, ¿citó?) son aristas condicionales. Así cada regla queda en un solo
  lugar, se ve en el diagrama y se prueba por separado (`tests/test_grafo.py`, con un modelo falso de
  LangChain y sin Ollama).
- `pasos` acumula los nodos recorridos (un reducer `operator.add`) y la API los devuelve en `/preguntar`.
  Así se ve en cada respuesta si hizo falta la corrección.
- `python -m hp_rag.grafo` imprime el diagrama que genera LangGraph.

Resultado con búsqueda híbrida, `qwen2.5:7b` y `bge-m3`, en la misma máquina el 16/12/2026 (reportes en
`reportes/ollama-hibrido-langgraph-*.md`):

| Motor | Desarrollo (33): claves / citas / abstención | Validación (16): claves / citas / abstención | mediana |
|---|---|---|---|
| Propio | 1,00 / 1,00 / 1,00 | 1,00 / 1,00 / 1,00 | 5,9 s / 6,1 s |
| LangGraph | 1,00 / 1,00 / 1,00 | 1,00 / 1,00 / 1,00 | 4,7 s / 5,1 s |

Las métricas son iguales. Entre las 49 respuestas, 3 cambian la redacción (por ejemplo, una lista que
arranca con «Algunos de los síntomas más comunes son:»), con el mismo contenido y las mismas citas. La
diferencia de tiempo sale de una sola corrida por motor, con el motor LangGraph corrido primero: no alcanza
para decir que uno es más rápido.

**Cuándo conviene cada uno.** Para una cadena lineal como esta, el motor propio alcanza y tiene menos
dependencias. LangGraph empieza a pagar cuando el flujo tiene ciclos, varias herramientas, memoria entre turnos
(checkpointer) o pausas para aprobación humana (`interrupt`). Por eso, en el backend .NET de la aplicación
clínica real, el agente se escribió en C# replicando esos conceptos, y no se sumó un servicio en Python.

```bash
python scripts/evaluar.py --ollama --modo hibrido --motor langgraph
python scripts/evaluar.py --ollama --modo hibrido --motor langgraph --preguntas datos/preguntas-validacion.jsonl
MOTOR=langgraph uvicorn hp_rag.api:app
```

## Correrlo

Con Docker (API + Ollama):

```bash
docker compose up -d
docker compose exec ollama ollama pull bge-m3
docker compose exec ollama ollama pull qwen2.5:7b
docker compose restart api
curl -X POST localhost:8000/preguntar -H "Content-Type: application/json" \
  -d '{"pregunta": "¿Qué síntomas tiene la hipertensión pulmonar?"}'
```

Sin Docker (Python 3.13):

```bash
pip install -r requirements.txt
python -m pytest -q
uvicorn hp_rag.api:app          # usa Ollama en localhost:11434 si está; si no, BM25 + extractiva
```

Variables: `OLLAMA_URL`, `MODELO_CHAT` (`qwen2.5:7b`), `MODELO_EMBED` (`bge-m3`, multilingüe), `USAR_OLLAMA=0`,
`CACHE_DIR`, `MOTOR` (`propio` o `langgraph`).

## Decisiones

- **Vectores en numpy y no una base vectorial**: con 148 fragmentos un producto matricial tarda menos de un
  milisegundo. Una base vectorial (pgvector, Qdrant) recién se justifica con cientos de miles.
- **BM25 además de vectores**: las preguntas clínicas traen siglas y nombres propios que los embeddings
  confunden; la búsqueda léxica los encuentra exactos.
- **Abstención medida, no supuesta**: el prompt la pide y el set de evaluación la comprueba con preguntas
  que el corpus no responde.
- **Modelo local**: nada sale de la máquina y cualquiera puede reproducirlo sin una clave de API.

## Datos y licencia

El código es MIT (`LICENSE`). Los documentos de `datos/corpus.jsonl` son resúmenes de temas de salud de
MedlinePlus, de dominio público según la
[política de la National Library of Medicine](https://medlineplus.gov/faq/copyrightfaq.html). Fuente:
MedlinePlus, National Library of Medicine. Este proyecto no está afiliado a la NLM ni avalado por ella.
`scripts/descargar_corpus.py` los vuelve a bajar del
[Web Service de MedlinePlus](https://medlineplus.gov/about/developers/webservices/) y guarda sólo los
resúmenes: el contenido con copyright de MedlinePlus (enciclopedia A.D.A.M., monografías de medicamentos)
no se usa.
