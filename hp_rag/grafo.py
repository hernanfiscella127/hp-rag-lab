"""La misma cadena de RAG armada como grafo de LangGraph, con piezas de LangChain.

Es el motor `langgraph` (variable MOTOR). Usa el mismo prompt, la misma búsqueda y la misma regla de una sola
corrección que el motor propio (generador.GeneradorOllama), para que la evaluación compare sólo el framework.

    START ─► preparar ─┬─ (sin fragmentos dados) ─► buscar ─┐
                       └─ (fragmentos dados) ───────────────┤
                                                             ├─ ninguno ─► abstenerse ─► END
                                                             └─ alguno ──► generar ─┬─ cita o se abstiene ─► END
                                                                                    └─ sin citas ─► pedir_citas ─► END

- `buscar` llama a un retriever de LangChain (RetrieverHpRag) que envuelve al buscador híbrido del lab.
- El modelo es cualquier chat model de LangChain: ChatOllama en uso, uno falso en los tests.
- `pasos` acumula los nodos recorridos: queda en la respuesta y en la API, y permite medir cuántas veces hizo
  falta la corrección de citas.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.retrievers import BaseRetriever
from langgraph.graph import END, START, StateGraph

from .buscador import Resultado
from .generador import NO_SE, PEDIDO_CITAS, SISTEMA, Respuesta, _es_abstencion, contexto, extraer_citas
from .texto import aclarar_siglas


class RetrieverHpRag(BaseRetriever):
    """El buscador del lab (BM25 + vectores + RRF) con la interfaz de retriever de LangChain. Cada Document
    lleva su Resultado en la metadata, así el contexto que ve el modelo es idéntico al del motor propio."""

    buscador: Any
    k: int = 4
    modo: str = "hibrido"

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return [a_documento(r) for r in self.buscador.buscar(query, k=self.k, modo=self.modo)]


def a_documento(r: Resultado) -> Document:
    f = r.fragmento
    return Document(page_content=f.texto, id=f.id, metadata={
        "doc_id": f.doc_id, "titulo": f.titulo, "seccion": f.seccion, "url": f.url,
        "puntaje": r.puntaje, "resultado": r})


class Estado(TypedDict, total=False):
    pregunta: str
    aclarada: str
    documentos: list[Document]  # sin la clave = todavía no se buscó; [] = se buscó y no hay nada
    mensajes: list[BaseMessage]
    texto: str
    abstuvo: bool
    pasos: Annotated[list[str], operator.add]


def construir(llm: BaseChatModel, retriever: BaseRetriever | None = None):
    """Compila el grafo. Sin retriever sólo sirve con los fragmentos ya dados (así lo usa la evaluación)."""

    def preparar(e: Estado) -> Estado:
        return {"aclarada": aclarar_siglas(e["pregunta"]), "pasos": ["preparar"]}

    def buscar(e: Estado) -> Estado:
        if retriever is None:
            raise ValueError("El grafo se armó sin retriever: pasale los fragmentos.")
        # La pregunta original: el buscador ya aclara siglas para los vectores y expande abreviaturas para BM25.
        return {"documentos": retriever.invoke(e["pregunta"]), "pasos": ["buscar"]}

    def generar(e: Estado) -> Estado:
        fragmentos = contexto([d.metadata["resultado"] for d in e["documentos"]])
        mensajes: list[BaseMessage] = [
            SystemMessage(SISTEMA),
            # La pregunta va antes y después de los fragmentos, igual que en el motor propio.
            HumanMessage(f"Pregunta: {e['aclarada']}\n\nFragmentos:\n\n{fragmentos}\n\nPregunta: {e['aclarada']}"),
        ]
        texto = str(llm.invoke(mensajes).content).strip()
        return {"mensajes": mensajes + [AIMessage(texto)], "texto": texto, "abstuvo": _es_abstencion(texto),
                "pasos": ["generar"]}

    def pedir_citas(e: Estado) -> Estado:
        # Una sola corrección: una respuesta sin citas no se puede verificar contra las fuentes.
        mensajes = e["mensajes"] + [HumanMessage(PEDIDO_CITAS)]
        corregido = str(llm.invoke(mensajes).content).strip()
        cambio: Estado = {"mensajes": mensajes + [AIMessage(corregido)], "pasos": ["pedir_citas"]}
        if extraer_citas(corregido) and not _es_abstencion(corregido):
            cambio["texto"] = corregido
        return cambio

    def abstenerse(e: Estado) -> Estado:
        return {"texto": NO_SE, "abstuvo": True, "pasos": ["abstenerse"]}

    def hay_fragmentos(e: Estado) -> str:
        return "generar" if e["documentos"] else "abstenerse"

    def despues_de_preparar(e: Estado) -> str:
        return "buscar" if e.get("documentos") is None else hay_fragmentos(e)

    def revisar(e: Estado) -> str:
        return END if e["abstuvo"] or extraer_citas(e["texto"]) else "pedir_citas"

    g = StateGraph(Estado)
    g.add_node("preparar", preparar)
    g.add_node("buscar", buscar)
    g.add_node("generar", generar)
    g.add_node("pedir_citas", pedir_citas)
    g.add_node("abstenerse", abstenerse)
    g.add_edge(START, "preparar")
    g.add_conditional_edges("preparar", despues_de_preparar, ["buscar", "generar", "abstenerse"])
    g.add_conditional_edges("buscar", hay_fragmentos, ["generar", "abstenerse"])
    g.add_conditional_edges("generar", revisar, ["pedir_citas", END])
    g.add_edge("pedir_citas", END)
    g.add_edge("abstenerse", END)
    return g.compile()


def a_respuesta(e: Estado, nombre: str) -> Respuesta:
    if e["abstuvo"]:
        return Respuesta(NO_SE, True, [], nombre, e["pasos"])
    return Respuesta(e["texto"], False, extraer_citas(e["texto"]), nombre, e["pasos"])


class GeneradorGrafo:
    """Misma interfaz que GeneradorOllama: la API y la evaluación lo usan sin cambios."""

    def __init__(self, llm: BaseChatModel, nombre_modelo: str, retriever: BaseRetriever | None = None):
        self.grafo = construir(llm, retriever)
        self.modelo = f"langgraph-{nombre_modelo}"

    def generar(self, pregunta: str, resultados: list[Resultado]) -> Respuesta:
        e = self.grafo.invoke({"pregunta": pregunta, "documentos": [a_documento(r) for r in resultados]})
        return a_respuesta(e, self.modelo)

    def preguntar(self, pregunta: str) -> tuple[list[Document], Respuesta]:
        """De punta a punta, con la búsqueda dentro del grafo."""
        e = self.grafo.invoke({"pregunta": pregunta})
        return e.get("documentos", []), a_respuesta(e, self.modelo)


def diagrama() -> str:
    """El grafo en Mermaid, para el README (`python -m hp_rag.grafo`)."""
    return construir(_SinModelo(), RetrieverHpRag(buscador=None)).get_graph().draw_mermaid()


class _SinModelo(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "sin-modelo"

    def _generate(self, *a, **k):  # pragma: no cover - sólo para dibujar
        raise NotImplementedError


if __name__ == "__main__":
    print(diagrama())
