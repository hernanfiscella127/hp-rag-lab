"""El motor langgraph, con un modelo falso: sin Ollama, como en el CI."""

from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from pydantic import Field

from hp_rag.buscador import Buscador
from hp_rag.fragmentos import cargar_corpus, fragmentar
from hp_rag.generador import NO_SE, GeneradorOllama
from hp_rag.grafo import GeneradorGrafo, RetrieverHpRag, diagrama


class ModeloFalso(GenericFakeChatModel):
    """Devuelve las respuestas en orden y guarda los mensajes que recibió."""

    vistos: list[Any] = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.vistos.append(messages)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def modelo(*respuestas: str) -> ModeloFalso:
    return ModeloFalso(messages=iter([AIMessage(r) for r in respuestas]))


@pytest.fixture(scope="module")
def buscador():
    return Buscador(fragmentar(cargar_corpus()))


@pytest.fixture(scope="module")
def resultados(buscador):
    return buscador.buscar("síntomas de la hipertensión pulmonar", k=3, modo="bm25")


def test_respuesta_citada_en_un_solo_paso(resultados):
    llm = modelo("Falta de aire al hacer esfuerzo [1].")
    r = GeneradorGrafo(llm, "m").generar("¿síntomas de la HP?", resultados)
    assert (r.abstuvo, r.citas, r.generador) == (False, [1], "langgraph-m")
    assert r.pasos == ["preparar", "generar"]
    assert len(llm.vistos) == 1


def test_mismo_prompt_que_el_motor_propio(resultados):
    class Cliente:
        def chat(self, mensajes, modelo, formato_json=False):
            self.mensajes = mensajes
            return "Falta de aire [1]."

    c = Cliente()
    GeneradorOllama(c, "m").generar("¿síntomas de la HP?", resultados)
    llm = modelo("Falta de aire [1].")
    GeneradorGrafo(llm, "m").generar("¿síntomas de la HP?", resultados)
    assert [m.content for m in llm.vistos[0]] == [m["content"] for m in c.mensajes]


def test_sin_citas_se_corrige_una_vez(resultados):
    llm = modelo("Falta de aire.", "Falta de aire [2].")
    r = GeneradorGrafo(llm, "m").generar("¿síntomas?", resultados)
    assert (r.texto, r.citas) == ("Falta de aire [2].", [2])
    assert r.pasos == ["preparar", "generar", "pedir_citas"]
    assert "agregando al final de cada oración la cita" in llm.vistos[1][-1].content


def test_si_la_correccion_tampoco_cita_queda_la_primera(resultados):
    r = GeneradorGrafo(modelo("Falta de aire.", "Sigue sin citas."), "m").generar("¿síntomas?", resultados)
    assert (r.texto, r.citas, r.abstuvo) == ("Falta de aire.", [], False)


def test_el_modelo_se_abstiene(resultados):
    r = GeneradorGrafo(modelo("No encuentro esa información en los documentos disponibles."), "m").generar("x", resultados)
    assert (r.abstuvo, r.texto, r.citas) == (True, NO_SE, [])
    assert r.pasos == ["preparar", "generar"]


def test_sin_fragmentos_no_llama_al_modelo():
    llm = modelo()
    r = GeneradorGrafo(llm, "m").generar("¿dosis de sildenafil?", [])
    assert (r.abstuvo, r.pasos, llm.vistos) == (True, ["preparar", "abstenerse"], [])


def test_de_punta_a_punta_busca_dentro_del_grafo(buscador):
    g = GeneradorGrafo(modelo("Falta de aire [1]."), "m", RetrieverHpRag(buscador=buscador, k=3, modo="bm25"))
    docs, r = g.preguntar("síntomas de la hipertensión pulmonar")
    esperados = buscador.buscar("síntomas de la hipertensión pulmonar", k=3, modo="bm25")
    assert [d.id for d in docs] == [x.fragmento.id for x in esperados]
    assert docs[0].metadata["url"].startswith("https://medlineplus.gov/")
    assert r.pasos == ["preparar", "buscar", "generar"]


def test_diagrama_tiene_todos_los_nodos():
    m = diagrama()
    for nodo in ("preparar", "buscar", "generar", "pedir_citas", "abstenerse"):
        assert nodo in m
