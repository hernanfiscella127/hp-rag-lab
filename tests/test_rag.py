import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from hp_rag.buscador import Buscador, IndiceVectorial
from hp_rag.evaluacion import cargar_preguntas, cobertura_claves, evaluar
from hp_rag.fragmentos import cargar_corpus, fragmentar
from hp_rag.generador import NO_SE, GeneradorExtractivo, GeneradorOllama, extraer_citas
from hp_rag.texto import aclarar_siglas, tokens


@pytest.fixture(scope="module")
def fragmentos():
    return fragmentar(cargar_corpus())


def embedder_falso(textos):
    """Bolsa de palabras con hashing: determinista y sin red, para probar el camino vectorial."""
    m = np.zeros((len(textos), 256), dtype=np.float32)
    for i, t in enumerate(textos):
        for tok in tokens(t, expandir=True):
            m[i, hash(tok) % 256] += 1
    return m + 1e-6


# ── texto ──────────────────────────────────────────────────────────────────────

def test_abreviaturas_se_expanden_y_las_tildes_no_importan():
    assert tokens("síntomas de la HP", expandir=True) == tokens("sintomas hipertension pulmonar")


def test_siglas_aclaradas_para_vectores_y_modelo():
    assert aclarar_siglas("¿Cómo se trata un TEP?") == "¿Cómo se trata un TEP? (TEP: embolia pulmonar)"
    # Sólo siglas en mayúsculas: «les» o «eco» como palabras comunes no se tocan.
    assert aclarar_siglas("les hicieron un eco") == "les hicieron un eco"


def test_plural_y_singular_comparten_raiz():
    assert tokens("pulmones") == tokens("pulmon")


# ── corpus y fragmentos ─────────────────────────────────────────────────────────

def test_corpus_tiene_atribucion_y_es_de_medlineplus():
    for d in cargar_corpus():
        assert d["url"].startswith("https://medlineplus.gov/spanish/")
        assert "MedlinePlus" in d["licencia"]


def test_fragmentos_por_seccion_y_acotados(fragmentos):
    hp = [f for f in fragmentos if f.doc_id == "hipertension-pulmonar"]
    assert any(f.seccion.startswith("¿Cuáles son los síntomas") for f in hp)
    assert all(len(f.texto.split()) <= 260 for f in fragmentos)
    assert len({f.id for f in fragmentos}) == len(fragmentos)


# ── búsqueda ────────────────────────────────────────────────────────────────────

def test_bm25_encuentra_el_documento_con_abreviatura(fragmentos):
    r = Buscador(fragmentos).buscar("¿Cómo se trata un TEP?", k=3, modo="bm25")
    assert r[0].fragmento.doc_id == "embolia-pulmonar"


def test_sin_vectores_el_modo_hibrido_cae_a_bm25(fragmentos):
    b = Buscador(fragmentos)
    assert b.modos == ("bm25",)
    assert b.buscar("hipertensión pulmonar", modo="hibrido")[0].fragmento.doc_id == "hipertension-pulmonar"


def test_hibrido_con_vectores_y_cache(fragmentos, tmp_path):
    llamadas = []

    def contar(t):
        llamadas.append(len(t))
        return embedder_falso(t)

    IndiceVectorial(fragmentos, contar, tmp_path, "falso")
    v = IndiceVectorial(fragmentos, contar, tmp_path, "falso")  # segunda vez: vectores del disco
    assert llamadas == [len(fragmentos)]
    b = Buscador(fragmentos, v)
    assert b.modos == ("bm25", "vector", "hibrido")
    assert b.buscar("síntomas de la trombosis venosa profunda", modo="hibrido")[0].fragmento.doc_id == "trombosis-venosa-profunda"


# ── generación ──────────────────────────────────────────────────────────────────

def test_extractivo_cita_y_se_abstiene(fragmentos):
    b, g = Buscador(fragmentos), GeneradorExtractivo()
    r = g.generar("¿Qué riesgos tiene usar oxígeno en casa?", b.buscar("¿Qué riesgos tiene usar oxígeno en casa?"))
    assert not r.abstuvo and r.citas == [1] and "incendio" in r.texto
    q = "¿Cuál es la dosis de sildenafil para la hipertensión pulmonar?"
    assert g.generar(q, b.buscar(q)).texto == NO_SE


class ClienteFalso:
    def __init__(self, texto):
        self.texto, self.mensajes = texto, None

    def chat(self, mensajes, modelo, formato_json=False):
        self.mensajes = mensajes
        return self.texto


def test_generador_ollama_arma_el_prompt_con_fragmentos_numerados(fragmentos):
    res = Buscador(fragmentos).buscar("síntomas de la hipertensión pulmonar", k=2)
    c = ClienteFalso("Puede causar fatiga [1] y mareos [1][2].")
    r = GeneradorOllama(c, "m").generar("¿síntomas?", res)
    assert r.citas == [1, 2] and r.citas_validas(2)
    assert "[1] Hipertensión pulmonar" in c.mensajes[1]["content"]
    assert "SOLO los fragmentos" in c.mensajes[0]["content"]


def test_generador_ollama_reconoce_la_abstencion(fragmentos):
    res = Buscador(fragmentos).buscar("precio del bosentán", k=2)
    r = GeneradorOllama(ClienteFalso("No encuentro esa información en los documentos disponibles."), "m").generar("x", res)
    assert r.abstuvo and r.citas == []


class ClienteSecuencia:
    def __init__(self, *textos):
        self.textos, self.llamadas = list(textos), []

    def chat(self, mensajes, modelo, formato_json=False):
        self.llamadas.append(mensajes)
        return self.textos.pop(0)


def test_respuesta_sin_citas_se_corrige_una_vez(fragmentos):
    res = Buscador(fragmentos).buscar("edad de diagnóstico de la hipertensión pulmonar", k=2)
    c = ClienteSecuencia("Entre los 30 y 60 años.", "Entre los 30 y 60 años [1].")
    r = GeneradorOllama(c, "m").generar("¿edad?", res)
    assert r.citas == [1] and len(c.llamadas) == 2
    # Con citas desde el principio no hay segunda llamada.
    c2 = ClienteSecuencia("Entre los 30 y 60 años [1].")
    GeneradorOllama(c2, "m").generar("¿edad?", res)
    assert len(c2.llamadas) == 1


def test_citas_fuera_de_rango_no_son_validas():
    assert extraer_citas("a [1] b [7] c [1]") == [1, 7]


# ── evaluación ──────────────────────────────────────────────────────────────────

def test_set_de_preguntas_coherente_con_el_corpus():
    ids = {d["id"] for d in cargar_corpus()}
    preguntas = cargar_preguntas()
    assert len({p.id for p in preguntas}) == len(preguntas)
    assert all(set(p.docs_esperados) <= ids for p in preguntas)
    assert sum(not p.respondible for p in preguntas) >= 5


def test_cobertura_de_claves_sin_tildes():
    assert cobertura_claves("Puede dar ARRITMIAS y fatiga", ("arritmias", "fátiga", "síncope")) == pytest.approx(2 / 3)


def test_linea_de_base_bm25_extractivo(fragmentos):
    """Trinquete: si un cambio empeora la línea de base, el test lo dice."""
    m = evaluar(Buscador(fragmentos), cargar_preguntas(), k=4, modo="bm25", generador=GeneradorExtractivo()).metricas()
    assert m["hit@k"] >= 0.95 and m["mrr"] >= 0.9
    assert m["abstencion_correcta"] >= 0.95 and m["citas_validas"] == 1.0


# ── API ─────────────────────────────────────────────────────────────────────────

def test_api_sin_ollama(monkeypatch, tmp_path):
    monkeypatch.setenv("USAR_OLLAMA", "0")
    monkeypatch.setenv("CACHE_DIR", str(tmp_path))
    from hp_rag.api import app

    with TestClient(app) as c:
        s = c.get("/salud").json()
        assert s["modos"] == ["bm25"] and s["generador"] == "extractivo"
        r = c.post("/preguntar", json={"pregunta": "¿Qué efectos secundarios tienen los anticoagulantes?"}).json()
        assert not r["abstuvo"] and r["fuentes"][0]["url"].startswith("https://medlineplus.gov/")
        assert [f["n"] for f in r["fuentes"]] == r["citas"]
        assert c.post("/preguntar", json={"pregunta": "x"}).status_code == 422
        assert len(c.post("/buscar", json={"pregunta": "apnea del sueño", "k": 2}).json()) == 2
