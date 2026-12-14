"""Evaluación con un set de preguntas revisadas a mano (datos/preguntas.jsonl).

Recuperación: hit@k (algún fragmento del documento esperado entre los k primeros), MRR y precisión del
primer resultado. Respuesta: abstención correcta (responder lo que el corpus sabe y negarse a lo que no),
citas válidas, citas que apuntan al documento esperado, cobertura de las palabras clave esperadas y, con un
juez, fidelidad (cada afirmación respaldada por los fragmentos citados).
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

from .buscador import Buscador
from .generador import contexto
from .ollama import ClienteOllama
from .texto import normalizar

PREGUNTAS_POR_DEFECTO = Path(__file__).resolve().parents[1] / "datos" / "preguntas.jsonl"


@dataclass(frozen=True)
class Pregunta:
    id: str
    pregunta: str
    docs_esperados: tuple[str, ...]
    claves: tuple[str, ...]

    @property
    def respondible(self) -> bool:
        return bool(self.docs_esperados)


def cargar_preguntas(ruta: Path = PREGUNTAS_POR_DEFECTO) -> list[Pregunta]:
    with ruta.open(encoding="utf-8") as f:
        filas = [json.loads(l) for l in f if l.strip()]
    return [Pregunta(p["id"], p["pregunta"], tuple(p.get("docs_esperados", [])), tuple(p.get("claves", []))) for p in filas]


@dataclass
class Fila:
    id: str
    pregunta: str
    respondible: bool
    rango: int | None  # posición del primer fragmento del documento esperado (1 = primero)
    abstuvo: bool | None = None
    citas_validas: bool | None = None
    cita_al_esperado: bool | None = None
    claves: float | None = None
    fiel: bool | None = None
    respuesta: str = ""
    ms: float = 0.0


@dataclass
class Reporte:
    k: int
    modo: str
    generador: str
    filas: list[Fila] = field(default_factory=list)

    def _respondibles(self) -> list[Fila]:
        return [f for f in self.filas if f.respondible]

    def metricas(self) -> dict[str, float]:
        r = self._respondibles()
        m: dict[str, float] = {
            "hit@k": sum(f.rango is not None for f in r) / len(r),
            "mrr": sum(1 / f.rango for f in r if f.rango) / len(r),
            "top1": sum(f.rango == 1 for f in r) / len(r),
        }
        if any(f.abstuvo is not None for f in self.filas):
            m["abstencion_correcta"] = sum(f.abstuvo == (not f.respondible) for f in self.filas) / len(self.filas)
            m["responde_respondibles"] = sum(f.abstuvo is False for f in r) / len(r)
            no = [f for f in self.filas if not f.respondible]
            if no:
                m["se_niega_sin_datos"] = sum(f.abstuvo is True for f in no) / len(no)
            contestadas = [f for f in r if f.abstuvo is False]
            if contestadas:
                m["citas_validas"] = sum(bool(f.citas_validas) for f in contestadas) / len(contestadas)
                m["cita_al_esperado"] = sum(bool(f.cita_al_esperado) for f in contestadas) / len(contestadas)
                m["claves"] = statistics.mean(f.claves or 0 for f in contestadas)
            juzgadas = [f for f in self.filas if f.fiel is not None]
            if juzgadas:
                m["fidelidad"] = sum(bool(f.fiel) for f in juzgadas) / len(juzgadas)
            m["ms_mediana"] = statistics.median(f.ms for f in self.filas)
        return {k: round(v, 3) for k, v in m.items()}

    def markdown(self) -> str:
        lineas = [f"# Evaluación — modo `{self.modo}`, generador `{self.generador}`, k = {self.k}", "",
                  f"{len(self.filas)} preguntas ({len(self._respondibles())} con respuesta en el corpus).", "",
                  "| Métrica | Valor |", "|---|---|"]
        lineas += [f"| {k} | {v} |" for k, v in self.metricas().items()]
        lineas += ["", "## Por pregunta", "", "| id | rango | abstuvo | citas ok | claves | fiel | respuesta |", "|---|---|---|---|---|---|---|"]
        for f in self.filas:
            resp = f.respuesta.replace("|", "/").replace("\n", " ")
            lineas.append(f"| {f.id}{'' if f.respondible else ' (sin datos)'} | {f.rango or '—'} | {_si(f.abstuvo)} | "
                          f"{_si(f.citas_validas)} | {'' if f.claves is None else round(f.claves, 2)} | {_si(f.fiel)} | {resp[:160]} |")
        return "\n".join(lineas) + "\n"


def _si(v: bool | None) -> str:
    return "" if v is None else ("sí" if v else "no")


def cobertura_claves(respuesta: str, claves: tuple[str, ...]) -> float:
    if not claves:
        return 1.0
    r = normalizar(respuesta)
    return sum(normalizar(c) in r for c in claves) / len(claves)


class JuezOllama:
    """LLM como juez de fidelidad: ¿todo lo que afirma la respuesta está en los fragmentos? No reemplaza la
    revisión de una persona: es una alarma barata para comparar configuraciones."""

    PROMPT = ("Sos un revisor estricto. Te doy fragmentos de documentos y una respuesta. Decidí si CADA afirmación "
              "de la respuesta está respaldada por los fragmentos. Respondé sólo JSON: "
              '{"respaldada": true|false, "afirmacion_sin_respaldo": "texto o vacío"}')

    def __init__(self, cliente: ClienteOllama, modelo: str):
        self.cliente, self.modelo = cliente, modelo

    def fiel(self, respuesta: str, resultados) -> bool:
        texto = self.cliente.chat(
            [{"role": "system", "content": self.PROMPT},
             {"role": "user", "content": f"Fragmentos:\n\n{contexto(resultados)}\n\nRespuesta:\n{respuesta}"}],
            self.modelo, formato_json=True)
        try:
            return bool(json.loads(texto).get("respaldada"))
        except (json.JSONDecodeError, AttributeError):
            return False


def evaluar(buscador: Buscador, preguntas: list[Pregunta], k: int = 4, modo: str = "hibrido",
            generador=None, juez: JuezOllama | None = None) -> Reporte:
    reporte = Reporte(k, modo, getattr(generador, "modelo", None) or ("extractivo" if generador else "ninguno"))
    for p in preguntas:
        t0 = time.perf_counter()
        resultados = buscador.buscar(p.pregunta, k=k, modo=modo)
        docs = [r.fragmento.doc_id for r in resultados]
        rango = next((i for i, d in enumerate(docs, 1) if d in p.docs_esperados), None)
        fila = Fila(p.id, p.pregunta, p.respondible, rango)
        if generador is not None:
            resp = generador.generar(p.pregunta, resultados)
            fila.ms = round((time.perf_counter() - t0) * 1000, 1)
            fila.abstuvo, fila.respuesta = resp.abstuvo, resp.texto
            if not resp.abstuvo:
                fila.citas_validas = bool(resp.citas) and resp.citas_validas(len(resultados))
                fila.cita_al_esperado = any(1 <= c <= len(docs) and docs[c - 1] in p.docs_esperados for c in resp.citas)
                fila.claves = cobertura_claves(resp.texto, p.claves)
                if juez is not None:
                    fila.fiel = juez.fiel(resp.texto, resultados)
        reporte.filas.append(fila)
    return reporte
