"""Respuesta a partir de los fragmentos recuperados, con citas [n] y abstención."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .buscador import Resultado
from .ollama import ClienteOllama
from .texto import aclarar_siglas, oraciones, tokens

NO_SE = "No encuentro esa información en los documentos disponibles."

SISTEMA = f"""Respondés preguntas sobre salud usando SOLO los fragmentos numerados que te paso.
Reglas:
- Cada oración de la respuesta termina con la cita del fragmento que la respalda, por ejemplo [2]. Podés citar varios: [1][3].
- No agregues nada que no esté en los fragmentos: ni dosis, ni valores, ni nombres de medicamentos, ni datos de otra fuente.
- Si los fragmentos no responden la pregunta, contestá exactamente: «{NO_SE}» y nada más.
- Español claro, en 2 a 5 oraciones. No des indicaciones para una persona en particular."""


@dataclass
class Respuesta:
    texto: str
    abstuvo: bool
    citas: list[int] = field(default_factory=list)
    generador: str = ""

    def citas_validas(self, n_fragmentos: int) -> bool:
        return all(1 <= c <= n_fragmentos for c in self.citas)


def extraer_citas(texto: str) -> list[int]:
    return sorted({int(c) for c in re.findall(r"\[(\d+)\]", texto)})


def contexto(resultados: list[Resultado]) -> str:
    return "\n\n".join(
        f"[{n}] {r.fragmento.titulo} — {r.fragmento.seccion}\n{r.fragmento.texto}" for n, r in enumerate(resultados, 1)
    )


def _es_abstencion(texto: str) -> bool:
    return "no encuentro esa informaci" in texto.lower()


class GeneradorOllama:
    def __init__(self, cliente: ClienteOllama, modelo: str):
        self.cliente, self.modelo = cliente, modelo

    def generar(self, pregunta: str, resultados: list[Resultado]) -> Respuesta:
        if not resultados:
            return Respuesta(NO_SE, True, [], self.modelo)
        mensajes = [
            {"role": "system", "content": SISTEMA},
            {"role": "user", "content": f"Fragmentos:\n\n{contexto(resultados)}\n\nPregunta: {aclarar_siglas(pregunta)}"},
        ]
        texto = self.cliente.chat(mensajes, self.modelo).strip()
        abstuvo = _es_abstencion(texto)
        return Respuesta(NO_SE if abstuvo else texto, abstuvo, [] if abstuvo else extraer_citas(texto), self.modelo)


class GeneradorExtractivo:
    """Sin modelo de lenguaje: devuelve el comienzo del fragmento mejor ubicado, tal cual, citado. Los fragmentos
    son secciones con pregunta («¿Cuáles son los síntomas…?»), así que suele ser la respuesta. Es la línea de
    base contra la que se mide el modelo, y permite probar todo el circuito en el CI sin Ollama."""

    modelo = "extractivo"

    def __init__(self, palabras_max: int = 70, cobertura_minima: float = 0.5):
        self.palabras_max = palabras_max
        self.cobertura_minima = cobertura_minima

    def generar(self, pregunta: str, resultados: list[Resultado]) -> Respuesta:
        # Abstención por cobertura: si ningún fragmento tiene MÁS de la mitad de las palabras de la pregunta,
        # lo más probable es que el corpus no hable de eso («dosis de sildenafil»: sólo «hipertensión pulmonar»).
        if not resultados or max(r.cobertura for r in resultados) <= self.cobertura_minima:
            return Respuesta(NO_SE, True, [], self.modelo)
        # El primer fragmento del buscador; dentro de él, desde la oración que más palabras comparte con la
        # pregunta (si es «…incluyen:», siguen los ítems de la lista).
        mejor = 0
        q = set(tokens(pregunta, expandir=True))
        lista = oraciones(resultados[mejor].fragmento.texto)
        inicio = max(range(len(lista)), key=lambda i: (len(q & set(tokens(lista[i]))), -i))
        partes, palabras = [], 0
        for o in lista[inicio:]:
            if palabras and palabras + len(o.split()) > self.palabras_max:
                break
            partes.append(o.lstrip("- ").rstrip(" :."))
            palabras += len(o.split())
        texto = "; ".join(partes) + f". [{mejor + 1}]"
        return Respuesta(texto, False, [mejor + 1], self.modelo)
