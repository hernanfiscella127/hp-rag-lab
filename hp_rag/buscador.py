"""Recuperación: BM25, vectores o híbrida (Reciprocal Rank Fusion)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .bm25 import BM25
from .fragmentos import Fragmento
from .texto import aclarar_siglas, tokens

Embedder = Callable[[list[str]], np.ndarray]
MODOS = ("bm25", "vector", "hibrido")


@dataclass(frozen=True)
class Resultado:
    fragmento: Fragmento
    puntaje: float
    # Qué parte de la pregunta (palabras con contenido) aparece en el fragmento: la usa la abstención.
    cobertura: float


class IndiceVectorial:
    """Vectores normalizados en memoria (numpy). Para unos miles de fragmentos un producto matricial es más
    rápido y más simple que una base vectorial; los vectores se guardan en disco por modelo y contenido."""

    def __init__(self, fragmentos: list[Fragmento], embedder: Embedder, cache: Path | None = None, nombre: str = ""):
        self.embedder = embedder
        textos = [f.para_indexar for f in fragmentos]
        huella = hashlib.sha256(("\x00".join(textos) + nombre).encode()).hexdigest()[:16]
        archivo = cache / f"vectores-{huella}.npy" if cache else None
        if archivo and archivo.exists():
            matriz = np.load(archivo)
        else:
            matriz = embedder(textos)
            if archivo:
                archivo.parent.mkdir(parents=True, exist_ok=True)
                np.save(archivo, matriz)
        self.matriz = matriz / np.linalg.norm(matriz, axis=1, keepdims=True)

    def similitudes(self, consulta: str) -> np.ndarray:
        q = self.embedder([consulta])[0]
        return self.matriz @ (q / np.linalg.norm(q))


class Buscador:
    def __init__(self, fragmentos: list[Fragmento], vectorial: IndiceVectorial | None = None, rrf_k: int = 60):
        self.fragmentos = fragmentos
        self._tokens = [set(tokens(f.para_indexar)) for f in fragmentos]
        self.bm25 = BM25([tokens(f.para_indexar) for f in fragmentos])
        self.vectorial = vectorial
        self.rrf_k = rrf_k

    @property
    def modos(self) -> tuple[str, ...]:
        return MODOS if self.vectorial else ("bm25",)

    def _orden_bm25(self, pregunta: str) -> list[tuple[int, float]]:
        p = self.bm25.puntajes(tokens(pregunta, expandir=True))
        return sorted(((i, s) for i, s in enumerate(p) if s > 0), key=lambda x: -x[1])

    def _orden_vector(self, pregunta: str) -> list[tuple[int, float]]:
        assert self.vectorial is not None
        s = self.vectorial.similitudes(aclarar_siglas(pregunta))
        return [(int(i), float(s[i])) for i in np.argsort(-s)]

    def cobertura(self, pregunta: str, indice: int) -> float:
        q = set(tokens(pregunta, expandir=True))
        return len(q & self._tokens[indice]) / len(q) if q else 0.0

    def buscar(self, pregunta: str, k: int = 4, modo: str = "hibrido") -> list[Resultado]:
        if modo not in self.modos:
            modo = "bm25"
        if modo == "bm25":
            orden = self._orden_bm25(pregunta)
        elif modo == "vector":
            orden = self._orden_vector(pregunta)
        else:
            # RRF: suma 1/(k + posición) de cada lista. No mezcla puntajes de escalas distintas.
            fusion: dict[int, float] = {}
            for lista in (self._orden_bm25(pregunta)[:30], self._orden_vector(pregunta)[:30]):
                for pos, (i, _) in enumerate(lista):
                    fusion[i] = fusion.get(i, 0.0) + 1 / (self.rrf_k + pos + 1)
            orden = sorted(fusion.items(), key=lambda x: -x[1])
        return [Resultado(self.fragmentos[i], round(s, 4), round(self.cobertura(pregunta, i), 3)) for i, s in orden[:k]]
