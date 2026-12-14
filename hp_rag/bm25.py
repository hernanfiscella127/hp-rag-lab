"""BM25 (Okapi) sin dependencias: suficiente para unos miles de fragmentos y fácil de auditar."""

from __future__ import annotations

import math
from collections import Counter


class BM25:
    def __init__(self, documentos: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.frecuencias = [Counter(d) for d in documentos]
        self.largos = [len(d) for d in documentos]
        self.largo_medio = sum(self.largos) / max(len(documentos), 1)
        n = len(documentos)
        df = Counter(t for d in self.frecuencias for t in d)
        # IDF de Lucene (siempre positivo, también para términos muy frecuentes).
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def puntajes(self, consulta: list[str]) -> list[float]:
        salida = []
        for frec, largo in zip(self.frecuencias, self.largos):
            s = 0.0
            for t in consulta:
                f = frec.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * largo / self.largo_medio))
            salida.append(s)
        return salida
