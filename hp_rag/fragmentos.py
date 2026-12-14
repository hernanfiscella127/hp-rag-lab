"""Corpus y fragmentación por secciones."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

CORPUS_POR_DEFECTO = Path(__file__).resolve().parents[1] / "datos" / "corpus.jsonl"


@dataclass(frozen=True)
class Fragmento:
    id: str
    doc_id: str
    titulo: str
    seccion: str
    texto: str
    url: str

    @property
    def para_indexar(self) -> str:
        """El título y la sección van con el texto: una lista de síntomas suelta no dice de qué enfermedad es."""
        return f"{self.titulo}. {self.seccion}\n{self.texto}"


def cargar_corpus(ruta: Path = CORPUS_POR_DEFECTO) -> list[dict]:
    with ruta.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _es_encabezado(linea: str) -> bool:
    if linea.startswith("¿") and linea.endswith("?"):
        return True
    # Encabezados sin signos («Cateterización cardiaca»): cortos, sin punto final y que no son ítems de lista.
    return len(linea) <= 60 and not linea.endswith((".", ":", ",")) and not linea.startswith("-") and len(linea.split()) <= 6


def fragmentar(docs: list[dict], max_palabras: int = 180) -> list[Fragmento]:
    """Un fragmento por sección («¿Qué causa…?»); una sección larga se parte por líneas, repitiendo la última
    línea del fragmento anterior para no cortar una lista sin contexto."""
    salida: list[Fragmento] = []
    for doc in docs:
        secciones: list[tuple[str, list[str]]] = [("Resumen", [])]
        for linea in doc["texto"].splitlines():
            linea = linea.strip()
            if not linea or linea.startswith("NIH:"):
                continue
            if _es_encabezado(linea):
                secciones.append((linea, []))
            else:
                secciones[-1][1].append(linea)
        n = 0
        for seccion, lineas in secciones:
            if not lineas:
                continue
            bloque: list[str] = []
            for linea in lineas:
                if bloque and sum(len(l.split()) for l in bloque) + len(linea.split()) > max_palabras:
                    salida.append(Fragmento(f"{doc['id']}#{n}", doc["id"], doc["titulo"], seccion, "\n".join(bloque), doc["url"]))
                    n += 1
                    bloque = bloque[-1:]
                bloque.append(linea)
            salida.append(Fragmento(f"{doc['id']}#{n}", doc["id"], doc["titulo"], seccion, "\n".join(bloque), doc["url"]))
            n += 1
    return salida
