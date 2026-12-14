"""Descarga el corpus: resúmenes de temas de salud de MedlinePlus en español.

Los resúmenes de los temas de salud de MedlinePlus son de dominio público (obra del gobierno de EE. UU.,
https://medlineplus.gov/faq/copyrightfaq.html). Se piden al Web Service oficial
(https://medlineplus.gov/about/developers/webservices/), con una pausa entre pedidos muy por debajo del
límite de 85 por minuto. Sólo se guarda el resumen del tema: nada de la enciclopedia A.D.A.M. ni de las
monografías de medicamentos, que tienen copyright.

Uso: python scripts/descargar_corpus.py   (escribe datos/corpus.jsonl)
"""

from __future__ import annotations

import html
import json
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

URL = "https://wsearch.nlm.nih.gov/ws/query"
SALIDA = Path(__file__).resolve().parents[1] / "datos" / "corpus.jsonl"
ATRIBUCION = "Fuente: MedlinePlus, National Library of Medicine (dominio público)."

# Temas: la hipertensión pulmonar y lo que la causa, la acompaña o se usa para estudiarla y tratarla.
# Títulos exactos de MedlinePlus en español: un tema que no aparece con ese título no se guarda.
TEMAS = [
    "Hipertensión pulmonar",
    "Fallo cardíaco",
    "Embolia pulmonar",
    "Trombosis venosa profunda",
    "Enfermedad de obstrucción pulmonar crónica",
    "Enfisema",
    "Fibrosis pulmonar",
    "Enfermedad pulmonar intersticial",
    "Apnea del sueño",
    "Esclerodermia",
    "Lupus",
    "Defectos cardíacos congénitos",
    "Anticoagulantes y antiplaquetarios",
    "Terapia con oxígeno",
    "Rehabilitación pulmonar",
    "Trasplante de pulmón",
    "Pruebas para la salud del corazón",
    "Enfermedades de las válvulas del corazón",
    "Cirrosis",
    "Enfermedad de células falciformes",
    "VIH",
    "Enfermedades del corazón en la mujer",
]


def _sin_tildes(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn").lower()


def _limpiar_html(texto: str) -> str:
    texto = re.sub(r"</?(p|ul|ol|h\d)[^>]*>|</li>", "\n", texto, flags=re.I)
    texto = re.sub(r"<li[^>]*>", "- ", texto, flags=re.I)
    texto = re.sub(r"<[^>]+>", "", texto)
    texto = html.unescape(texto)
    lineas = [re.sub(r"[ \t]+", " ", l).strip() for l in texto.splitlines()]
    return "\n".join(l for l in lineas if l)


def _pedir(tema: str) -> list[dict]:
    params = urllib.parse.urlencode({"db": "healthTopicsSpanish", "term": tema, "retmax": 5, "tool": "hp-rag-lab"})
    with urllib.request.urlopen(f"{URL}?{params}", timeout=30) as r:
        raiz = ET.fromstring(r.read())
    docs = []
    for d in raiz.iter("document"):
        campos: dict[str, str] = {}
        for c in d.findall("content"):
            nombre = (c.get("name") or "").lower()
            campos.setdefault(nombre, "".join(c.itertext()))
        docs.append({"url": d.get("url"), **campos})
    return docs


def _id(titulo: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", _sin_tildes(titulo)).strip("-")


def main() -> int:
    vistos: set[str] = set()
    filas = []
    faltan = []
    for tema in TEMAS:
        docs = _pedir(tema)
        time.sleep(1.5)
        elegido = next((d for d in docs if _sin_tildes(_limpiar_html(d.get("title", ""))) == _sin_tildes(tema)), None)
        if elegido is None or not elegido.get("fullsummary"):
            faltan.append(tema)
            continue
        titulo = _limpiar_html(elegido["title"])
        if elegido["url"] in vistos:
            continue
        vistos.add(elegido["url"])
        filas.append({
            "id": _id(titulo),
            "titulo": titulo,
            "url": elegido["url"],
            "texto": _limpiar_html(elegido["fullsummary"]),
            "fuente": "MedlinePlus en español",
            "licencia": ATRIBUCION,
            "descargado": date.today().isoformat(),
            "buscado_como": tema,
        })
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    with SALIDA.open("w", encoding="utf-8", newline="\n") as f:
        for fila in sorted(filas, key=lambda x: x["id"]):
            f.write(json.dumps(fila, ensure_ascii=False) + "\n")
    print(f"{len(filas)} temas en {SALIDA}")
    for t in faltan:
        print(f"sin resultado: {t}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
