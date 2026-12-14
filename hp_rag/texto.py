"""Normalización de texto en español para la búsqueda léxica (BM25)."""

from __future__ import annotations

import re
import unicodedata

# Abreviaturas habituales en una consulta de hipertensión pulmonar: se expanden antes de buscar, porque los
# documentos (escritos para pacientes) usan el nombre completo.
ABREVIATURAS = {
    "hp": "hipertension pulmonar",
    "htp": "hipertension pulmonar",
    "hap": "hipertension arterial pulmonar",
    "tep": "embolia pulmonar",
    "tvp": "trombosis venosa profunda",
    "ic": "insuficiencia cardiaca",
    "epoc": "enfermedad pulmonar obstructiva cronica epoc",
    "epid": "enfermedad pulmonar intersticial",
    "fpi": "fibrosis pulmonar idiopatica",
    "aos": "apnea obstructiva del sueno",
    "ccd": "cateterismo cardiaco",
    "eco": "ecocardiograma",
    "ett": "ecocardiograma",
    "o2": "oxigeno",
    "les": "lupus",
}

STOPWORDS = set(
    """a al algo algun alguna algunas alguno algunos ante antes aqui asi cada como con cual cuales cuando
    cuanto de del desde donde dos e el ella ellas ellos en entre era es esa esas ese eso esos esta estan estas
    este esto estos fue fueron ha han hay la las le les lo los mas me mi muy no nos o otra otras otro otros
    para pero poco por porque puede pueden que quien quienes se sea ser si sin sobre su sus tambien te tiene
    tienen todo todos tu un una unas uno unos usted ya y""".split()
)


def sin_tildes(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")


def normalizar(texto: str) -> str:
    return sin_tildes(texto).lower()


def _raiz(palabra: str) -> str:
    """Raíz liviana: sólo plurales y unas pocas terminaciones, para que «pulmones» y «pulmonar» no se separen
    de «pulmon». A propósito simple: un stemmer agresivo junta palabras clínicas distintas."""
    for fin in ("aciones", "acion", "ares", "ar", "es", "s"):
        if palabra.endswith(fin) and len(palabra) - len(fin) >= 4:
            return palabra[: -len(fin)]
    return palabra


def tokens(texto: str, expandir: bool = False) -> list[str]:
    palabras = re.findall(r"[a-z0-9]+", normalizar(texto))
    if expandir:
        palabras = [p2 for p in palabras for p2 in ABREVIATURAS.get(p, p).split()]
    return [_raiz(p) for p in palabras if p not in STOPWORDS and len(p) > 1]


def aclarar_siglas(pregunta: str) -> str:
    """«¿Cómo se trata un TEP?» → «¿Cómo se trata un TEP? (TEP: embolia pulmonar)». Para los vectores y para el
    modelo de lenguaje, que no saben qué sigla usa el servicio: sin esto, un TEP se respondía como una TVP."""
    vistas = []
    for palabra in re.findall(r"[A-Za-z0-9]+", pregunta):
        clave = palabra.lower()
        if clave in ABREVIATURAS and palabra.isupper() and palabra not in vistas:
            vistas.append(palabra)
    if not vistas:
        return pregunta
    return f"{pregunta} ({'; '.join(f'{s}: {ABREVIATURAS[s.lower()]}' for s in vistas)})"


def oraciones(texto: str) -> list[str]:
    partes = []
    for linea in texto.splitlines():
        partes.extend(o.strip() for o in re.split(r"(?<=[.!?])\s+", linea) if o.strip())
    return partes
