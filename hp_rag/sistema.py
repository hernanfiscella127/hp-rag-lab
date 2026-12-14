"""Arma buscador y generador según la configuración (variables de entorno), con caída a BM25 y extractivo
si Ollama o sus modelos no están."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from .buscador import Buscador, IndiceVectorial
from .fragmentos import cargar_corpus, fragmentar
from .generador import GeneradorExtractivo, GeneradorOllama
from .ollama import ClienteOllama, ErrorOllama

log = logging.getLogger("hp_rag")


@dataclass
class Configuracion:
    ollama_url: str = "http://localhost:11434"
    modelo_chat: str = "qwen2.5:7b"
    modelo_embed: str = "bge-m3"
    usar_ollama: bool = True
    cache: Path = Path(".cache")

    @classmethod
    def desde_entorno(cls) -> "Configuracion":
        return cls(
            ollama_url=os.getenv("OLLAMA_URL", cls.ollama_url),
            modelo_chat=os.getenv("MODELO_CHAT", cls.modelo_chat),
            modelo_embed=os.getenv("MODELO_EMBED", cls.modelo_embed),
            usar_ollama=os.getenv("USAR_OLLAMA", "1") not in ("0", "false", "no"),
            cache=Path(os.getenv("CACHE_DIR", ".cache")),
        )


@dataclass
class Sistema:
    buscador: Buscador
    generador: object
    avisos: list[str] = field(default_factory=list)


def armar(conf: Configuracion | None = None) -> Sistema:
    conf = conf or Configuracion.desde_entorno()
    fragmentos = fragmentar(cargar_corpus())
    avisos: list[str] = []
    vectorial = None
    generador: object = GeneradorExtractivo()
    if conf.usar_ollama:
        cliente = ClienteOllama(conf.ollama_url)
        if cliente.tiene(conf.modelo_embed):
            try:
                vectorial = IndiceVectorial(
                    fragmentos, lambda t: cliente.embeddings(t, conf.modelo_embed), conf.cache, conf.modelo_embed)
            except ErrorOllama as e:
                avisos.append(f"Sin vectores: {e}")
        else:
            avisos.append(f"Sin vectores: falta el modelo {conf.modelo_embed} en {conf.ollama_url} (sólo BM25).")
        if cliente.tiene(conf.modelo_chat):
            generador = GeneradorOllama(cliente, conf.modelo_chat)
        else:
            avisos.append(f"Sin modelo de lenguaje: falta {conf.modelo_chat} (respuesta extractiva).")
    for a in avisos:
        log.warning(a)
    return Sistema(Buscador(fragmentos, vectorial), generador, avisos)
