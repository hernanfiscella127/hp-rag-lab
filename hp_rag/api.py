"""API HTTP: uvicorn hp_rag.api:app"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import sistema
from .fragmentos import Fragmento

ESTADO: dict[str, sistema.Sistema] = {}

AVISO = ("Información general de MedlinePlus (National Library of Medicine). No reemplaza la consulta "
         "con un profesional de la salud.")


@asynccontextmanager
async def ciclo(app: FastAPI):
    ESTADO["s"] = sistema.armar()
    yield
    ESTADO.clear()


app = FastAPI(title="hp-rag-lab", version="0.1.0", lifespan=ciclo,
              description="Preguntas con respuesta citada sobre documentos de salud de dominio público.")


class Pedido(BaseModel):
    pregunta: str = Field(min_length=3, max_length=500)
    k: int = Field(4, ge=1, le=10)
    modo: str = Field("hibrido", pattern="^(bm25|vector|hibrido)$")


class Fuente(BaseModel):
    n: int
    id: str
    titulo: str
    seccion: str
    url: str
    texto: str
    puntaje: float

    @classmethod
    def de(cls, n: int, f: Fragmento, puntaje: float) -> "Fuente":
        return cls(n=n, id=f.id, titulo=f.titulo, seccion=f.seccion, url=f.url, texto=f.texto, puntaje=puntaje)


class RespuestaApi(BaseModel):
    respuesta: str
    abstuvo: bool
    citas: list[int]
    fuentes: list[Fuente]
    modo: str
    generador: str
    ms: float
    pasos: list[str] = []
    aviso: str = AVISO


@app.get("/salud")
def salud() -> dict:
    s = ESTADO["s"]
    return {"estado": "ok", "fragmentos": len(s.buscador.fragmentos), "modos": list(s.buscador.modos),
            "generador": getattr(s.generador, "modelo", "extractivo"), "avisos": s.avisos}


@app.post("/buscar", response_model=list[Fuente])
def buscar(p: Pedido) -> list[Fuente]:
    res = ESTADO["s"].buscador.buscar(p.pregunta, p.k, p.modo)
    return [Fuente.de(n, r.fragmento, r.puntaje) for n, r in enumerate(res, 1)]


@app.post("/preguntar", response_model=RespuestaApi)
def preguntar(p: Pedido) -> RespuestaApi:
    s = ESTADO["s"]
    t0 = time.perf_counter()
    modo = p.modo if p.modo in s.buscador.modos else "bm25"
    res = s.buscador.buscar(p.pregunta, p.k, modo)
    r = s.generador.generar(p.pregunta, res)
    return RespuestaApi(
        respuesta=r.texto, abstuvo=r.abstuvo, citas=r.citas,
        # Sólo las fuentes citadas: lo demás no respalda nada de la respuesta.
        fuentes=[Fuente.de(n, x.fragmento, x.puntaje) for n, x in enumerate(res, 1) if n in r.citas],
        modo=modo, generador=r.generador, pasos=r.pasos, ms=round((time.perf_counter() - t0) * 1000, 1))
