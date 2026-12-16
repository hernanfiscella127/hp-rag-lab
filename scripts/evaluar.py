"""Evalúa una configuración con datos/preguntas.jsonl y escribe el reporte en reportes/.

  python scripts/evaluar.py                                  # BM25 + extractivo, sin Ollama (lo que corre el CI)
  python scripts/evaluar.py --ollama --modo hibrido --juez   # vectores + modelo de lenguaje + juez de fidelidad
  python scripts/evaluar.py --ollama --modo hibrido --motor langgraph   # lo mismo, armado con LangGraph
  python scripts/evaluar.py --minimos hit@k=0.95,abstencion_correcta=0.9   # falla si no llega
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hp_rag.evaluacion import JuezOllama, cargar_preguntas, evaluar  # noqa: E402
from hp_rag.ollama import ClienteOllama  # noqa: E402
from hp_rag.sistema import Configuracion, armar  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", default="bm25", choices=["bm25", "vector", "hibrido"])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--ollama", action="store_true", help="usar Ollama (vectores y modelo de lenguaje)")
    ap.add_argument("--motor", default="propio", choices=["propio", "langgraph"], help="cómo se arma la respuesta")
    ap.add_argument("--juez", action="store_true", help="juez de fidelidad con el modelo de lenguaje")
    ap.add_argument("--minimos", default="", help="metrica=valor,… ; sale con 1 si alguna queda abajo")
    ap.add_argument("--preguntas", type=Path, default=None, help="otro set (p. ej. datos/preguntas-validacion.jsonl)")
    ap.add_argument("--salida", type=Path, default=Path("reportes"))
    a = ap.parse_args()

    conf = Configuracion.desde_entorno()
    conf.usar_ollama = a.ollama
    conf.motor = a.motor
    s = armar(conf)
    if a.modo not in s.buscador.modos:
        sys.exit(f"El modo {a.modo} necesita el modelo de vectores: {'; '.join(s.avisos)}")
    juez = JuezOllama(ClienteOllama(conf.ollama_url), conf.modelo_chat) if a.juez else None
    rep = evaluar(s.buscador, cargar_preguntas(a.preguntas) if a.preguntas else cargar_preguntas(), k=a.k, modo=a.modo, generador=s.generador, juez=juez)

    a.salida.mkdir(exist_ok=True)
    sufijo = f"-{a.preguntas.stem}" if a.preguntas else ""
    archivo = a.salida / f"evaluacion-{a.modo}-{rep.generador.replace(':', '_')}{sufijo}.md"
    archivo.write_text(rep.markdown(), encoding="utf-8")
    metricas = rep.metricas()
    for k, v in metricas.items():
        print(f"{k:24} {v}")
    print(f"\nReporte: {archivo}")

    fallas = []
    for par in filter(None, a.minimos.split(",")):
        nombre, minimo = par.split("=")
        if metricas.get(nombre, 0) < float(minimo):
            fallas.append(f"{nombre} = {metricas.get(nombre)} < {minimo}")
    for f in fallas:
        print(f"::error::{f}")
    return 1 if fallas else 0


if __name__ == "__main__":
    sys.exit(main())
