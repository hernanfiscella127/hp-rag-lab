"""Cliente mínimo de la API de Ollama (https://github.com/ollama/ollama/blob/main/docs/api.md)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

import numpy as np


class ErrorOllama(RuntimeError):
    pass


class ClienteOllama:
    # 5 minutos: la primera llamada carga el modelo en memoria (con 7B puede pasar de 2 minutos).
    def __init__(self, url: str = "http://localhost:11434", timeout: float = 300):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _post(self, ruta: str, cuerpo: dict) -> dict:
        pedido = urllib.request.Request(
            f"{self.url}{ruta}", data=json.dumps(cuerpo).encode(), headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(pedido, timeout=self.timeout) as r:
                return json.loads(r.read())
        except (urllib.error.URLError, TimeoutError) as e:
            raise ErrorOllama(f"Ollama no respondió en {self.url}{ruta}: {e}") from e

    def modelos(self) -> list[str]:
        try:
            with urllib.request.urlopen(f"{self.url}/api/tags", timeout=5) as r:
                return [m["name"] for m in json.loads(r.read()).get("models", [])]
        except (urllib.error.URLError, TimeoutError):
            return []

    def tiene(self, modelo: str) -> bool:
        nombres = self.modelos()
        return modelo in nombres or f"{modelo}:latest" in nombres

    def embeddings(self, textos: list[str], modelo: str, lote: int = 32) -> np.ndarray:
        vectores = []
        for i in range(0, len(textos), lote):
            r = self._post("/api/embed", {"model": modelo, "input": textos[i : i + lote]})
            vectores.extend(r["embeddings"])
        return np.asarray(vectores, dtype=np.float32)

    def chat(self, mensajes: list[dict], modelo: str, formato_json: bool = False) -> str:
        cuerpo = {"model": modelo, "messages": mensajes, "stream": False, "options": {"temperature": 0, "seed": 7}}
        if formato_json:
            cuerpo["format"] = "json"
        return self._post("/api/chat", cuerpo)["message"]["content"]
