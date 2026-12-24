"""Client MCP (Streamable HTTP) pour les sous-agents + outils LangChain correspondants.

Le SDK MCP est asynchrone ; Gradio, Jupyter et LangGraph appellent du code synchrone. Le client tourne dans un
THREAD avec sa propre boucle d'événements et garde une session ouverte vers le serveur HTTP. Chaque appel est
borné par un délai ; les jetons ne sont jamais écrits dans les traces (ni locales ni LangSmith).
"""
from __future__ import annotations

import asyncio
import json
import os
import threading

from langsmith import traceable

MCP_URL = os.getenv("MAINTIDOC_MCP_URL", "http://127.0.0.1:8765/mcp")
CALL_TIMEOUT_S = 30


def _safe(args: dict) -> dict:
    return {k: ("***" if "token" in k else v) for k, v in args.items()}


@traceable(run_type="tool", name="appel_mcp",
           process_inputs=lambda d: {"outil": d.get("tool"), "serveur": d.get("url"), "arguments": _safe(d.get("args") or {})})
def _traced_call(tool: str, url: str, args: dict, do):
    """Appel d'un outil du serveur MCP, visible dans LangSmith comme une étape « tool » (jetons masqués)."""
    return do()


class MCPClient:
    def __init__(self, url: str = MCP_URL, start_timeout: float = 30):
        self.url = url
        self._loop = asyncio.new_event_loop()
        self._ready, self._stop = threading.Event(), None
        self._session, self._error, self.tools = None, None, []
        self.calls: list[dict] = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        if not self._ready.wait(start_timeout):
            raise TimeoutError(f"Serveur MCP injoignable ({url}) en {start_timeout} s.")
        if self._error:
            raise RuntimeError(f"Serveur MCP indisponible ({url}) : {self._error}")

    def _run(self):
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._main())

    async def _main(self):
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client
        self._stop = asyncio.Event()
        try:
            async with streamable_http_client(self.url) as (read, write, _sid):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    self._session = session
                    self.tools = [t.name for t in (await session.list_tools()).tools]
                    self._ready.set()
                    await self._stop.wait()
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            self._ready.set()

    def call(self, tool: str, **args) -> dict:
        async def _call():
            res = await self._session.call_tool(tool, args)
            text = "".join(getattr(c, "text", "") for c in res.content)
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return {"error": "réponse non JSON", "detail": text[:300]}
        def do():
            try:
                return asyncio.run_coroutine_threadsafe(_call(), self._loop).result(CALL_TIMEOUT_S)
            except Exception as exc:
                return {"error": "appel MCP échoué", "detail": f"{type(exc).__name__}: {exc}"}
        out = _traced_call(tool, self.url, args, do)
        self.calls.append({"tool": tool, "args": _safe(args), "ok": "error" not in out})
        return out

    def close(self):
        if self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
            self._thread.join(10)


class LocalMCP:
    """Même interface sans réseau (tests et secours si le service HTTP est arrêté) : appelle directement la
    logique du serveur, contrôles d'accès compris."""
    def __init__(self):
        import astro_mcp_server as S
        self._S, self.url, self.calls = S, "local", []
        self.tools = list(S.TOOLS)

    def call(self, tool: str, **args) -> dict:
        out = _traced_call(tool, self.url, args, lambda: self._S.dispatch(tool, args))
        self.calls.append({"tool": tool, "args": _safe(args), "ok": "error" not in out})
        return out

    def close(self):
        pass


def connect(url: str = MCP_URL, allow_local: bool = True):
    try:
        return MCPClient(url)
    except Exception:
        if not allow_local:
            raise
        return LocalMCP()


def make_langchain_tools(client, user_token_getter):
    """Outils LangChain adossés au serveur MCP (lecture seule). Le jeton est injecté par l'application, jamais
    fourni par le modèle ; la création de demande n'est PAS exposée au modèle (approbation humaine obligatoire)."""
    from langchain_core.tools import StructuredTool

    def catalogue_objet(nom: str) -> dict:
        """Fiche d'un objet du ciel (type, constellation, distance indicative, document source)."""
        return client.call("catalogue_objet", nom=nom, user_token=user_token_getter())

    def lister_demandes(statut: str = "") -> dict:
        """Demandes pédagogiques visibles par l'utilisateur (statut : en_attente, approuvee, refusee)."""
        return client.call("lister_demandes", statut=statut, user_token=user_token_getter())

    return [StructuredTool.from_function(catalogue_objet), StructuredTool.from_function(lister_demandes)]
