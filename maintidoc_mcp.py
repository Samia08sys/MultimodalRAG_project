"""Client MCP synchrone pour l'agent (ticket 4) + outils LangChain correspondants.

Le SDK MCP est asynchrone ; un notebook Jupyter et Streamlit ont des contraintes différentes sur les boucles
d'événements. Le client tourne donc dans un THREAD dédié avec sa propre boucle et garde UNE session ouverte
vers le serveur (lancé en sous-processus, transport stdio). Chaque appel est borné par un délai.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from pathlib import Path

import mcp_security as sec

SERVER_SCRIPT = Path(__file__).resolve().parent / "mcp_server.py"
SERVER_LOG = Path(__file__).resolve().parent / "mcp_server.log"
CALL_TIMEOUT_S = 30


class MCPClient:
    def __init__(self, server_script: Path = SERVER_SCRIPT):
        sec.get_secret()                                   # secret créé avant le lancement du serveur (hérité)
        self._script = server_script
        self._loop = asyncio.new_event_loop()
        self._ready, self._stop = threading.Event(), None
        self._session, self._error = None, None
        # Les messages d'erreur du serveur vont dans un VRAI fichier : dans Jupyter (surtout sous Windows),
        # sys.stderr n'a pas de descripteur (fileno) et le sous-processus ne pourrait pas démarrer.
        self._errlog = open(SERVER_LOG, "a", encoding="utf-8")
        self.calls: list[dict] = []                        # journal local des appels (traçabilité côté agent)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        if not self._ready.wait(60):
            raise TimeoutError("Le serveur MCP n'a pas démarré en 60 s.")
        if self._error:
            raise RuntimeError(f"Serveur MCP indisponible : {self._error}")

    def _run(self):
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._main())

    async def _main(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        params = StdioServerParameters(command=sys.executable, args=[str(self._script)], env=dict(os.environ),
                                       cwd=str(self._script.parent))
        self._stop = asyncio.Event()
        try:
            async with stdio_client(params, errlog=self._errlog) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    self._session = session
                    self.tools = [t.name for t in (await session.list_tools()).tools]
                    self._ready.set()
                    await self._stop.wait()
        except Exception as exc:                            # serveur absent, dépendance manquante…
            self._error = f"{type(exc).__name__}: {exc} (voir {SERVER_LOG.name})"
            self._ready.set()

    def call(self, tool: str, **args) -> dict:
        async def _call():
            res = await self._session.call_tool(tool, args)
            text = "".join(getattr(c, "text", "") for c in res.content)
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return {"error": "réponse non JSON", "detail": text[:300]}
        out = asyncio.run_coroutine_threadsafe(_call(), self._loop).result(CALL_TIMEOUT_S)
        safe_args = {k: ("***" if "token" in k else v) for k, v in args.items()}   # jamais de jeton dans les traces
        self.calls.append({"tool": tool, "args": safe_args, "ok": "error" not in out})
        return out

    def close(self):
        if self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
            self._thread.join(10)
        self._errlog.close()


def make_mcp_tools(client: MCPClient) -> dict:
    """Outils LangChain adossés au serveur MCP. Le jeton utilisateur est fourni par le graphe (identité
    authentifiée), jamais par le modèle ; create_ticket exige un jeton d'approbation émis par un humain."""
    from langchain_core.tools import StructuredTool

    def get_equipment_history(equipment_id: str, user_token: str) -> dict:
        """Historique des interventions d'un équipement (serveur MCP de maintenance)."""
        return client.call("get_equipment_history", equipment_id=equipment_id, user_token=user_token)

    def get_open_tickets(equipment_id: str, user_token: str) -> dict:
        """Tickets non clos d'un équipement (serveur MCP de maintenance)."""
        return client.call("get_open_tickets", equipment_id=equipment_id, user_token=user_token)

    def create_ticket(equipment_id: str, title: str, description: str, approval_token: str, user_token: str) -> dict:
        """Création d'un ticket après approbation humaine (jeton lié à l'utilisateur et au contenu exact)."""
        return client.call("create_ticket", equipment_id=equipment_id, title=title, description=description,
                           approval_token=approval_token, user_token=user_token)

    return {t.name: t for t in (StructuredTool.from_function(get_equipment_history),
                                StructuredTool.from_function(get_open_tickets),
                                StructuredTool.from_function(create_ticket))}