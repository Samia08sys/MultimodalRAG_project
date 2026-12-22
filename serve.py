"""Point d'entrée « production » (conteneur ou serveur) : agents + Gradio (+ bot Telegram si configuré).
Le serveur MCP est lancé à part (service « mcp » du docker-compose, ou `python astro_mcp_server.py`)."""
import os
import time

import astro_app
import astro_mcp_client as MCPC
import astro_security as S
from astro_agents import Assistant, Runtime
from astro_retrieval import AstroSearch

if __name__ == "__main__":
    S.base.load_env()
    if not S.list_users():
        S.init_demo_users()
    mcp = MCPC.connect(os.getenv("MAINTIDOC_MCP_URL", MCPC.MCP_URL), allow_local=False)
    search = AstroSearch.load()
    assistant = Assistant(Runtime(search, mcp))
    if os.getenv("TELEGRAM_BOT_TOKEN"):
        import astro_telegram as TG
        TG.AstroTelegramBot(assistant, avatar_image=os.getenv("MAINTIDOC_AVATAR_IMAGE")).start_background()
    astro_app.launch(assistant, mcp, search, share=os.getenv("MAINTIDOC_SHARE", "false") == "true",
                     port=int(os.getenv("PORT", "7860")))
    while True:
        time.sleep(3600)
