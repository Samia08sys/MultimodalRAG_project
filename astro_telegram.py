"""AstroCrew (projet MaintiDoc Astro) — bot Telegram avec avatar parlant (étape 7).

Le professeur écrit, envoie un message vocal ou une bulle vidéo au bot ; le bot :
  1. vérifie que l'expéditeur est autorisé (liste d'identifiants Telegram, secret TELEGRAM_ALLOWED_IDS) ;
  2. transcrit la voix (faster-whisper, langue détectée automatiquement) ;
  3. pose la question à l'orchestrateur (mêmes sous-agents, mêmes contrôles d'accès que l'interface Gradio) ;
  4. répond par écrit (avec sources) PUIS par une bulle vidéo de l'avatar qui lit la réponse.
Une demande (corrigé, séance…) est confirmée par des boutons « Confirmer / Annuler » : approbation humaine.

Limite assumée : l'API des bots Telegram ne permet pas à un bot de décrocher un APPEL vidéo en direct (WhatsApp
Business non plus pour un avatar vidéo). La démonstration réaliste est donc un échange par messages vocaux /
vidéo, avec une réponse vidéo de l'avatar en ~20 à 60 s.

Secrets : TELEGRAM_BOT_TOKEN (de @BotFather), TELEGRAM_ALLOWED_IDS (ex. « 123456789,987654321 »).
Rôle du compte du bot : TELEGRAM_ROLE (défaut « apprenant », moindre privilège).
"""
from __future__ import annotations

import asyncio
import os
import tempfile
import threading
from pathlib import Path

import astro_security as S
import astro_avatar as AV

ROLE = os.getenv("TELEGRAM_ROLE", "apprenant")
WHISPER_MODEL = os.getenv("MAINTIDOC_WHISPER", "small")
_whisper = None


def allowed_ids() -> set[int]:
    raw = os.getenv("TELEGRAM_ALLOWED_IDS", "")
    return {int(x) for x in raw.replace(";", ",").split(",") if x.strip().lstrip("-").isdigit()}


def _to_wav(path: str) -> str:
    """Vocal Telegram (OGG/Opus) ou bulle vidéo (MP4) -> WAV 16 kHz mono, format le plus sûr pour Whisper."""
    import subprocess
    out = str(Path(path).with_suffix(".wav"))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", path, "-ac", "1", "-ar", "16000", out], check=True)
    return out


def _load_whisper():
    """Modèle Whisper téléchargé par huggingface_hub directement (le téléchargeur interne de faster-whisper n'est plus
    compatible avec les versions récentes de huggingface_hub : TypeError), puis chargé depuis le dossier local."""
    global _whisper
    if _whisper is None:
        import ctranslate2
        from faster_whisper import WhisperModel
        repo = WHISPER_MODEL if "/" in WHISPER_MODEL else f"Systran/faster-whisper-{WHISPER_MODEL}"
        local = WHISPER_MODEL if os.path.isdir(WHISPER_MODEL) else None
        if local is None:
            from huggingface_hub import snapshot_download
            local = snapshot_download(repo, allow_patterns=["config.json", "preprocessor_config.json", "model.bin",
                                                            "tokenizer.json", "vocabulary.*"])
        cuda = ctranslate2.get_cuda_device_count() > 0
        _whisper = WhisperModel(local, device="cuda" if cuda else "cpu", compute_type="float16" if cuda else "int8")
    return _whisper


def _read_wav(path: str):
    """WAV 16 kHz mono -> tableau float32 (on évite le décodeur PyAV de faster-whisper, source d'erreurs)."""
    import wave
    import numpy as np
    with wave.open(path, "rb") as w:
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return data.astype(np.float32) / 32768.0


# vocabulaire du corpus donné à Whisper : « Webb » (pas « web »), « nébuleuse », « Céphéides »…
WHISPER_PROMPT = ("Astronomie : télescope James Webb, Hubble, nébuleuse planétaire, nébuleuse de l'Œil de Chat, "
                  "Céphéides, M100, M12, amas globulaire, supernova SN 1987A, Grande Ourse, VLT, ESO, ESA, NASA. "
                  "James Webb Space Telescope, Webb's primary mirror, Cepheid, nebula.")


def transcribe(path: str) -> tuple[str, str]:
    audio = _read_wav(_to_wav(path))
    model = _load_whisper()
    try:
        segments, info = model.transcribe(audio, vad_filter=True, beam_size=1, initial_prompt=WHISPER_PROMPT)
        segments = list(segments)
    except Exception:                                   # filtre de silence (VAD) indisponible : sans filtre
        segments, info = model.transcribe(audio, vad_filter=False, beam_size=1, initial_prompt=WHISPER_PROMPT)
        segments = list(segments)
    text = " ".join(s.text.strip() for s in segments).strip()
    return fix_transcript(text), ("en" if info.language == "en" else "fr")


def fix_transcript(text: str) -> str:
    """Corrige les confusions fréquentes de Whisper sur les noms du corpus."""
    import re
    if not re.search(r"\b(site|page|internet|navigateur|browser|website)\b", text, re.I):
        text = re.sub(r"\b[Ww]e[bp]{1,2}(['’]s)?\b", lambda m: "Webb" + (m.group(1) or ""), text)
    text = re.sub(r"(?<![\wn])[ée]buleuse", "nébuleuse", text, flags=re.I)
    text = re.sub(r"\bc[ée]ph[ée]i?des?\b", lambda m: "Céphéides" if m.group(0).endswith("s") else "Céphéide", text, flags=re.I)
    return text


def _caption(im: dict, limit: int = 300) -> str:
    """Légende de photo : titre du document, page, puis la légende d'origine coupée proprement (fin de phrase/mot)."""
    head = f"{im.get('titre') or im['document_id']} — p. {im['page']}"
    cap = " ".join(AV.strip_symbols(im.get("caption") or "").split())
    if not cap:
        return head[:limit]
    room = limit - len(head) - 3
    if len(cap) > room:
        cut = cap[:room]
        cap = cut[:cut.rfind(". ") + 1] if ". " in cut[room // 2:] else cut[:cut.rfind(" ")] + "…"
    return f"{head}\n{cap}"


class AstroTelegramBot:
    def __init__(self, assistant, token: str | None = None, avatar_image: str | None = None, video: bool = True):
        self.assistant = assistant
        self.token = token or os.environ.get("TELEGRAM_BOT_TOKEN", "")
        if not self.token:
            raise ValueError("Secret TELEGRAM_BOT_TOKEN manquant (créer le bot avec @BotFather).")
        self.avatar_image, self.video = avatar_image, video
        self.pending: dict[str, dict] = {}            # clé courte -> {thread_id, brouillon, chat_id}
        self._loop, self._app, self._thread = None, None, None

    def _principal(self, tg_user) -> S.Principal:
        return S.service_principal(f"telegram.{tg_user.id}", f"Telegram {tg_user.first_name or tg_user.id}", ROLE)

    # ------------------------------------------------------------------------------------ handlers
    async def _guard(self, update) -> bool:
        uid = update.effective_user.id if update.effective_user else None
        if uid not in allowed_ids():
            S.log_event("telegram_denied", f"telegram.{uid}", reason="not_allowlisted")
            await update.effective_message.reply_text(
                "Accès non autorisé à ce bot. Communiquez cet identifiant à l'administratrice : " + str(uid))
            return False
        return True

    async def start(self, update, context):
        if not await self._guard(update):
            return
        await update.message.reply_text(
            "Bonjour, je suis l'avatar IA de AstroCrew. Posez votre question d'astronomie par écrit, par "
            "message vocal ou en bulle vidéo (français ou anglais) : je réponds par écrit avec les sources, puis en "
            "vidéo. Vous pouvez aussi envoyer une photo : je dis si elle figure dans les documents. /id affiche votre "
            "identifiant Telegram.")

    async def show_id(self, update, context):
        await update.message.reply_text(f"Votre identifiant Telegram : {update.effective_user.id}")

    async def on_message(self, update, context):
        if not await self._guard(update):
            return
        msg = update.effective_message
        try:
            lang_hint = None
            if msg.voice or msg.video_note or msg.audio or msg.video:
                media = msg.voice or msg.video_note or msg.audio or msg.video
                await msg.reply_text("🎙️ Message reçu, je l'écoute…")
                await msg.chat.send_action("typing")
                f = await media.get_file()
                path = Path(tempfile.mkdtemp()) / ("entree.mp4" if (msg.video_note or msg.video) else "entree.ogg")
                await f.download_to_drive(str(path))
                question, lang_hint = await asyncio.to_thread(transcribe, str(path))
                if not question:
                    await msg.reply_text("Je n'ai pas compris l'audio, pouvez-vous répéter un peu plus fort ?")
                    return
                await msg.reply_text(f"🎙️ « {question} »", do_quote=True)
            else:
                question = (msg.text or msg.caption or "").strip()
            photo_path = None
            if msg.photo:                                  # photo envoyée : recherche image -> image dans le corpus
                f = await msg.photo[-1].get_file()
                photo_path = str(Path(tempfile.mkdtemp()) / "photo.jpg")
                await f.download_to_drive(photo_path)
                question = question or "Décris cette image."
            if not question:
                return
            if not (msg.voice or msg.video_note or msg.audio or msg.video):
                await msg.reply_text("⏳ Question reçue, l'équipage cherche dans les documents…", do_quote=True)
            await msg.chat.send_action("typing")
            p = self._principal(update.effective_user)
            res = await asyncio.to_thread(self.assistant.ask, p, question, photo_path)
            res["question"] = question
            await self._reply(update, res, lang_hint or res.get("langue") or "fr")
        except Exception as exc:                       # jamais de silence : l'utilisateur est prévenu
            S.log_event("telegram_error", f"telegram.{update.effective_user.id}", reason=type(exc).__name__)
            import traceback
            print(f"[telegram] erreur : {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            await msg.reply_text(do_quote=True, text=f"Désolée, une erreur est survenue ({type(exc).__name__}). Réessayez dans un instant.")

    async def _reply(self, update, res: dict, lang: str):
        from telegram import InlineKeyboardButton, InlineKeyboardMarkup
        msg = update.effective_message
        if res.get("en_attente"):
            d = res["en_attente"]["brouillon"]
            key = res["thread_id"][:8]
            self.pending[key] = {"thread_id": res["thread_id"], "brouillon": d, "user": update.effective_user.id}
            kb = InlineKeyboardMarkup([[InlineKeyboardButton("✅ Confirmer", callback_data=f"ok:{key}"),
                                        InlineKeyboardButton("❌ Annuler", callback_data=f"no:{key}")]])
            await msg.reply_text(do_quote=True, text=f"Demande préparée — {d['libelle']}\nObjet : {d['objet']}\n{d['description'][:300]}\n\n"
                                 "Rien n'est envoyé sans votre confirmation.", reply_markup=kb)
            return
        text = res.get("reponse") or "…"
        src = [f"[{e['ref']}] {e.get('titre', e['document_id'])} p.{e['page']}" for e in (res.get("evidence") or [])[:4]]
        q = (res.get("question") or "").strip()
        head = f"❓ « {q[:120]}{'…' if len(q) > 120 else ''} »\n\n" if q else ""
        await msg.reply_text(head + text + ("\n\nSources :\n" + "\n".join(src) if src else ""), do_quote=True)
        for im in (res.get("images") or [])[:3]:
            if im.get("image_path") and os.path.exists(im["image_path"]):
                with open(im["image_path"], "rb") as fh:
                    await msg.reply_photo(fh, caption=_caption(im), do_quote=True)
        if self.video and res.get("statut") in ("ok", "extractif", "abstention"):
            await msg.chat.send_action("record_video_note")
            try:
                out = await asyncio.to_thread(AV.make_avatar_video, text, lang, self.avatar_image)
                with open(out["video"], "rb") as fh:
                    await msg.reply_video_note(fh, length=AV.SIZE, do_quote=True)
            except Exception as exc:
                S.log_event("avatar_failed", None, reason=type(exc).__name__)
                await msg.reply_text("(La vidéo de l'avatar n'a pas pu être produite ; la réponse écrite fait foi.)")

    async def on_button(self, update, context):
        q = update.callback_query
        await q.answer()
        action, key = (q.data or ":").split(":", 1)
        item = self.pending.pop(key, None)
        if not item or item["user"] != update.effective_user.id:
            await q.edit_message_text("Cette demande n'est plus en attente.")
            return
        p = self._principal(update.effective_user)
        res = await asyncio.to_thread(self.assistant.resume, p, item["thread_id"], action == "ok",
                                      item["brouillon"] if action == "ok" else None)
        await q.edit_message_text(res.get("reponse") or "…")

    # ------------------------------------------------------------------------------------ cycle de vie
    def _build(self):
        from telegram.ext import Application, CallbackQueryHandler, CommandHandler, MessageHandler, filters
        app = Application.builder().token(self.token).build()
        app.add_handler(CommandHandler("start", self.start))
        app.add_handler(CommandHandler("id", self.show_id))
        app.add_handler(CallbackQueryHandler(self.on_button))

        async def on_error(update, context):
            print(f"[telegram] erreur non gérée : {context.error!r}", flush=True)
        app.add_error_handler(on_error)
        app.add_handler(MessageHandler((filters.TEXT & ~filters.COMMAND) | filters.VOICE | filters.VIDEO_NOTE |
                                       filters.AUDIO | filters.VIDEO | filters.PHOTO, self.on_message))
        return app

    def start_background(self):
        """Démarre le bot dans un thread (Colab : la cellule rend la main, l'interface Gradio reste utilisable)."""
        ready = threading.Event()

        async def main():
            self._app = self._build()
            await self._app.initialize()
            await self._app.start()
            await self._app.updater.start_polling(drop_pending_updates=True)
            ready.set()
            self._stop = asyncio.Event()
            await self._stop.wait()
            await self._app.updater.stop()
            await self._app.stop()
            await self._app.shutdown()

        def run():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._loop.run_until_complete(main())

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        ready.wait(30)
        return self

    def stop(self):
        if self._loop and getattr(self, "_stop", None):
            self._loop.call_soon_threadsafe(self._stop.set)
            self._thread.join(15)
