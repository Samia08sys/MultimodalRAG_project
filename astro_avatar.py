"""AstroCrew (projet MaintiDoc Astro) — avatar parlant (étape 7) : texte -> voix -> vidéo de l'avatar.

Chaîne :
  1. texte de la réponse nettoyé pour l'oral (références [S1], markdown, URL retirés ; ≤ ~55 s de parole) ;
  2. synthèse vocale : edge-tts (voix neuronales FR/EN, gratuites, internet requis), repli gTTS ;
  3. vidéo :
     * moteur « photo » (par défaut, toujours disponible) : la photo de l'avatar avec un léger zoom animé, un halo
       qui pulse au rythme de la voix et la forme d'onde -> MP4 carré 480×480 (format « bulle vidéo » Telegram) ;
     * moteur « lipsync » (facultatif) : une commande externe de synchronisation labiale (Wav2Lip, SadTalker…),
       donnée par MAINTIDOC_AVATAR_CMD avec les champs {image} {audio} {out}. Si elle échoue -> moteur « photo ».
Consentement : la photo et la voix de l'avatar sont celles de l'étudiante, avec son accord ; la vidéo porte la
mention « avatar IA » (transparence : l'interlocuteur sait qu'il parle à une IA).
"""
from __future__ import annotations

import asyncio
import os
import re
import shlex
import subprocess
import tempfile
from pathlib import Path

VOICES = {"fr": os.getenv("MAINTIDOC_VOICE_FR", "fr-FR-DeniseNeural"),
          "en": os.getenv("MAINTIDOC_VOICE_EN", "en-US-JennyNeural")}
AVATAR_IMAGE = Path(os.getenv("MAINTIDOC_AVATAR_IMAGE", Path(__file__).resolve().parent / "avatar" / "avatar.jpg"))
MAX_SPOKEN_CHARS = 650
SIZE = 480


def spoken_text(answer: str, lang: str = "fr") -> str:
    t = re.sub(r"\[S\d+\]", "", answer or "")
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"[*_`#>|]", "", t)
    t = re.sub(r"^\s*-\s*", "", t, flags=re.M)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s+([.,;:!?])", r"\1", t)
    if len(t) > MAX_SPOKEN_CHARS:
        cut = t[:MAX_SPOKEN_CHARS]
        t = cut[:cut.rfind(".") + 1] if "." in cut[200:] else cut + "…"
        t += " " + ({"fr": "Le détail et les sources sont dans le message écrit.",
                     "en": "Details and sources are in the text message."}[lang])
    return t


def _run(coro_factory):
    """Exécute une coroutine même si une boucle tourne déjà (Jupyter, bot Telegram) : thread dédié."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_factory())
    import threading
    box = {}
    th = threading.Thread(target=lambda: box.setdefault("r", asyncio.run(coro_factory())))
    th.start()
    th.join()
    return box.get("r")


def tts(text: str, lang: str, out_mp3: Path) -> Path:
    try:
        import edge_tts
        _run(lambda: edge_tts.Communicate(text, VOICES.get(lang, VOICES["fr"])).save(str(out_mp3)))
        if out_mp3.exists() and out_mp3.stat().st_size > 1000:
            return out_mp3
    except Exception:
        pass
    from gtts import gTTS                                           # repli
    gTTS(text, lang=lang).save(str(out_mp3))
    return out_mp3


def _duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 0.0


def video_photo(image: Path, audio: Path, out_mp4: Path, label: str = "avatar IA · AstroCrew") -> Path:
    """Photo animée (zoom lent) + halo pulsé par le volume + forme d'onde + mention « avatar IA »."""
    dur = max(1.0, _duration(audio))
    frames = int(dur * 25) + 25
    fc = (
        f"[0:v]scale={SIZE * 2}:{SIZE * 2}:force_original_aspect_ratio=increase,crop={SIZE * 2}:{SIZE * 2},"
        f"zoompan=z='min(zoom+0.0006,1.12)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={SIZE}x{SIZE}:fps=25[bg];"
        f"[1:a]asplit=2[a1][a2];"
        f"[a1]showwaves=s={SIZE}x70:mode=cline:colors=0x9fd3ff@0.85:rate=25[w];"
        f"[bg][w]overlay=0:H-90[v1];"
        f"[v1]drawbox=x=0:y=0:w=iw:h=34:color=black@0.45:t=fill,"
        f"drawtext=text='{label}':x=12:y=9:fontsize=16:fontcolor=white[v]"
    )
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-i", str(image), "-i", str(audio),
           "-filter_complex", fc, "-map", "[v]", "-map", "[a2]", "-t", f"{dur:.2f}",
           "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k",
           "-shortest", str(out_mp4)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:                                         # filtre drawtext sans police : version simple
        fc2 = fc.split(",drawbox")[0] + "[v]"
        cmd[cmd.index("-filter_complex") + 1] = fc2
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(res.stderr[-400:])
    return out_mp4


def video_lipsync(image: Path, audio: Path, out_mp4: Path) -> Path | None:
    tpl = os.getenv("MAINTIDOC_AVATAR_CMD")
    if not tpl:
        return None
    cmd = tpl.format(image=shlex.quote(str(image)), audio=shlex.quote(str(audio)), out=shlex.quote(str(out_mp4)))
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=600)
    return out_mp4 if res.returncode == 0 and out_mp4.exists() else None


def to_video_note(src: Path, out: Path) -> Path:
    """Telegram « bulle vidéo » : carré, ≤ 640 px, ≤ 60 s."""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vf",
                    f"crop='min(iw,ih)':'min(iw,ih)',scale={SIZE}:{SIZE}", "-t", "59", "-c:v", "libx264",
                    "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out)], check=True)
    return out


def make_avatar_video(answer: str, lang: str = "fr", image: Path | None = None, workdir: Path | None = None) -> dict:
    image = Path(image or AVATAR_IMAGE)
    if not image.is_file():
        raise FileNotFoundError(f"Photo de l'avatar introuvable : {image} (déposer avatar/avatar.jpg)")
    wd = Path(workdir or tempfile.mkdtemp(prefix="avatar_"))
    wd.mkdir(parents=True, exist_ok=True)
    text = spoken_text(answer, lang)
    audio = tts(text, lang, wd / "voix.mp3")
    raw = video_lipsync(image, audio, wd / "lipsync.mp4")
    engine = "lipsync" if raw else "photo"
    if raw:
        raw = to_video_note(raw, wd / "avatar.mp4")
    else:
        raw = video_photo(image, audio, wd / "avatar.mp4")
    return {"video": raw, "audio": audio, "texte_oral": text, "moteur": engine, "duree_s": round(_duration(raw), 1)}
