"""AstroCrew (projet MaintiDoc Astro) — avatar parlant (étape 7) : texte -> voix -> vidéo de l'avatar.

Chaîne :
  1. texte de la réponse nettoyé pour l'oral (références [S1], markdown, URL retirés ; ≤ ~55 s de parole) ;
  2. synthèse vocale : edge-tts (voix neuronales FR/EN, gratuites, internet requis), repli gTTS ;
  3. vidéo :
     * moteur « anime » (par défaut, processeur) : la BOUCHE s'ouvre et se ferme au rythme de la voix (enveloppe
       sonore), avec de légers mouvements de tête ; visage repéré automatiquement (détecteur OpenCV + couleur des
       lèvres). Rapide (quelques secondes), sans GPU ;
     * moteur « photo » (secours) : la photo avec un léger zoom animé et la forme d'onde ;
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


def strip_symbols(text: str) -> str:
    """Retire emojis, pictogrammes, sélecteurs de variante et caractères privés (glyphes de police des PDF) : la voix
    lirait sinon leur nom (« visage n'en croyant pas ses yeux »…)."""
    import unicodedata
    out = []
    for ch in text or "":
        cat = unicodedata.category(ch)
        if ch not in "°′″" and cat in ("So", "Sk", "Cs", "Co", "Cn") or 0xFE00 <= ord(ch) <= 0xFE0F or ord(ch) in (0x200D, 0x20E3) \
                or 0x1F000 <= ord(ch) <= 0x1FAFF:
            out.append(" ")
        else:
            out.append(ch)
    return re.sub(r"[ \t]+", " ", "".join(out))


def spoken_text(answer: str, lang: str = "fr") -> str:
    t = strip_symbols(answer or "")
    t = re.sub(r"\[S\d+\]", "", t)
    t = re.sub(r"\s[—–]\s", ", ", t)
    # « (p. 7, 8) » -> « pages 7 et 8 » : la voix lisait « 8) » comme un smiley (« n'en croyant pas ses yeux »)
    def _pages(m):
        nums = re.findall(r"\d+", m.group(1))
        if len(nums) == 1:
            return f", page {nums[0]},"
        return ", pages " + ", ".join(nums[:-1]) + (" and " if lang == "en" else " et ") + nums[-1] + ","
    t = re.sub(r"\(\s*p(?:ages?|p?\.)\s*([\d,\s\-–et]+)\)", _pages, t)
    t = re.sub(r"\bp\.\s?(\d)", r"page \1", t)
    t = t.replace("«", "").replace("»", "")
    # plus aucune parenthèse ni émoticône textuelle (« 8) », « :) », « ;-) », « :D », « xD »…)
    t = re.sub(r"(?<!\w)[:;=8xX]-?[()\[\]DPpOo3](?!\w)", " ", t)
    t = re.sub(r"[()\[\]{}]", ", ", t)
    t = re.sub(r"\s*,\s*(,\s*)+", ", ", t)
    t = re.sub(r",\s*([.!?])", r"\1", t)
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


# ====================================================== moteur « anime » : bouche synchronisée ========
FPS = 25
CASCADE = Path(__file__).resolve().parent / "assets" / "haarcascade_frontalface_default.xml"


def _load_rgb(image: Path):
    import numpy as np
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(image)).convert("RGB")
    return np.asarray(im)


def _find_face(rgb):
    """Boîte du visage (x, y, w, h) : détecteur de Haar d'OpenCV ; à défaut, centre de l'image."""
    import cv2
    h, w = rgb.shape[:2]
    scale = 640 / max(h, w) if max(h, w) > 640 else 1.0
    small = cv2.resize(rgb, (int(w * scale), int(h * scale))) if scale != 1.0 else rgb
    det = cv2.CascadeClassifier(str(CASCADE))
    faces = det.detectMultiScale(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), 1.1, 5, minSize=(60, 60)) if not det.empty() else []
    if len(faces):
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        return tuple(int(v / scale) for v in (x, y, fw, fh))
    side = int(min(h, w) * 0.5)
    return ((w - side) // 2, int(h * 0.2), side, side)


def _square_crop(rgb, face):
    """Cadrage tête-épaules carré autour du visage, redimensionné en SIZE×SIZE."""
    import cv2
    h, w = rgb.shape[:2]
    x, y, fw, fh = face
    side = int(min(max(fw, fh) * 2.1, h, w))
    cx, cy = x + fw / 2, y + fh * 0.62
    x0 = int(min(max(cx - side / 2, 0), w - side))
    y0 = int(min(max(cy - side / 2, 0), h - side))
    crop = rgb[y0:y0 + side, x0:x0 + side]
    k = SIZE / side
    out = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    return out, ((x - x0) * k, (y - y0) * k, fw * k, fh * k)


def _find_mouth(rgb, face):
    """Ligne des lèvres et largeur de la bouche : zone la plus « rouge » (canal a* de Lab) du bas du visage."""
    import cv2
    import numpy as np
    x, y, fw, fh = face
    x0, x1 = int(x + 0.22 * fw), int(x + 0.78 * fw)
    y0, y1 = int(y + 0.60 * fh), int(min(rgb.shape[0] - 1, y + 0.95 * fh))
    roi = rgb[y0:y1, x0:x1]
    guess = (x + fw / 2, y + 0.80 * fh, 0.36 * fw)
    if roi.size == 0:
        return guess
    a = cv2.cvtColor(roi, cv2.COLOR_RGB2LAB)[:, :, 1].astype(np.float32)
    a = cv2.GaussianBlur(a, (0, 0), 2)
    thr = np.percentile(a, 90)
    mask = a >= thr
    if mask.sum() < 20:
        return guess
    ys, xs = np.nonzero(mask)
    row = np.argmax(np.bincount(ys, weights=a[ys, xs] - thr))
    cols = xs[np.abs(ys - row) <= 3]
    mx = x0 + (np.percentile(cols, 5) + np.percentile(cols, 95)) / 2
    mw = max(0.25 * fw, min(0.5 * fw, np.percentile(cols, 95) - np.percentile(cols, 5)))
    my = y0 + row
    if not (y + 0.62 * fh <= my <= y + 0.92 * fh):
        return guess
    return (float(mx), float(my), float(mw))


def _envelope(audio: Path, n_frames: int):
    """Ouverture de la bouche (0-1) par image : énergie de la voix, lissée deux fois (pas de saccades)."""
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(audio), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
    hop = 16000 // FPS
    n = max(1, min(n_frames, len(x) // hop))
    rms = np.array([np.sqrt(np.mean(x[i * hop:(i + 1) * hop] ** 2) + 1e-9) for i in range(n)])
    ref = np.percentile(rms, 95) or 1.0
    e = np.clip((rms / ref - 0.15) / 0.85, 0, 1) ** 0.9
    out, v = np.zeros_like(e), 0.0
    for i, t in enumerate(e):                       # attaque douce, relâchement plus lent
        v = v + (0.45 if t > v else 0.22) * (t - v)
        out[i] = v
    k = np.array([1, 2, 3, 2, 1], np.float32)
    out = np.convolve(out, k / k.sum(), mode="same")  # second lissage : mouvement fluide
    return np.pad(out, (0, max(0, n_frames - len(out))))


def _smooth_noise(t: float, seeds) -> float:
    """Mouvement lent et irrégulier (somme de sinus incommensurables) : évite l'effet métronome."""
    import math
    return sum(math.sin(2 * math.pi * t / p + s) / (k + 1) for k, (p, s) in enumerate(seeds))


def video_anime(image: Path, audio: Path, out_mp4: Path, label: str = "avatar IA - AstroCrew") -> Path:
    """Animation discrète de la VRAIE photo : la mâchoire descend légèrement avec la voix, l'ouverture entre les
    lèvres est un simple ombrage de la photo elle-même (aucun dessin ajouté), respiration et micro-mouvements de tête."""
    import cv2
    import numpy as np
    rgb = _load_rgb(image)
    base, face = _square_crop(rgb, _find_face(rgb))
    fx, fy, fw, fh = face
    mx, my, mw = _find_mouth(base, face)
    dur = max(1.0, _duration(audio))
    n = int(dur * FPS) + 1
    env = _envelope(audio, n)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    wx = np.exp(-((xx - mx) / (0.85 * mw)) ** 2)
    t = (yy - my) / fh
    wy = np.where(t < 0, 0, np.where(t < 0.06, t / 0.06, np.clip(1 - (t - 0.06) / 0.40, 0, 1))).astype(np.float32)
    weight = (wx * wy).astype(np.float32)
    # lèvre supérieure : se soulève à peine (quelques dixièmes de pixel par unité d'ouverture)
    wu = (wx * np.exp(-((yy - my + 0.03 * fh) / (0.03 * fh)) ** 2)).astype(np.float32)
    drop_max = 0.065 * fh                           # ouverture maximale modeste (≈ 4-5 % de la hauteur du visage)
    shadow = (base.astype(np.float32) * np.array([0.30, 0.17, 0.19], np.float32)).astype(np.uint8)  # ombre de la photo
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}", "-r", str(FPS),
           "-i", "-", "-i", str(audio), "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", "20",
           "-c:a", "aac", "-b:a", "96k", "-shortest", "-movflags", "+faststart", str(out_mp4)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    rng = np.random.default_rng(11)
    seeds = [[(p, rng.uniform(0, 6.28)) for p in ps] for ps in ((5.3, 2.9, 1.7), (4.1, 2.3, 1.3), (6.7, 3.7))]
    for i in range(n):
        a = float(env[i])
        d = a * drop_max
        frame = base
        if d > 0.25:
            frame = cv2.remap(base, xx, yy - d * weight + 0.25 * d * wu, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            mask = np.zeros((SIZE, SIZE), np.float32)
            cv2.ellipse(mask, (int(mx), int(my + d * 0.40)), (max(2, int(0.38 * mw)), max(1, int(0.50 * d))),
                        0, 0, 360, 1.0, -1, cv2.LINE_AA)
            mask = cv2.GaussianBlur(mask, (0, 0), 1.6 + 0.08 * d)[..., None] * min(1.0, 0.55 + a)
            sh = cv2.remap(shadow, xx, yy - d * weight, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            frame = (frame * (1 - mask) + sh * mask).astype(np.uint8)
        tt = i / FPS
        ang = 0.9 * _smooth_noise(tt, seeds[0]) + 0.35 * a * _smooth_noise(tt * 1.6, seeds[1])
        ty = 1.4 * _smooth_noise(tt, seeds[2]) - 0.8 * a
        breath = 1.0 + 0.004 * np.sin(2 * np.pi * tt / 4.2)
        M = cv2.getRotationMatrix2D((fx + fw / 2, fy + fh * 1.15), ang, breath)
        M[1, 2] += ty
        frame = cv2.warpAffine(frame, M, (SIZE, SIZE), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        cv2.rectangle(frame, (0, 0), (SIZE, 26), (10, 14, 22), -1)
        cv2.putText(frame, label, (12, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 236, 245), 1, cv2.LINE_AA)
        proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(proc.stderr.read().decode()[-400:])
    return out_mp4


SHORT_SPOKEN_CHARS = int(os.getenv("MAINTIDOC_AVATAR_CHARS", "240"))   # Telegram : l'essentiel, en ~12 s


def short_spoken(text: str, lang: str = "fr") -> str:
    """Version courte pour la vidéo : les 1-2 premières phrases (le détail est dans le message écrit)."""
    sents = re.split(r"(?<=[.!?])\s+", text)
    out = ""
    for st in sents:
        if out and len(out) + len(st) > SHORT_SPOKEN_CHARS:
            break
        out = f"{out} {st}".strip()
    if len(out) > SHORT_SPOKEN_CHARS + 80:
        cut = out[:SHORT_SPOKEN_CHARS]
        out = cut[:cut.rfind(" ")] + "…"
    return out


def make_avatar_video(answer: str, lang: str = "fr", image: Path | None = None, workdir: Path | None = None,
                      short: bool = False) -> dict:
    image = Path(image or AVATAR_IMAGE)
    if not image.is_file():
        raise FileNotFoundError(f"Photo de l'avatar introuvable : {image} (déposer avatar/avatar.jpg)")
    wd = Path(workdir or tempfile.mkdtemp(prefix="avatar_"))
    wd.mkdir(parents=True, exist_ok=True)
    text = spoken_text(answer, lang)
    if short:
        text = short_spoken(text, lang)
    audio = tts(text, lang, wd / "voix.mp3")
    raw = video_lipsync(image, audio, wd / "lipsync.mp4")
    engine = "lipsync"
    if raw:
        raw = to_video_note(raw, wd / "avatar.mp4")
    else:
        try:
            raw, engine = video_anime(image, audio, wd / "avatar.mp4"), "anime"
        except Exception:
            raw, engine = video_photo(image, audio, wd / "avatar.mp4"), "photo"
    return {"video": raw, "audio": audio, "texte_oral": text, "moteur": engine, "duree_s": round(_duration(raw), 1)}
