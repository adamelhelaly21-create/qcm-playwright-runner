"""Transcription audio 100 % locale (whisper.cpp + ffmpeg) quand aucune transcription texte n'est affichée.

Capture le flux audio d'une page (<audio src>, <source>, blob:, ou réponse réseau audio/*),
convertit en WAV 16 kHz mono via ffmpeg, puis transcrit sur CPU via whisper-cli.exe (-ng)
sans consommer de VRAM (zéro conflit avec le LLM local sur GPU).
"""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import httpx
from playwright.sync_api import Page, Response

logger = logging.getLogger("qcm_runner.audio")

_AUDIO_EXT_RE = re.compile(r"\.(?:mp3|wav|m4a|ogg|oga|opus|aac|flac|webm)(?:$|[?#])", re.IGNORECASE)
_AUDIO_MIME_RE = re.compile(r"^audio/|^application/ogg", re.IGNORECASE)
_AUDIO_URL_HINT_RE = re.compile(r"(?:audio|sound|voice|listen|speech|track|media|mp3|ogg|wav|m4a)", re.IGNORECASE)

AUDIO_HOOK_INIT_SCRIPT = """
() => {
  if (window.__qcmAudioHooked) return;
  window.__qcmAudioHooked = true;
  window.__qcmAudioUrls = [];
  window.__qcmDecodedAudioB64 = [];

  const recordUrl = (u) => {
    if (!u || typeof u !== 'string') return;
    const t = u.trim();
    if (!t || t.startsWith('data:audio/wav;base64,UklGRiQ')) return;
    let resolved = t;
    if (!t.startsWith('blob:') && !t.startsWith('data:')) {
      try { resolved = new URL(t, window.location.href).href; } catch (e) {}
    }
    if (!window.__qcmAudioUrls.includes(resolved)) {
      window.__qcmAudioUrls.push(resolved);
      if (window.__qcmAudioUrls.length > 16) window.__qcmAudioUrls.shift();
    }
  };

  try {
    const OrigAudio = window.Audio;
    if (OrigAudio) {
      window.Audio = function(src) {
        const inst = src !== undefined ? new OrigAudio(src) : new OrigAudio();
        try { inst.muted = true; inst.volume = 0; } catch (e) {}
        if (src) recordUrl(src);
        return inst;
      };
      window.Audio.prototype = OrigAudio.prototype;
    }
  } catch (e) {}

  try {
    const origPlay = HTMLMediaElement.prototype.play;
    if (origPlay) {
      HTMLMediaElement.prototype.play = function() {
        try { this.muted = true; this.volume = 0; } catch (e) {}
        recordUrl(this.currentSrc || this.src);
        return origPlay.apply(this, arguments);
      };
    }
  } catch (e) {}

  try {
    const origSrcDesc = Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype, 'src');
    if (origSrcDesc && origSrcDesc.set) {
      Object.defineProperty(HTMLMediaElement.prototype, 'src', {
        configurable: true,
        get: origSrcDesc.get,
        set: function(v) {
          recordUrl(v);
          try { this.muted = true; this.volume = 0; } catch (e) {}
          return origSrcDesc.set.call(this, v);
        }
      });
    }
  } catch (e) {}

  try {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (AC && AC.prototype && AC.prototype.decodeAudioData) {
      const origDecode = AC.prototype.decodeAudioData;
      AC.prototype.decodeAudioData = function(arrayBuffer) {
        try {
          if (arrayBuffer && arrayBuffer.byteLength >= 2048 && arrayBuffer.byteLength <= 15 * 1024 * 1024) {
            const bytes = new Uint8Array(arrayBuffer.slice(0));
            const chunkSize = 0x8000;
            let bin = '';
            for (let i = 0; i < bytes.length; i += chunkSize) {
              bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
            }
            window.__qcmDecodedAudioB64.push(btoa(bin));
            if (window.__qcmDecodedAudioB64.length > 4) window.__qcmDecodedAudioB64.shift();
          }
        } catch (e) {}
        return origDecode.apply(this, arguments);
      };
    }
  } catch (e) {}
}
"""


def _looks_like_audio_magic(body: bytes) -> bool:
    if len(body) < 12:
        return False
    head = body[:12]
    if head.startswith((b"ID3", b"OggS", b"fLaC", b"RIFF")):
        return True
    if head[0] == 0xFF and (head[1] & 0xE0) == 0xE0:  # MP3 / AAC frame sync
        return True
    if b"ftyp" in head[4:12]:  # MP4 / M4A audio container
        return True
    return False


def install_audio_hooks(context: Any, page: Page) -> None:
    """Injecte les hooks window.Audio / HTMLMediaElement / AudioContext pour capter et couper le son en mode examen."""
    iife = f"({AUDIO_HOOK_INIT_SCRIPT.strip()})();"
    try:
        context.add_init_script(iife)
    except Exception:
        pass
    try:
        page.evaluate(AUDIO_HOOK_INIT_SCRIPT)
    except Exception:
        pass

_DEFAULT_WHISPER_CLI_CANDIDATES = (
    Path.home() / "AppData" / "Local" / "Programs" / "whisper.cpp" / "whisper-cli.exe",
    Path(r"C:\Program Files\whisper.cpp\whisper-cli.exe"),
)

_DEFAULT_MODEL_DIRS = (
    Path.home() / "AppData" / "Local" / "Programs" / "whisper.cpp" / "models",
    Path(r"C:\Program Files\whisper.cpp\models"),
)

# Préfère un modèle plus précis s'il est disponible dans models/, sinon ggml-base.bin
_PREFERRED_MODEL_NAMES = (
    "ggml-medium.en.bin",
    "ggml-medium.bin",
    "ggml-small.en.bin",
    "ggml-small.bin",
    "ggml-base.en.bin",
    "ggml-base.bin",
    "ggml-tiny.en.bin",
    "ggml-tiny.bin",
)

_EXTRACT_AUDIO_URLS_JS = """
(opts) => {
  const audioSel = (opts && opts.audioSel) || 'audio';
  const seenPerfUrls = new Set(Array.isArray(opts && opts.seenPerfUrls) ? opts.seenPerfUrls : []);
  const nodes = Array.from(document.querySelectorAll(audioSel));
  const urls = [];
  const seen = new Set();
  const pushUrl = (raw) => {
    if (!raw || typeof raw !== 'string') return;
    const trimmed = raw.trim();
    if (!trimmed || trimmed.startsWith('data:audio/wav;base64,UklGRiQ')) return;
    let resolved = trimmed;
    if (!trimmed.startsWith('blob:') && !trimmed.startsWith('data:')) {
      try { resolved = new URL(trimmed, window.location.href).href; } catch (e) {}
    }
    if (!seen.has(resolved)) {
      seen.add(resolved);
      urls.push(resolved);
    }
  };
  for (const el of nodes) {
    const candidates = [
      el.currentSrc,
      el.getAttribute('src'),
      ...Array.from(el.querySelectorAll('source')).map(s => s.getAttribute('src') || s.src),
    ];
    for (const raw of candidates) pushUrl(raw);
  }
  if (Array.isArray(window.__qcmAudioUrls)) {
    for (const u of window.__qcmAudioUrls) pushUrl(u);
  }
  // Resource Timing API : capte TOUTES les URLs .mp3/.wav/.m4a/.ogg chargées par la page, MÊME depuis le cache disque ou en 206 Partial Content !
  const audioExtRe = /\\.(?:mp3|wav|m4a|ogg|oga|opus|aac|flac)(?:$|[?#])/i;
  const perfAudioUrls = [];
  try {
    const entries = performance.getEntriesByType('resource') || [];
    for (const ent of entries) {
      const name = ent && ent.name ? String(ent.name) : '';
      if (name && audioExtRe.test(name)) {
        perfAudioUrls.push(name);
      }
    }
  } catch (e) {}
  // Prend les URLs audio récentes non encore consommées par une page précédente (ou la toute dernière si une seule)
  const freshPerf = perfAudioUrls.filter(u => !seenPerfUrls.has(u));
  for (const u of freshPerf.slice(-3)) pushUrl(u);

  const decodedB64 = Array.isArray(window.__qcmDecodedAudioB64) ? window.__qcmDecodedAudioB64.slice(-3) : [];
  const hasPlayUi = Boolean(
    document.querySelector("button[aria-label*='play' i], button[aria-label*='lire' i], button[aria-label*='écouter' i], button[aria-label*='pause' i], [data-testid*='audio'], [data-testid*='play'], [class*='audio-player']")
  );
  return { count: nodes.length, urls, decodedB64, hasPlayUi, allPerfAudioUrls: perfAudioUrls };
}
"""

_FETCH_IN_PAGE_B64_JS = """
async (url) => {
  const tryFetch = async (creds) => {
    try {
      const resp = await fetch(url, { credentials: creds });
      if (!resp.ok) return null;
      const buf = await resp.arrayBuffer();
      if (!buf || buf.byteLength < 1024) return null;
      const bytes = new Uint8Array(buf);
      const chunkSize = 0x8000;
      let binary = '';
      for (let i = 0; i < bytes.length; i += chunkSize) {
        binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
      }
      return {
        b64: btoa(binary),
        mime: resp.headers.get('content-type') || '',
        size: bytes.length,
      };
    } catch (e) {
      return null;
    }
  };
  // Essaie d'abord 'omit' (compatible CDN avec Access-Control-Allow-Origin: *), puis 'include' (cookies de session)
  return (await tryFetch('omit')) || (await tryFetch('include'));
}
"""


def find_whisper_cli(explicit_path: str | None = None) -> Path | None:
    if explicit_path:
        p = Path(explicit_path)
        if p.exists():
            return p
    which = shutil.which("whisper-cli") or shutil.which("whisper-cli.exe")
    if which:
        return Path(which)
    for cand in _DEFAULT_WHISPER_CLI_CANDIDATES:
        if cand.exists():
            return cand
    return None


def find_whisper_model(explicit_path: str | None = None, cli_path: Path | None = None) -> Path | None:
    if explicit_path:
        p = Path(explicit_path)
        if p.exists():
            return p
    search_dirs: list[Path] = []
    if cli_path is not None:
        search_dirs.append(cli_path.parent / "models")
    search_dirs.extend(_DEFAULT_MODEL_DIRS)

    for d in search_dirs:
        if not d.exists():
            continue
        for name in _PREFERRED_MODEL_NAMES:
            cand = d / name
            if cand.exists() and cand.stat().st_size > 1_000_000:
                return cand
        bins = sorted(d.glob("ggml-*.bin"), key=lambda x: x.stat().st_size, reverse=True)
        if bins:
            return bins[0]
    return None


def find_ffmpeg(explicit_path: str | None = None) -> Path | None:
    if explicit_path:
        p = Path(explicit_path)
        if p.exists():
            return p
    which = shutil.which("ffmpeg") or shutil.which("ffmpeg.exe")
    if which:
        return Path(which)
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        winget_root = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if winget_root.exists():
            for match in winget_root.glob("Gyan.FFmpeg*/**/ffmpeg.exe"):
                if match.exists():
                    return match
    return None


class AudioNetworkSniffer:
    """Intercepte discrètement les réponses réseau audio/* chargées par la page active."""

    def __init__(self, max_items: int = 8, max_bytes: int = 25 * 1024 * 1024) -> None:
        self._max_items = max_items
        self._max_bytes = max_bytes
        self._cache: OrderedDict[str, tuple[bytes, str]] = OrderedDict()
        self._attached = False

    def attach(self, page: Page) -> None:
        if self._attached:
            return
        page.on("response", self._on_response)
        self._attached = True

    def clear(self, page: Page | None = None) -> None:
        self._cache.clear()
        if page is not None:
            try:
                page.evaluate("() => { window.__qcmAudioUrls = []; window.__qcmDecodedAudioB64 = []; }")
            except Exception:
                pass

    def _on_response(self, response: Response) -> None:
        try:
            if response.status < 200 or response.status >= 300:
                return
            url = response.url or ""
            ctype = (response.headers.get("content-type") or "").split(";")[0].strip().lower()
            is_audio_header = bool(_AUDIO_MIME_RE.match(ctype) or _AUDIO_EXT_RE.search(url))
            is_possible_binary = (ctype in ("application/octet-stream", "binary/octet-stream", "") and bool(_AUDIO_URL_HINT_RE.search(url)))
            if not (is_audio_header or is_possible_binary):
                return
            body = response.body()
            if not body or len(body) < 2048 or len(body) > self._max_bytes:
                return
            if not is_audio_header and not _looks_like_audio_magic(body):
                return
            self._cache[url] = (body, ctype or "audio/mpeg")
            self._cache.move_to_end(url)
            while len(self._cache) > self._max_items:
                self._cache.popitem(last=False)
            logger.info("[AUDIO-SNIFF] Flux audio réseau capturé (%d octets, %s) : %s", len(body), ctype or "binary", url[:90])
        except Exception:
            pass

    def get(self, url: str) -> tuple[bytes, str] | None:
        if url in self._cache:
            return self._cache[url]
        return None

    def latest_all(self) -> list[tuple[str, bytes, str]]:
        return [(u, b, m) for u, (b, m) in self._cache.items()]


def _ext_from_mime_or_url(mime: str, url: str) -> str:
    low_m = (mime or "").lower()
    if "wav" in low_m:
        return ".wav"
    if "ogg" in low_m or "opus" in low_m:
        return ".ogg"
    if "mp4" in low_m or "m4a" in low_m or "aac" in low_m:
        return ".m4a"
    if "webm" in low_m:
        return ".webm"
    if "flac" in low_m:
        return ".flac"
    m = _AUDIO_EXT_RE.search(url or "")
    if m:
        ext = m.group(0).split("?")[0].split("#")[0].lower()
        if ext.startswith("."):
            return ext
    return ".mp3"


class LocalAudioTranscriber:
    """Transcrit les pistes <audio> d'une page en texte via ffmpeg + whisper-cli.exe (CPU, 0 VRAM)."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        whisper_cli_path: str | None = None,
        whisper_model_path: str | None = None,
        ffmpeg_path: str | None = None,
        language: str = "en",
        threads: int = 6,
        timeout_sec: float = 90.0,
    ) -> None:
        self.enabled = enabled
        self.language = (language or "en").strip()
        self.threads = max(1, int(threads))
        self.timeout_sec = max(15.0, float(timeout_sec))

        self.whisper_cli = find_whisper_cli(whisper_cli_path)
        self.whisper_model = find_whisper_model(whisper_model_path, cli_path=self.whisper_cli)
        self.ffmpeg = find_ffmpeg(ffmpeg_path)
        self._text_cache: dict[str, str] = {}
        self._consumed_perf_urls: set[str] = set()

    @property
    def is_available(self) -> bool:
        return bool(self.enabled and self.whisper_cli and self.whisper_model)

    def status_summary(self) -> str:
        if not self.enabled:
            return "désactivé"
        if not self.whisper_cli or not self.whisper_model:
            return (
                f"indisponible (whisper-cli={self.whisper_cli or 'absent'}, "
                f"modèle={self.whisper_model or 'absent'})"
            )
        return (
            f"prêt ({self.whisper_cli.name} + {self.whisper_model.name}, "
            f"ffmpeg={'oui' if self.ffmpeg else 'non'}, lang={self.language}, CPU 0 VRAM)"
        )

    def transcribe_bytes(self, audio_bytes: bytes, *, mime: str = "", source_url: str = "") -> str:
        """Convertit `audio_bytes` en WAV 16 kHz mono (si ffmpeg dispo) et transcrit via whisper-cli."""
        if not self.is_available or not audio_bytes or len(audio_bytes) < 1024:
            return ""

        digest = hashlib.sha256(audio_bytes).hexdigest()
        if digest in self._text_cache:
            logger.info("[AUDIO->TEXT] Transcription réutilisée depuis le cache (%d caractères).", len(self._text_cache[digest]))
            return self._text_cache[digest]

        t0 = time.monotonic()
        ext = _ext_from_mime_or_url(mime, source_url)

        with tempfile.TemporaryDirectory(prefix="qcm_audio_") as tmp_dir:
            tmp = Path(tmp_dir)
            raw_path = tmp / f"input{ext}"
            raw_path.write_bytes(audio_bytes)
            wav_path = tmp / "audio_16k.wav"

            whisper_input = raw_path
            if self.ffmpeg is not None:
                ff_cmd = [
                    str(self.ffmpeg),
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(raw_path),
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(wav_path),
                ]
                ff_res = subprocess.run(
                    ff_cmd,
                    capture_output=True,
                    text=True,
                    timeout=min(45.0, self.timeout_sec),
                    check=False,
                )
                if ff_res.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 1024:
                    whisper_input = wav_path
                else:
                    logger.warning(
                        "[AUDIO->TEXT] Conversion ffmpeg échouée (rc=%s : %s) -> essai direct sur %s.",
                        ff_res.returncode,
                        (ff_res.stderr or "").strip()[:160],
                        raw_path.name,
                    )

            out_prefix = tmp / "transcript_out"
            cmd = [
                str(self.whisper_cli),
                "-m",
                str(self.whisper_model),
                "-l",
                self.language,
                "-t",
                str(self.threads),
                "-ng",  # CPU uniquement -> 0 VRAM utilisée, aucun conflit avec LM Studio / Orchestrator
                "-nt",
                "-np",
                "-sns",
                "--prompt",
                "TOEIC Listening test. Number 1. A. B. C. D. Number 2. A. B. C. D. Number 3. A. B. C. D.",
                "-otxt",
                "-of",
                str(out_prefix),
                "-f",
                str(whisper_input),
            ]
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_sec,
                check=False,
            )

            txt_file = out_prefix.with_suffix(".txt")
            raw_text = ""
            if txt_file.exists():
                raw_text = txt_file.read_text(encoding="utf-8", errors="replace")
            elif res.stdout:
                raw_text = res.stdout

            if res.returncode != 0 and not raw_text.strip():
                logger.warning(
                    "[AUDIO->TEXT] whisper-cli échoué (rc=%s) : %s",
                    res.returncode,
                    (res.stderr or "").strip()[:200],
                )
                return ""

        cleaned_lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        # Filtre les artefacts classiques de silence Whisper
        cleaned_lines = [
            ln for ln in cleaned_lines if not re.fullmatch(r"\[(?:BLANK_AUDIO|MUSIC|SILENCE|NOISE)\]", ln, re.IGNORECASE)
        ]
        text = "\n".join(cleaned_lines).strip()
        elapsed = time.monotonic() - t0
        if text:
            self._text_cache[digest] = text
            logger.info(
                "[AUDIO->TEXT] Transcription locale Whisper (%s) réussie : %d caractères en %.2fs.",
                self.whisper_model.name if self.whisper_model else "whisper",
                len(text),
                elapsed,
            )
        else:
            logger.warning("[AUDIO->TEXT] Whisper a renvoyé une transcription vide après %.2fs.", elapsed)
        return text

    def _download_audio_url(
        self, page: Page, url: str, sniffer: AudioNetworkSniffer | None = None
    ) -> tuple[bytes, str] | None:
        if sniffer is not None:
            hit = sniffer.get(url)
            if hit is not None:
                return hit

        if url.startswith("data:"):
            try:
                header, payload = url.split(",", 1)
                mime = header.split(";")[0].replace("data:", "")
                data = base64.b64decode(payload)
                if len(data) >= 1024:
                    return data, mime
            except Exception:
                return None

        # 1. Fetch dans le contexte page (gère les URLs blob: ET les cookies de session)
        try:
            fetched = page.evaluate(_FETCH_IN_PAGE_B64_JS, url)
            if isinstance(fetched, dict) and fetched.get("b64"):
                raw = base64.b64decode(fetched["b64"])
                if len(raw) >= 1024:
                    return raw, str(fetched.get("mime") or "")
        except Exception:
            pass

        # 2. Fallback Playwright APIRequestContext (contourne CORS sur CDN externes avec les cookies du navigateur)
        if url.startswith(("http://", "https://")):
            try:
                api_resp = page.request.get(
                    url,
                    headers={"Referer": page.url or ""},
                    timeout=20000,
                )
                if api_resp.ok:
                    raw = api_resp.body()
                    if raw and len(raw) >= 1024:
                        mime = api_resp.headers.get("content-type", "")
                        return raw, mime
            except Exception as exc:
                logger.debug("[AUDIO->TEXT] Téléchargement Playwright échoué (%s) : %s", url[:80], exc)

            # 3. Fallback httpx direct (0 restriction CORS, fonctionne sur CDN publics/signés)
            try:
                with httpx.Client(timeout=20.0, follow_redirects=True) as client:
                    hresp = client.get(url, headers={"Referer": page.url or ""})
                    if 200 <= hresp.status_code < 300 and len(hresp.content) >= 1024:
                        return hresp.content, hresp.headers.get("content-type", "")
            except Exception as exc:
                logger.debug("[AUDIO->TEXT] Téléchargement httpx échoué (%s) : %s", url[:80], exc)

        return None

    def transcribe_page_audio(
        self,
        page: Page,
        selectors: dict[str, Any],
        sniffer: AudioNetworkSniffer | None = None,
    ) -> str:
        """Extrait et transcrit les pistes audio (DOM, JS new Audio, Resource Timing, Sniffer, WebAudio)."""
        if not self.is_available:
            return ""

        audio_sel = selectors.get("audio_tag") or "audio"

        def _query_audio() -> dict[str, Any]:
            try:
                res = page.evaluate(
                    _EXTRACT_AUDIO_URLS_JS,
                    {"audioSel": audio_sel, "seenPerfUrls": sorted(self._consumed_perf_urls)},
                )
                return res if isinstance(res, dict) else {}
            except Exception:
                return {}

        info = _query_audio()
        audio_count = int(info.get("count") or 0)
        urls: list[str] = list(info.get("urls") or [])
        decoded_b64: list[str] = list(info.get("decodedB64") or [])
        has_play_ui = bool(info.get("hasPlayUi"))

        # Si aucun flux encore reçu mais un lecteur/bouton Play existe (mode examen JS Audio / lazy-load),
        # laisse 1.2s au chargement auto ou clique brièvement sur Play (en sourdine)
        if not urls and not decoded_b64 and (sniffer is None or not sniffer.latest_all()) and (audio_count > 0 or has_play_ui):
            try:
                page.wait_for_timeout(1200)
                info = _query_audio()
                urls = list(info.get("urls") or [])
                decoded_b64 = list(info.get("decodedB64") or [])
            except Exception:
                pass

        if not urls and not decoded_b64 and (sniffer is None or not sniffer.latest_all()) and (audio_count > 0 or has_play_ui):
            play_sel = selectors.get("audio_play_button") or (
                "button[aria-label*='play' i], button[aria-label*='lire' i], "
                "button[aria-label*='écouter' i], [data-testid*='play'], "
                "[data-testid*='audio'] button, [class*='audio'] button"
            )
            try:
                page.evaluate(
                    "(sel) => document.querySelectorAll(sel).forEach(a => { a.muted = true; a.volume = 0; })",
                    audio_sel,
                )
                loc = page.locator(play_sel).first
                if loc.count() > 0 and loc.is_visible():
                    logger.info("[AUDIO->TEXT] Audio lazy-loaded : clic bref sur Play (en sourdine) pour capter le flux...")
                    loc.click(timeout=2000)
                    page.wait_for_timeout(1800)
                    page.evaluate(
                        "(sel) => document.querySelectorAll(sel).forEach(a => { try { a.pause(); } catch(e){} })",
                        audio_sel,
                    )
                    info = _query_audio()
                    urls = list(info.get("urls") or [])
                    decoded_b64 = list(info.get("decodedB64") or [])
            except Exception:
                pass

        audio_blobs: list[tuple[str, bytes, str]] = []
        seen_hashes: set[str] = set()

        def _add_blob(src_u: str, data: bytes, mime: str) -> None:
            if not data or len(data) < 1024:
                return
            h = hashlib.sha256(data).hexdigest()
            if h not in seen_hashes:
                seen_hashes.add(h)
                audio_blobs.append((src_u, data, mime))

        for u in urls[:6]:
            dl = self._download_audio_url(page, u, sniffer=sniffer)
            if dl is not None:
                _add_blob(u, dl[0], dl[1])
                self._consumed_perf_urls.add(u)

        # Flux capturés par le sniffer réseau (FONCTIONNE MÊME SANS BALISE <audio> DOM, ex. new Audio() / Howler / Web Audio !)
        if not audio_blobs and sniffer is not None:
            for u, b, m in sniffer.latest_all()[-3:]:
                _add_blob(u, b, m)
                self._consumed_perf_urls.add(u)

        # Dernier recours : si le fichier audio de cette page était déjà dans Resource Timing (même URL réutilisée)
        if not audio_blobs:
            all_perf: list[str] = list(info.get("allPerfAudioUrls") or [])
            if all_perf:
                last_u = all_perf[-1]
                dl = self._download_audio_url(page, last_u, sniffer=sniffer)
                if dl is not None:
                    _add_blob(last_u, dl[0], dl[1])
                    self._consumed_perf_urls.add(last_u)

        # Flux capturés directement via AudioContext.decodeAudioData()
        if not audio_blobs and decoded_b64:
            for idx_d, b64_s in enumerate(decoded_b64, start=1):
                try:
                    raw = base64.b64decode(b64_s)
                    _add_blob(f"webaudio://buffer-{idx_d}.mp3", raw, "audio/mpeg")
                except Exception:
                    continue

        if not audio_blobs:
            if audio_count > 0 or has_play_ui:
                logger.warning(
                    "[AUDIO->TEXT] Lecteur audio détecté (tags=%d, play_ui=%s, urls=%d, perf=%d), mais aucun flux audio exploitable n'a été capté.",
                    audio_count,
                    has_play_ui,
                    len(urls),
                    len(info.get("allPerfAudioUrls") or []),
                )
            return ""

        transcripts: list[str] = []
        for idx, (src_url, data, mime) in enumerate(audio_blobs, start=1):
            logger.info(
                "[AUDIO->TEXT] Piste #%d/%d capturée (%d octets) -> transcription Whisper locale...",
                idx,
                len(audio_blobs),
                len(data),
            )
            txt = self.transcribe_bytes(data, mime=mime, source_url=src_url)
            if txt:
                if len(audio_blobs) > 1:
                    transcripts.append(f"Number {idx}.\n{txt}")
                else:
                    transcripts.append(txt)

        return "\n\n".join(transcripts).strip()
