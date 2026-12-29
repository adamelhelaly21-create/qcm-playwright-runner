"""Runner principal Playwright (CDP) + LLM local pour l'automatisation de formulaires QCM."""

from __future__ import annotations

import argparse
import base64
import json
import logging
import random
import re
import signal
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from playwright.sync_api import Browser, BrowserContext, Locator, Page, sync_playwright

from audio_transcriber import AudioNetworkSniffer, LocalAudioTranscriber, install_audio_hooks
from auto_mapper import (
    auto_map_page,
    detect_next_action_button_with_llm,
    detect_result_screen_with_llm,
)
from inspector import run_inspect_mode
from llm_client import LLMClientError, LocalLLMClient
from orchestrator_bridge import (
    DEFAULT_ORCHESTRATOR_DIR,
    ensure_orchestrator_engine,
    get_orchestrator_status,
)

logger = logging.getLogger("qcm_runner")

DOM_READ_TIMEOUT_MS = 2000

_RE_INVISIBLE_CHARS = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad]")


@dataclass
class QuestionBlock:
    """Représente un bloc question (QCM radio/checkbox OU champ libre texte à trous)."""

    index: int
    question_text: str
    option_texts: list[str]
    option_elements: list[Locator]
    container: Page | Locator
    already_answered: bool = False
    number: int | None = None
    is_bare: bool = False
    kind: str = "mcq"  # "mcq" | "fill_blank" | "select" | "multi_select"
    input_element: Locator | None = None
    select_element: Locator | None = None
    option_values: list[str] = field(default_factory=list)
    hint: str = ""


_DEFAULT_MODAL_CONTAINER_SEL = (
    "[data-testid='modal-content'], [data-testid='modal'], [role='dialog'], [aria-modal='true']"
)
_DEFAULT_MODAL_CLOSE_SEL = (
    "[data-testid='modal'] button, "
    "[role='dialog'] button:has-text('×'), "
    "[role='dialog'] button:has-text('✕'), "
    "[role='dialog'] button[aria-label*='close' i], "
    "[role='dialog'] button[aria-label*='fermer' i], "
    "[aria-modal='true'] button:has-text('×'), "
    "[aria-modal='true'] button[aria-label*='close' i], "
    "[aria-modal='true'] button[aria-label*='fermer' i]"
)

_RE_BARE_Q_TEXT = re.compile(r"^(?:(?:question|number|n°|no|#)\s*)?\d+\.?$", re.IGNORECASE)
_RE_BARE_OPTION = re.compile(r"^\(?[A-F]\)?\.?$", re.IGNORECASE)
_EXTRACT_READING_CONTEXT_JS = """
() => {
  const roots = [
    document.querySelector('#rowMid'),
    document.querySelector('#trainingPartContent'),
    document.querySelector('#questionWithTabs'),
    document.querySelector('main'),
  ].filter(Boolean);
  const root = roots[0];
  if (!root) return '';

  // Clone le conteneur principal et retire UNIQUEMENT les blocs questions individuels et le chrome UI
  // (NE PAS exclure #questionWithTabs : en mode examen, le texte de lecture Part 6/7 est dedans !)
  const clone = root.cloneNode(true);
  const stripSel = [
    "[id='question-wrapper']",
    "[id='question-header']",
    "[data-testid='sidebar']",
    "[role='dialog']",
    "[role='navigation']",
    "[role='banner']",
    "[role='tablist']",
    "nav",
    "header",
    "footer",
    "aside",
    "button",
    "input",
    "select",
    "textarea",
    "label",
    "script",
    "style",
    "noscript",
    "svg",
    "audio",
    "video",
    "[class*='z-overlay']",
    "[class*='audio-player']",
  ].join(',');
  clone.querySelectorAll(stripSel).forEach(n => n.remove());

  // Retire aussi tout sous-élément explicitement masqué dans le DOM clone
  clone.querySelectorAll("[hidden], [aria-hidden='true'], .hidden, .sr-only").forEach(n => n.remove());

  const rawText = (clone.innerText || clone.textContent || '')
    .replace(/\\r\\n/g, '\\n')
    .replace(/[ \\t]+/g, ' ');

  const lines = [];
  const seen = new Set();
  for (const rawLine of rawText.split('\\n')) {
    const ln = rawLine.trim();
    if (!ln || ln.length < 3) continue;
    // Ignore les compteurs UI ('0 / 30', '00:40:25', '00:00 / 02:11', 'Entraînement 228', 'Question 131')
    if (/^\\d+\\s*\\/\\s*\\d+$/.test(ln)) continue;
    if (/^\\d{1,2}:\\d{2}(?::\\d{2})?(?:\\s*\\/\\s*\\d{1,2}:\\d{2})?$/.test(ln)) continue;
    if (/^(?:Entraînement|Training|Part|Partie|Question|Section|Exercice|Exercise)\\s*\\d+(?:\\s*(?:sur|of|\\/)\\s*\\d+)?$/i.test(ln)) continue;
    if (/^(?:S[ée]lectionnez la bonne r[ée]ponse|Listen to the audio.*)$/i.test(ln)) continue;
    if (seen.has(ln) && ln.length < 40) continue;
    seen.add(ln);
    lines.push(ln);
  }

  const joined = lines.join('\\n').trim();
  return joined.length >= 45 ? joined.slice(0, 10000) : '';
}
"""

_FIND_BLOCK_IMAGE_JS = """
(rootEl) => {
  if (!rootEl || !rootEl.querySelectorAll) return null;
  document.querySelectorAll("[data-qcm-block-img]").forEach(e => e.removeAttribute("data-qcm-block-img"));
  const candidates = Array.from(rootEl.querySelectorAll('img, canvas, svg'));
  let best = null;
  let bestArea = 0;
  for (const el of candidates) {
    const st = window.getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') continue;
    const r = el.getBoundingClientRect();
    const isSvg = el.tagName.toLowerCase() === 'svg';
    if (isSvg) {
      const shapes = el.querySelectorAll('path, rect, circle, polygon, line, text').length;
      if (r.width < 180 || r.height < 120 || shapes < 6) continue;
    } else if (r.width < 120 || r.height < 80) {
      continue;
    }
    const area = r.width * r.height;
    if (area > bestArea) {
      bestArea = area;
      best = el;
    }
  }
  if (!best) return null;
  best.setAttribute('data-qcm-block-img', '1');
  return "[data-qcm-block-img='1']";
}
"""

_FIND_CONTENT_IMAGE_JS = """
(opts) => {
  document.querySelectorAll("[data-qcm-auto-img]").forEach(e => e.removeAttribute("data-qcm-auto-img"));
  const blockIdx = (opts && typeof opts.blockIndex === 'number') ? opts.blockIndex : 0;
  const totalBlocks = (opts && typeof opts.totalBlocks === 'number') ? opts.totalBlocks : 1;

  const root = document.querySelector('#rowMid') || document.querySelector('#trainingPartContent') || document.querySelector('main') || document.body;
  if (!root) return null;
  const candidates = Array.from(root.querySelectorAll('img, canvas, svg')).filter((el) => {
    const st = window.getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') return false;
    let cur = el;
    while (cur && cur !== document.body) {
      if (['HEADER', 'NAV', 'FOOTER', 'ASIDE'].includes(cur.tagName)) return false;
      const cls = (cur.className && typeof cur.className === 'string') ? cur.className : '';
      if (/z-overlay|sidebar/i.test(cls)) return false;
      cur = cur.parentElement;
    }
    const r = el.getBoundingClientRect();
    const isSvg = el.tagName.toLowerCase() === 'svg';
    if (isSvg) {
      const shapes = el.querySelectorAll('path, rect, circle, polygon, line, text').length;
      return r.width >= 200 && r.height >= 140 && shapes >= 6;
    }
    return r.width >= 140 && r.height >= 100;
  });

  if (candidates.length === 0) return null;

  let target = null;
  // Si plusieurs photos correspondent 1-à-1 aux blocs questions (ex. TOEIC Part 1 : 6 photos pour 6 blocs)
  if (totalBlocks > 1 && candidates.length >= totalBlocks && blockIdx >= 1 && blockIdx <= candidates.length) {
    target = candidates[blockIdx - 1];
  } else {
    // Sinon (ex. graphique/image partagé unique en Reading), prendre la plus grande image de contenu
    let bestArea = 0;
    for (const el of candidates) {
      const r = el.getBoundingClientRect();
      const area = r.width * r.height;
      if (area > bestArea) {
        bestArea = area;
        target = el;
      }
    }
  }
  if (!target) return null;
  target.setAttribute('data-qcm-auto-img', '1');
  return "[data-qcm-auto-img='1']";
}
"""

_RE_RESULT_URL = re.compile(r"/(?:result|results|summary|score|correction)(?:$|[/?#])", re.IGNORECASE)

_RE_MODAL_Q_HEADER = re.compile(
    r"^(?:(?:Number|Question|Q|Photo|Image|Picture|Num[ée]ro|N°|No|#)\s*(\d{1,3})\s*[\.:\-\)]?|(\d{1,3})\s*[\.:\-\)])\s*(.*)$",
    re.IGNORECASE,
)
_RE_MODAL_OPT_LINE = re.compile(r"^(?:\(([A-F])\)|([A-F])\s*(?:[\.:\)]|[-–—]))\s+(.*)$")
_RE_INLINE_OPT_SPLIT = re.compile(r"(?<!^)\s+(?=(?:\([A-F]\)|[A-F][\.:\)])\s+)")
_RE_INLINE_NUM_SPLIT = re.compile(
    r"(?<!^)(?:\s+(?=(?:Number|Question|Photo|Image|Picture)\s+\d{1,3}\b)|(?<=[.?!])\s+(?=\d{1,3}[\.:\)]\s+))",
    re.IGNORECASE,
)

_DEFAULT_NEXT_FORM_SELECTORS: tuple[str, ...] = (
    "button:has-text('Exercice suivant')",
    "a:has-text('Exercice suivant')",
    "button:has-text('Activité suivante')",
    "a:has-text('Activité suivante')",
    "button:has-text('Prochain exercice')",
    "a:has-text('Prochain exercice')",
    "button:has-text('Quiz suivant')",
    "a:has-text('Quiz suivant')",
    "button:has-text('Passer à l\\'exercice')",
    "a:has-text('Passer à l\\'exercice')",
    "button:has-text('S\\'entraîner')",
    "a:has-text('S\\'entraîner')",
    "button:has-text('Faire l\\'exercice')",
    "a:has-text('Faire l\\'exercice')",
    "button:has-text('Next exercise')",
    "a:has-text('Next exercise')",
    "button:has-text('Next activity')",
    "a:has-text('Next activity')",
    "button:has-text('Suivant')",
    "a:has-text('Suivant')",
    "button:has-text('Continuer')",
    "a:has-text('Continuer')",
    "button:has-text('Démarrer')",
    "a:has-text('Démarrer')",
    "button:has-text('Commencer')",
    "a:has-text('Commencer')",
    "button:has-text('Next')",
    "a:has-text('Next')",
    "button:has-text('Continue')",
    "a:has-text('Continue')",
    "button:has-text('Start')",
    "a:has-text('Start')",
)

_FORBIDDEN_NAV_TEXT = (
    "précédent",
    "precedent",
    "retour",
    "quitter",
    "passer",
    "skip",
    "annuler",
    "cancel",
    "back",
    "previous",
    "logout",
    "déconnexion",
    "correction",
    "réessayer",
    "recommencer",
    "retry",
    "changer de parcours",
    "changer",
    "mes parcours",
    "accueil",
    "catalogue",
)

_NON_LESSON_URL_RE = re.compile(
    r"/(?:user-plannings?|plannings?|dashboard|home|accueil|login|result|results|annuaire)(?:$|[/?#])",
    re.IGNORECASE,
)

_CAPTURE_LESSON_SHEET_JS = """
() => {
  const root = document.querySelector('#rowMid')
    || document.querySelector('#trainingPartContent')
    || document.querySelector('main')
    || document.querySelector('#app')
    || document.body;
  if (!root) return '';

  const skipTags = new Set(['SCRIPT', 'STYLE', 'NOSCRIPT', 'SVG', 'NAV', 'HEADER', 'FOOTER', 'BUTTON']);
  const isExcluded = (el) => {
    let cur = el;
    while (cur && cur !== root) {
      if (skipTags.has(cur.tagName)) return true;
      const role = (cur.getAttribute && cur.getAttribute('role')) || '';
      if (role === 'navigation' || role === 'banner' || role === 'dialog') return true;
      const cls = (cur.className && typeof cur.className === 'string') ? cur.className : '';
      if (/z-overlay|sidebar|cookie/i.test(cls)) return true;
      cur = cur.parentElement;
    }
    return false;
  };
  const isVisible = (el) => {
    const st = window.getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') return false;
    const r = el.getBoundingClientRect();
    return r.width > 20 && r.height > 8;
  };

  const chunks = [];
  const seen = new Set();
  for (const el of root.querySelectorAll('h1, h2, h3, h4, p, li, dt, dd, td, th, blockquote, article')) {
    if (isExcluded(el) || !isVisible(el)) continue;
    if (el.tagName === 'ARTICLE' && el.querySelector('p, li, td')) continue;
    const txt = (el.innerText || '').replace(/\\r\\n/g, '\\n').replace(/[ \\t]+/g, ' ').trim();
    if (!txt || txt.length < 3) continue;
    if (seen.has(txt)) continue;
    seen.add(txt);
    chunks.push(txt);
  }
  const full = chunks.join('\\n');
  return full.length >= 40 ? full.slice(0, 10000) : '';
}
"""


def clean_dom_text(text: str) -> str:
    """Supprime les caractères invisibles (zero-width, soft-hyphen) souvent présents dans le DOM."""
    if not text:
        return ""
    cleaned = _RE_INVISIBLE_CHARS.sub("", text)
    return re.sub(r"[ \t]+", " ", cleaned).strip()

VISIBILITY_INIT_SCRIPT = """
() => {
  try {
    Object.defineProperty(document, 'visibilityState', {
      get: () => 'visible',
      configurable: true
    });
    Object.defineProperty(document, 'hidden', {
      get: () => false,
      configurable: true
    });
    const stopVisibilityEvent = (evt) => {
      evt.stopImmediatePropagation();
    };
    document.addEventListener('visibilitychange', stopVisibilityEvent, true);
    window.addEventListener('visibilitychange', stopVisibilityEvent, true);
  } catch (e) {
    // Ignore si déjà redéfini non-configurable
  }
}
"""


@dataclass
class SessionState:
    stop_requested: bool = False
    forms_completed: int = 0
    session_start_mono: float = 0.0
    prior_total_duration_sec: float = 0.0
    prior_total_forms: int = 0
    lesson_context: str = ""
    planning_url: str = ""
    last_hub_url: str = ""
    current_task_key: str = ""
    completed_task_keys: set[str] = field(default_factory=set)
    next_activity_allotted_sec: float | None = None
    redo_completed: bool = False
    questions_answered: int = 0
    fill_blanks_answered: int = 0
    dropdowns_answered: int = 0
    multi_select_answered: int = 0
    images_analyzed: int = 0
    lessons_captured: int = 0
    audios_transcribed: int = 0


_RE_PLANNING_DETAIL_URL = re.compile(r"/(?:user-plannings?|plannings?)/\d+", re.IGNORECASE)
_RE_HMS = re.compile(r"(?<!\d)(\d{1,2})\s*:\s*(\d{2})\s*:\s*(\d{2})(?!\d)")
_RE_MS_PAIR = re.compile(r"(?<!\d)\d{1,2}\s*:\s*\d{2}\s*/\s*(\d{1,2})\s*:\s*(\d{2})(?!\d)")
_RE_MS = re.compile(r"(?<!\d)(\d{1,3})\s*:\s*(\d{2})(?!\d)")
_RE_HOURS_MINS = re.compile(
    r"(?<!\d)(\d{1,2})\s*(?:h|hr|hrs|heure|heures|hour|hours)\s*(?:(\d{1,2})\s*(?:m|mn|min|mins|minute|minutes)?)?(?!\w)",
    re.IGNORECASE,
)
_RE_MINS = re.compile(r"(?<!\d)(\d{1,3})\s*(?:min|mins|mn|minute|minutes)(?!\w)", re.IGNORECASE)
_RE_SECS = re.compile(r"(?<!\d)(\d{2,4})\s*(?:sec|secs|seconde|secondes|second|seconds|s)(?!\w)", re.IGNORECASE)


def parse_duration_seconds(text: str) -> float | None:
    """Extrait une durée en secondes depuis un texte ('5 min', '1 h 20', '14:55', '00:12 / 05:00')."""
    if not text:
        return None
    s = clean_dom_text(text)

    # Priorité 1 : paire elapsed/total ('00:12 / 05:00' -> 300s)
    m = _RE_MS_PAIR.search(s)
    if m:
        sec = int(m.group(1)) * 60 + int(m.group(2))
        if 15 <= sec <= 14400:
            return float(sec)

    # Priorité 2 : HH:MM:SS
    m = _RE_HMS.search(s)
    if m:
        sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        if 15 <= sec <= 14400:
            return float(sec)

    # Priorité 3 : MM:SS
    m = _RE_MS.search(s)
    if m:
        sec = int(m.group(1)) * 60 + int(m.group(2))
        if 15 <= sec <= 14400:
            return float(sec)

    # Priorité 4 : '1h30', '2 heures'
    m = _RE_HOURS_MINS.search(s)
    if m:
        sec = int(m.group(1)) * 3600 + (int(m.group(2)) * 60 if m.group(2) else 0)
        if 15 <= sec <= 14400:
            return float(sec)

    # Priorité 5 : '10 min', '5 minutes'
    m = _RE_MINS.search(s)
    if m:
        sec = int(m.group(1)) * 60
        if 15 <= sec <= 14400:
            return float(sec)

    # Priorité 6 : '90 sec', '45s'
    m = _RE_SECS.search(s)
    if m:
        sec = int(m.group(1))
        if 15 <= sec <= 14400:
            return float(sec)

    return None


_DETECT_ALLOTTED_TIME_JS = """
() => {
  const isVisible = (el) => {
    if (!el) return false;
    const st = window.getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') return false;
    const r = el.getBoundingClientRect();
    return r.width > 8 && r.height > 8;
  };
  const isInsideMediaPlayer = (el) => {
    let cur = el;
    for (let depth = 0; depth < 6 && cur && cur !== document.body; depth++) {
      const tag = (cur.tagName || '').toLowerCase();
      if (tag === 'audio' || tag === 'video') return true;
      const cls = (cur.className && typeof cur.className === 'string') ? cur.className : '';
      const tid = (cur.getAttribute && cur.getAttribute('data-testid')) || '';
      const id = cur.id || '';
      if (/audio|player|waveform|media-control|track/i.test(`${cls} ${tid} ${id}`)) return true;
      if (depth <= 2 && cur.querySelector && (cur.querySelector('audio, video, input[type="range"]'))) {
        // Ne pas confondre un grand conteneur #rowMid qui contient à la fois un audio et le chrono d'examen
        const r = cur.getBoundingClientRect();
        if (r.height < 160) return true;
      }
      cur = cur.parentElement;
    }
    return false;
  };
  const norm = (el) => (el ? (el.innerText || el.textContent || '') : '').replace(/\\s+/g, ' ').trim();
  const timePattern = /(?:\\b\\d{1,2}:\\d{2}(?::\\d{2})?\\b|\\b\\d{1,3}\\s*(?:min|mins|mn|minute|minutes|h|heure|heures|hour|hours)\\b)/i;

  const candidates = [];
  const seen = new Set();

  // 1. Éléments sémantiquement dédiés au chrono / temps imparti
  const timerSelectors = [
    "[role='timer']",
    "time",
    "[data-testid*='timer' i]",
    "[data-testid*='chrono' i]",
    "[data-testid*='countdown' i]",
    "[data-testid*='duration' i]",
    "[data-testid*='time' i]",
    "[class*='timer' i]",
    "[class*='chrono' i]",
    "[class*='countdown' i]",
    "[id*='timer' i]",
    "[id*='chrono' i]",
    "[id*='countdown' i]",
  ].join(',');

  for (const el of Array.from(document.querySelectorAll(timerSelectors))) {
    if (seen.has(el) || !isVisible(el) || isInsideMediaPlayer(el)) continue;
    const t = norm(el);
    if (!t || t.length > 80 || !timePattern.test(t)) continue;
    seen.add(el);
    const hasClock = /\\b\\d{1,2}:\\d{2}/.test(t);
    candidates.push({ text: t, isLive: hasClock, priority: hasClock ? 100 : 70 });
  }

  // 2. En-tête / barre supérieure d'exercice (ex. chrono '09:54' ou '10 min' sans classe timer explicite)
  const headerRoots = Array.from(document.querySelectorAll("header, [class*='sticky'], [id='question-header'], main > div:first-child"));
  for (const hr of headerRoots) {
    if (!isVisible(hr) || isInsideMediaPlayer(hr)) continue;
    for (const el of Array.from(hr.querySelectorAll("span, div, p, strong, small"))) {
      if (seen.has(el) || el.children.length > 2 || !isVisible(el) || isInsideMediaPlayer(el)) continue;
      const t = norm(el);
      if (!t || t.length > 50 || !timePattern.test(t)) continue;
      // Ignore les dates/heures du jour ('Dernière activité le ...' ou '24/12/2026')
      if (/\\d{2}\\/\\d{2}\\/\\d{4}/.test(t)) continue;
      seen.add(el);
      const hasClock = /\\b\\d{1,2}:\\d{2}/.test(t);
      const hasTimeHint = /temps|restant|imparti|dur[ée]e|remaining|time|left|chrono|timer/i.test(t);
      candidates.push({ text: t, isLive: hasClock, priority: (hasClock ? 85 : 50) + (hasTimeHint ? 20 : 0) });
    }
  }

  // 3. Mentions explicites dans <main> ('Temps imparti : 10 min', 'Durée estimée : 5 min', 'Time limit: 15 min')
  const mainRoot = document.querySelector('main') || document.body;
  if (mainRoot) {
    for (const el of Array.from(mainRoot.querySelectorAll("span, p, div, li, strong"))) {
      if (seen.has(el) || el.children.length > 2 || !isVisible(el) || isInsideMediaPlayer(el)) continue;
      const t = norm(el);
      if (!t || t.length > 100) continue;
      if (/(?:temps\\s+(?:imparti|restant|conseill[ée]|estim[ée])|dur[ée]e\\s*(?:estim[ée]e|conseill[ée]e|totale)?|time\\s*(?:limit|left|remaining|allowed)|estimated\\s+time)/i.test(t) && timePattern.test(t)) {
        seen.add(el);
        candidates.push({ text: t, isLive: /\\b\\d{1,2}:\\d{2}/.test(t), priority: 90 });
      }
    }
  }

  if (candidates.length === 0) return null;
  candidates.sort((a, b) => b.priority - a.priority);
  return candidates[0];
}
"""


def detect_page_allotted_time(page: Page) -> tuple[float | None, bool, str]:
    """Détecte le temps imparti ou recommandé sur la page active (hors lecteur audio).

    Retourne (allotted_sec, is_live_countdown, raw_label).
    """
    try:
        info = page.evaluate(_DETECT_ALLOTTED_TIME_JS)
    except Exception:
        return None, False, ""
    if not isinstance(info, dict):
        return None, False, ""
    raw = str(info.get("text") or "").strip()
    sec = parse_duration_seconds(raw)
    if sec is None:
        return None, False, ""
    return sec, bool(info.get("isLive")), raw


def compute_adaptive_target_sec(
    allotted_sec: float | None,
    is_live_countdown: bool,
    pacing_cfg: dict[str, Any],
    fallback_min: float,
    fallback_max: float,
) -> tuple[float, bool, float | None]:
    """Calcule une durée cible réaliste en fonction du temps imparti (ou retombe sur le profil configuré).

    Retourne (target_sec, used_adaptive, safe_max_cap_sec).
    """
    adaptive = pacing_cfg.get("adaptive") or {}
    if not bool(adaptive.get("enabled", True)) or allotted_sec is None or allotted_sec <= 0:
        return random.uniform(fallback_min, fallback_max), False, None

    min_ratio = max(0.1, min(0.9, float(adaptive.get("min_ratio", 0.45))))
    max_ratio = max(min_ratio, min(0.95, float(adaptive.get("max_ratio", 0.75))))
    min_sec = max(10.0, float(adaptive.get("min_sec", 45)))
    max_sec = max(min_sec, float(adaptive.get("max_sec", 5400)))
    safety_margin = max(5.0, float(adaptive.get("safety_margin_sec", 20)))

    # Si un chrono tourne en direct, ne JAMAIS dépasser (allotted_sec - safety_margin) pour éviter tout timeout
    safe_cap = max(10.0, allotted_sec - safety_margin) if is_live_countdown else max_sec
    effective_max = min(max_sec, safe_cap)

    lo = min(effective_max, max(min_sec, allotted_sec * min_ratio))
    hi = min(effective_max, max(lo, allotted_sec * max_ratio))
    if is_live_countdown and allotted_sec <= min_sec + safety_margin:
        lo = min(effective_max, max(10.0, allotted_sec * 0.45))
        hi = min(effective_max, max(lo, allotted_sec * 0.75))

    target = random.uniform(lo, hi)
    return target, True, (safe_cap if is_live_countdown else None)


_DETECT_QUESTION_PROGRESS_JS = """
() => {
  const isVisible = (el) => {
    if (!el) return false;
    const st = window.getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') return false;
    const r = el.getBoundingClientRect();
    return r.width > 8 && r.height > 8;
  };
  const roots = Array.from(document.querySelectorAll("header, [class*='sticky'], [id='question-header'], [data-testid*='progress' i], main > div:first-child"));
  const seen = new Set();
  let best = null;
  for (const hr of roots) {
    if (!isVisible(hr)) continue;
    for (const el of Array.from(hr.querySelectorAll("span, div, p, strong, small"))) {
      if (seen.has(el) || el.children.length > 2 || !isVisible(el)) continue;
      seen.add(el);
      const t = (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim();
      if (!t || t.length > 40) continue;
      if (/activit|module|section|sur\\s+2|:\\d{2}|\\d{4}/i.test(t)) continue;
      const m = t.match(/^(?:question\\s*)?(\\d{1,3})\\s*\\/\\s*(\\d{1,3})$/i);
      if (!m) continue;
      const cur = parseInt(m[1], 10);
      const tot = parseInt(m[2], 10);
      if (tot >= 2 && tot <= 250 && cur >= 0 && cur <= tot) {
        if (!best || tot > best.total) {
          best = { current: cur, total: tot };
        }
      }
    }
  }
  return best;
}
"""


def detect_question_progress(page: Page) -> tuple[int | None, int | None]:
    """Lit la progression exacte affichée en en-tête (ex. '14 / 100' ou '1 / 200') pour répartir le pacing."""
    try:
        info = page.evaluate(_DETECT_QUESTION_PROGRESS_JS)
    except Exception:
        return None, None
    if not isinstance(info, dict):
        return None, None
    cur = info.get("current")
    tot = info.get("total")
    if isinstance(cur, int) and isinstance(tot, int) and tot >= 2:
        return cur, tot
    return None, None


def _remember_planning_url(page: Page, state: SessionState) -> None:
    """Mémorise l'URL de la liste/planning d'activités pour pouvoir y revenir automatiquement après un QCM."""
    url = (page.url or "").split("#")[0].strip()
    if url and _RE_PLANNING_DETAIL_URL.search(url) and state.planning_url != url:
        state.planning_url = url
        state.last_hub_url = url
        logger.info("URL de la liste/planning mémorisée : %s", url)


def _remember_hub_url(page: Page, state: SessionState) -> None:
    """Mémorise n'importe quelle page liste/catalogue/hub d'où l'on lance une activité (tout environnement)."""
    url = (page.url or "").split("#")[0].strip()
    if not url or url.startswith(("about:", "chrome", "devtools:")):
        return
    if _RE_RESULT_URL.search(url):
        return
    if state.last_hub_url != url:
        state.last_hub_url = url
        logger.debug("URL hub/liste mémorisée : %s", url)
    _remember_planning_url(page, state)


def print_progress_stats(progress_path: Path) -> None:
    """Affiche un tableau de bord synthétique de progress.json."""
    data = load_progress(progress_path)
    total_sec = float(data.get("total_duration_sec", 0.0))
    total_forms = int(data.get("total_forms_completed", 0))
    sessions = list(data.get("sessions") or [])

    print("\n=== Statistiques QCM Playwright Runner ===")
    print(f"Fichier            : {progress_path.resolve()}")
    print(f"Temps cumulé total : {total_sec / 60.0:.1f} min ({total_sec / 3600.0:.2f} h)")
    print(f"Formulaires validés: {total_forms}")
    if total_forms > 0:
        print(f"Durée moyenne/QCM  : {total_sec / total_forms:.1f} s")
    print(f"Sessions totales   : {len(sessions)}")
    if sessions:
        print("\nDernières sessions :")
        for s in sessions[-8:]:
            started = str(s.get("started_at", "?"))[:19].replace("T", " ")
            dur_m = float(s.get("duration_sec", 0.0)) / 60.0
            forms = int(s.get("forms_completed", 0))
            prof = s.get("profile", "-")
            backend = s.get("backend", "-")
            q_cnt = int(s.get("questions_answered", 0))
            print(
                f"  - {started} UTC | profil={prof:<5} | backend={backend:<12} | "
                f"{dur_m:5.1f} min | {forms} QCM | {q_cnt} questions"
            )
    print()


def load_json_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path.resolve()}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_progress(progress_path: Path) -> dict[str, Any]:
    if not progress_path.exists():
        return {
            "total_duration_sec": 0.0,
            "total_forms_completed": 0,
            "sessions": [],
        }
    try:
        data = json.loads(progress_path.read_text(encoding="utf-8"))
        data.setdefault("total_duration_sec", 0.0)
        data.setdefault("total_forms_completed", 0)
        data.setdefault("sessions", [])
        return data
    except Exception as exc:
        logger.warning("progress.json illisible (%s), réinitialisation en mémoire.", exc)
        return {
            "total_duration_sec": 0.0,
            "total_forms_completed": 0,
            "sessions": [],
        }


def save_progress(
    progress_path: Path,
    progress_data: dict[str, Any],
    session_record: dict[str, Any],
    elapsed_session_sec: float,
    state: SessionState,
) -> None:
    session_record["updated_at"] = datetime.now(timezone.utc).isoformat()
    session_record["duration_sec"] = round(elapsed_session_sec, 2)
    session_record["forms_completed"] = state.forms_completed
    session_record["questions_answered"] = state.questions_answered
    session_record["fill_blanks_answered"] = state.fill_blanks_answered
    session_record["dropdowns_answered"] = state.dropdowns_answered
    session_record["multi_select_answered"] = state.multi_select_answered
    session_record["images_analyzed"] = state.images_analyzed
    session_record["lessons_captured"] = state.lessons_captured
    session_record["audios_transcribed"] = state.audios_transcribed

    progress_data["total_duration_sec"] = round(
        state.prior_total_duration_sec + elapsed_session_sec, 2
    )
    progress_data["total_forms_completed"] = state.prior_total_forms + state.forms_completed
    progress_data["last_updated_at"] = session_record["updated_at"]
    if state.planning_url:
        progress_data["last_planning_url"] = state.planning_url
    if state.last_hub_url:
        progress_data["last_hub_url"] = state.last_hub_url

    progress_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = progress_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(progress_data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(progress_path)


def select_active_page(browser: Browser, url_contains: str | None = None) -> tuple[BrowserContext, Page]:
    """Trouve l'onglet actif dans la session Chrome attachée via CDP."""
    candidates: list[tuple[BrowserContext, Page]] = []
    for ctx in browser.contexts:
        for page in ctx.pages:
            url = page.url or ""
            if url.startswith(("devtools://", "chrome-extension://")):
                continue
            if url_contains and url_contains.lower() not in url.lower():
                continue
            candidates.append((ctx, page))

    if not candidates:
        filter_msg = f" correspondant à '{url_contains}'" if url_contains else ""
        raise RuntimeError(
            f"Aucun onglet web exploitable trouvé{filter_msg}. "
            "Ouvrez la page cible dans Chrome (lancé via start_chrome.ps1) puis relancez."
        )

    if len(candidates) > 1 and not url_contains:
        urls_preview = " | ".join(f"[{i+1}] {p.url}" for i, (_, p) in enumerate(candidates))
        logger.info(
            "Plusieurs onglets ouverts (%d) : %s (utilisez --url-contains / -UrlContains pour cibler un onglet précis).",
            len(candidates),
            urls_preview,
        )

    # Priorise l'onglet ayant le focus ou visibilityState === 'visible'
    for ctx, page in candidates:
        try:
            is_focused = page.evaluate(
                "() => document.visibilityState === 'visible' && document.hasFocus()"
            )
            if is_focused:
                return ctx, page
        except Exception:
            continue

    for ctx, page in candidates:
        try:
            is_visible = page.evaluate("() => document.visibilityState === 'visible'")
            if is_visible:
                return ctx, page
        except Exception:
            continue

    return candidates[-1]


def install_visibility_keep_visible(context: BrowserContext, page: Page) -> None:
    """Injecte le script visibilityState='visible' pour futures navigations et page courante."""
    context.add_init_script(f"({VISIBILITY_INIT_SCRIPT.strip()})();")
    try:
        page.evaluate(VISIBILITY_INIT_SCRIPT)
    except Exception as exc:
        logger.debug("Application immédiate visibilityState ignorée : %s", exc)


def perform_keepalive_activity(page: Page) -> None:
    """Effectue un léger mouvement souris + scroll pour garder la session active."""
    try:
        viewport = page.viewport_size or {"width": 1280, "height": 720}
        width = max(300, int(viewport["width"]))
        height = max(300, int(viewport["height"]))
        target_x = random.randint(int(width * 0.2), int(width * 0.8))
        target_y = random.randint(int(height * 0.2), int(height * 0.8))
        page.mouse.move(target_x, target_y, steps=random.randint(4, 10))
        delta_y = random.choice([-120, -60, 60, 120])
        page.mouse.wheel(0, delta_y)
        logger.debug("Keepalive souris (%d, %d) + scroll (%d).", target_x, target_y, delta_y)
    except Exception as exc:
        logger.debug("Événement keepalive ignoré : %s", exc)


def paced_sleep(
    page: Page,
    duration_sec: float,
    keepalive_interval_sec: float,
    state: SessionState,
    max_session_sec: float,
) -> None:
    """Attend duration_sec en découpant par paliers courts, avec keepalive périodique et arrêt propre."""
    if duration_sec <= 0:
        return

    end_mono = time.monotonic() + duration_sec
    next_keepalive = time.monotonic() + max(3.0, keepalive_interval_sec)

    while not state.stop_requested:
        now = time.monotonic()
        if now >= end_mono:
            break
        if (now - state.session_start_mono) >= max_session_sec:
            logger.info("Durée maximale de session atteinte pendant le pacing.")
            state.stop_requested = True
            break

        if now >= next_keepalive:
            perform_keepalive_activity(page)
            jitter = random.uniform(0.8, 1.2)
            next_keepalive = time.monotonic() + max(3.0, keepalive_interval_sec * jitter)

        step_ms = int(min(0.5, max(0.05, end_mono - time.monotonic())) * 1000)
        try:
            page.wait_for_timeout(step_ms)
        except Exception:
            time.sleep(step_ms / 1000.0)


def mute_audio_elements(page: Page, selectors: dict[str, Any]) -> int:
    """Si une balise <audio> est présente, injecte un script pour la mettre en sourdine (muted = true)."""
    audio_sel = selectors.get("audio_tag") or "audio"
    try:
        count = page.locator(audio_sel).count()
    except Exception:
        count = 0

    if count <= 0:
        return 0

    try:
        muted_count = int(
            page.evaluate(
                """(sel) => {
                  const nodes = Array.from(document.querySelectorAll(sel));
                  for (const el of nodes) {
                    try {
                      el.muted = true;
                      el.defaultMuted = true;
                      if (typeof el.volume === 'number') el.volume = 0;
                      if (!el.dataset.qcmMutedBound) {
                        el.dataset.qcmMutedBound = '1';
                        el.addEventListener('play', () => {
                          el.muted = true;
                          if (typeof el.volume === 'number') el.volume = 0;
                        });
                      }
                    } catch (e) {}
                  }
                  return nodes.length;
                }""",
                audio_sel,
            )
            or 0
        )
        if muted_count > 0:
            logger.info("Audio détecté (%d balise(s) '%s') -> mis en sourdine (muted = true).", muted_count, audio_sel)
        return muted_count
    except Exception as exc:
        logger.debug("Impossible de mettre l'audio en sourdine : %s", exc)
        return 0


def _close_transcript_modal(
    page: Page,
    selectors: dict[str, Any],
    modal_selector: str,
) -> None:
    """Ferme la modale de transcription via le bouton × / close ou la touche Escape."""
    close_sel = selectors.get("transcript_close_button") or _DEFAULT_MODAL_CLOSE_SEL
    close_loc = _first_visible_locator(page, close_sel)
    if close_loc is not None:
        try:
            close_loc.click(timeout=DOM_READ_TIMEOUT_MS)
            page.wait_for_timeout(250)
            if _first_visible_locator(page, modal_selector) is None:
                logger.info("Modale de transcription fermée via bouton de fermeture.")
                return
        except Exception as exc:
            logger.debug("Clic fermeture modale ignoré (%s), repli sur Escape.", exc)

    # Repli sur Escape (jusqu'à 2 pressions)
    for _ in range(2):
        try:
            page.keyboard.press("Escape")
            page.wait_for_timeout(250)
            if _first_visible_locator(page, modal_selector) is None:
                logger.info("Modale de transcription fermée via Escape.")
                return
        except Exception:
            break


def extract_transcript_text(
    page: Page, selectors: dict[str, Any], wait_timeout_ms: int = 3000
) -> str:
    """Ouvre la transcription (inline ou modale) via transcript_toggle, extrait le texte, puis ferme la modale."""
    container_sel = selectors.get("transcript_container")
    toggle_sel = selectors.get("transcript_toggle")

    active_sel = container_sel or _DEFAULT_MODAL_CONTAINER_SEL
    container_loc = _first_visible_locator(page, container_sel) if container_sel else None
    opened_via_toggle = False

    if container_loc is None and toggle_sel:
        toggle_loc = _first_visible_locator(page, toggle_sel)
        if toggle_loc is not None:
            logger.info("Transcription masquée : clic sur transcript_toggle ('%s').", toggle_sel)
            try:
                toggle_loc.scroll_into_view_if_needed(timeout=DOM_READ_TIMEOUT_MS)
                toggle_loc.click(timeout=DOM_READ_TIMEOUT_MS)
                opened_via_toggle = True
                # Attend l'apparition d'UN élément réellement visible (évite les faux timeouts sur un <div role="dialog"> caché)
                deadline = time.monotonic() + (wait_timeout_ms / 1000.0)
                while time.monotonic() < deadline:
                    container_loc = _first_visible_locator(page, active_sel)
                    if container_loc is not None:
                        break
                    if container_sel:
                        alt_loc = _first_visible_locator(page, _DEFAULT_MODAL_CONTAINER_SEL)
                        if alt_loc is not None:
                            container_loc = alt_loc
                            active_sel = _DEFAULT_MODAL_CONTAINER_SEL
                            break
                    page.wait_for_timeout(100)
            except Exception as exc:
                logger.warning("Ouverture transcription/modale ('%s') : %s", active_sel, exc)

    if container_loc is None:
        return ""

    text = ""
    try:
        raw = container_loc.inner_text(timeout=DOM_READ_TIMEOUT_MS) or ""
        text = clean_dom_text(raw.replace("\r\n", "\n"))
        if text:
            logger.info("Transcription extraite (%d caractères).", len(text))
    except Exception as exc:
        logger.warning("Lecture de la transcription échouée : %s", exc)
    finally:
        # Ferme la modale/overlay dès qu'elle est ouverte (même si elle l'était déjà avant le script)
        # afin de débloquer les boutons radio situés en arrière-plan
        is_modal_open = (
            _first_visible_locator(page, _DEFAULT_MODAL_CONTAINER_SEL) is not None
            or (opened_via_toggle and bool(selectors.get("transcript_close_button")))
        )
        if is_modal_open:
            _close_transcript_modal(page, selectors, active_sel)

    return text


_SPOKEN_NUM_WORDS: dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "twenty-one": 21, "twenty one": 21, "twenty-two": 22, "twenty two": 22,
    "twenty-three": 23, "twenty three": 23, "twenty-four": 24, "twenty four": 24, "twenty-five": 25, "twenty five": 25,
    "twenty-six": 26, "twenty six": 26, "twenty-seven": 27, "twenty seven": 27, "twenty-eight": 28, "twenty eight": 28,
    "twenty-nine": 29, "twenty nine": 29, "thirty": 30, "thirty-one": 31, "thirty one": 31,
}
_RE_SPOKEN_HEADER = re.compile(
    r"\b(Number|Question|Photo|Image|Picture)\s+("
    + "|".join(sorted(_SPOKEN_NUM_WORDS.keys(), key=len, reverse=True))
    + r")\b",
    re.IGNORECASE,
)


def _normalize_spoken_question_numbers(text: str) -> str:
    """Convertit 'Number three.' / 'Question two.' (sortie Whisper) en 'Number 3.' / 'Question 2.'."""
    return _RE_SPOKEN_HEADER.sub(
        lambda m: f"{m.group(1)} {_SPOKEN_NUM_WORDS[m.group(2).lower()]}",
        text,
    )


def parse_modal_transcript(
    transcript_text: str,
) -> tuple[str, dict[int, dict[str, Any]]]:
    """Parse une transcription structurée ('Number 1. ... / A. ... / B. ... / C. ... [D. ...]').

    Retourne (shared_context, {q_num: {"question": str, "options": list[str]}}).
    Le nombre d'options par question est entièrement dynamique (3, 4, ou plus).
    """
    if not transcript_text or not transcript_text.strip():
        return "", {}

    normalized_text = _normalize_spoken_question_numbers(transcript_text.replace("\r\n", "\n"))
    raw_lines = [ln.strip() for ln in normalized_text.splitlines()]
    lines: list[str] = []
    for raw_ln in raw_lines:
        if not raw_ln:
            continue
        # Découpe aussi les transcriptions compactes où 'Number 2.' ou '(A) ... (B) ... (C) ...' sont sur une même ligne
        for seg in _RE_INLINE_NUM_SPLIT.split(raw_ln):
            for part in _RE_INLINE_OPT_SPLIT.split(seg.strip()):
                p = part.strip()
                if p:
                    lines.append(p)

    intro_lines: list[str] = []
    parsed: dict[int, dict[str, Any]] = {}

    current_num: int | None = None
    current_q_parts: list[str] = []
    current_opts: list[tuple[str, str]] = []

    def _flush() -> None:
        nonlocal current_num, current_q_parts, current_opts
        if current_num is None:
            return
        q_str = " ".join(p for p in current_q_parts if p).strip()
        opts = [f"{letter}. {txt}".strip() if txt else letter for letter, txt in current_opts]
        parsed[current_num] = {"question": q_str, "options": opts}
        current_num = None
        current_q_parts = []
        current_opts = []

    auto_seq = 0
    for line in lines:
        if not line:
            continue

        m_q = _RE_MODAL_Q_HEADER.match(line)
        if m_q:
            num_str = m_q.group(1) or m_q.group(2)
            rest = (m_q.group(3) or "").strip()
            _flush()
            current_num = int(num_str)
            auto_seq = max(auto_seq, current_num)
            if rest:
                current_q_parts.append(rest)
            continue

        m_opt = _RE_MODAL_OPT_LINE.match(line)
        if m_opt:
            letter = (m_opt.group(1) or m_opt.group(2)).upper()
            opt_txt = (m_opt.group(3) or "").strip()
            # Si on rencontre "(A) ..." ou "A. ..." sans numéro explicite (ou nouvelle série de A..D), ouvre le bloc suivant
            if current_num is None and letter == "A":
                auto_seq += 1
                current_num = auto_seq
            elif current_num is not None and letter == "A" and any(l == "A" for l, _ in current_opts):
                _flush()
                auto_seq += 1
                current_num = auto_seq
            if current_num is not None:
                current_opts.append((letter, opt_txt))
                continue

        if current_num is not None:
            # Ligne de continuation (soit de la dernière option, soit du texte de la question)
            if current_opts:
                prev_letter, prev_txt = current_opts[-1]
                current_opts[-1] = (prev_letter, f"{prev_txt} {line}".strip())
            else:
                current_q_parts.append(line)
        else:
            intro_lines.append(line)

    _flush()
    shared_context = "\n".join(intro_lines).strip()
    return shared_context, parsed


def _is_bare_question_block(question_text: str, option_texts: list[str]) -> bool:
    """Détecte un bloc nu (sans texte de question ou uniquement des choix lettres A, B, C...)."""
    q_bare = (not question_text) or bool(_RE_BARE_Q_TEXT.match(question_text.strip()))
    opts_bare = bool(option_texts) and all(
        bool(_RE_BARE_OPTION.match(opt.strip())) for opt in option_texts
    )
    return q_bare or opts_bare


def _extract_block_number(container: Page | Locator, question_text: str, fallback_idx: int) -> int:
    """Extrait le numéro de question (1, 2, 3...) depuis le titre ou un badge numérique du bloc."""
    if question_text:
        m = re.search(r"\b(\d+)\b", question_text)
        if m:
            return int(m.group(1))
    for sel in ("span", "h2", "h3", "legend", "strong"):
        try:
            loc = container.locator(sel)
            for i in range(min(loc.count(), 4)):
                txt = _safe_inner_text(loc.nth(i))
                if re.fullmatch(r"\d{1,3}\.?", txt):
                    return int(txt.rstrip("."))
        except Exception:
            continue
    return fallback_idx


def merge_modal_questions_into_blocks(
    blocks: list[QuestionBlock], transcript_text: str
) -> tuple[str, int]:
    """Fusionne les questions/choix parsés de la modale dans les blocs nus en respectant len(options) dynamique."""
    shared_context, parsed_map = parse_modal_transcript(transcript_text)
    if not parsed_map:
        # Filet de sécurité : si la transcription n'a pas pu être découpée automatiquement sur des blocs nus A-C / A-D,
        # précise explicitement le numéro d'item (1/5, 2/5, ...) à chaque bloc pour éviter que le LLM répète toujours la Q1 !
        bare_blocks = [b for b in blocks if b.is_bare]
        if len(bare_blocks) > 1:
            preview = transcript_text.replace("\n", " | ")[:220]
            logger.warning(
                "Modale non découpée automatiquement (%d blocs nus) — aperçu : %r. Numérotation explicite injectée par bloc.",
                len(bare_blocks),
                preview,
            )
            for pos, block in enumerate(blocks, start=1):
                if block.is_bare:
                    block.question_text = (
                        f"Item #{pos} of {len(blocks)} (Question {block.number or pos}): {block.question_text} "
                        f"— Answer ONLY item #{pos} in the transcript (NOT item #1 unless this is item #1)."
                    )
        return transcript_text, 0

    ordered_items = [parsed_map[k] for k in sorted(parsed_map.keys())]
    enriched_count = 0

    for pos, block in enumerate(blocks):
        n_radios = len(block.option_elements)
        if n_radios <= 0:
            continue

        entry = None
        if block.number is not None and block.number in parsed_map:
            entry = parsed_map[block.number]
        elif block.index in parsed_map:
            entry = parsed_map[block.index]
        elif len(ordered_items) == len(blocks):
            entry = ordered_items[pos]
        elif pos < len(ordered_items):
            entry = ordered_items[pos]

        if entry is None:
            if block.is_bare and len(blocks) > 1:
                block.question_text = (
                    f"Item #{pos + 1} of {len(blocks)}: {block.question_text} "
                    f"— Answer ONLY item #{pos + 1} in the transcript."
                )
            continue

        modal_q = (entry.get("question") or "").strip()
        modal_opts: list[str] = list(entry.get("options") or [])

        if block.is_bare or _RE_BARE_Q_TEXT.match(block.question_text.strip()):
            if modal_q:
                block.question_text = modal_q
            elif len(blocks) > 1:
                block.question_text = f"Question {block.number or (pos + 1)} of {len(blocks)}: {block.question_text}"

        # Borne et aligne strictement sur le nombre réel de boutons radio de ce bloc (3, 4, etc.)
        if modal_opts:
            if len(modal_opts) >= n_radios:
                block.option_texts = modal_opts[:n_radios]
                enriched_count += 1
            elif block.is_bare:
                # Si la modale a moins d'options que de radios, garde les labels nus + enrichit ceux trouvés
                padded = list(block.option_texts[:n_radios])
                for i, opt in enumerate(modal_opts):
                    if i < len(padded):
                        padded[i] = opt
                block.option_texts = padded
                enriched_count += 1
        elif modal_q:
            enriched_count += 1

    if enriched_count > 0:
        logger.info(
            "Modale fusionnée : %d/%d bloc(s) enrichi(s) (nb d'options dynamique par bloc : %s).",
            enriched_count,
            len(blocks),
            [len(b.option_elements) for b in blocks],
        )

    # Si toutes les questions ont été fusionnées proprement, on ne renvoie que le contexte partagé (sinon tout)
    return (shared_context if enriched_count == len(blocks) else transcript_text), enriched_count


def capture_question_image_base64(
    root: Page | Locator,
    selectors: dict[str, Any],
    *,
    auto_detect_page: Page | None = None,
    block_index: int = 0,
    total_blocks: int = 1,
) -> str | None:
    """Capture l'image du bloc question courant (d'abord dans le bloc, puis 1-à-1 par index, puis globale)."""
    img_sel = selectors.get("question_image")
    img_loc = _first_visible_locator(root, img_sel) if img_sel else None

    auto_marked_block = False
    auto_marked_page = False

    # 1. Priorité absolue : image/graphique situé À L'INTÉRIEUR du bloc question courant (ex. 6 photos sur 1 page)
    if img_loc is None and auto_detect_page is None and isinstance(root, Locator):
        try:
            blk_sel = root.evaluate(_FIND_BLOCK_IMAGE_JS)
            if isinstance(blk_sel, str) and blk_sel:
                img_loc = _first_visible_locator(root, blk_sel)
                auto_marked_block = img_loc is not None
                img_sel = f"block-{block_index}-image" if block_index else "block-image"
        except Exception:
            pass

    # 2. Sinon : détection au niveau de la page (correspondance 1-à-1 par index si N photos pour N blocs, sinon plus grande image)
    if img_loc is None and auto_detect_page is not None:
        try:
            auto_sel = auto_detect_page.evaluate(
                _FIND_CONTENT_IMAGE_JS,
                {"blockIndex": block_index, "totalBlocks": total_blocks},
            )
            if isinstance(auto_sel, str) and auto_sel:
                img_loc = _first_visible_locator(auto_detect_page, auto_sel)
                auto_marked_page = img_loc is not None
                img_sel = f"auto-content-image#{block_index}" if total_blocks > 1 else "auto-content-image"
        except Exception:
            pass

    if img_loc is None:
        return None

    try:
        img_loc.evaluate("el => el.scrollIntoView({ block: 'center', inline: 'nearest' })")
        png_bytes = img_loc.screenshot(type="png", timeout=5000)
        encoded = base64.b64encode(png_bytes).decode("ascii")
        logger.info(
            "Image/graphique capturé ('%s', %d octets PNG).", img_sel, len(png_bytes)
        )
        return encoded
    except Exception as exc:
        logger.warning("Capture de question_image ('%s') échouée : %s", img_sel, exc)
        return None
    finally:
        if auto_marked_block and isinstance(root, Locator):
            try:
                root.evaluate(
                    "el => el.querySelectorAll(\"[data-qcm-block-img='1']\").forEach(n => n.removeAttribute('data-qcm-block-img'))"
                )
            except Exception:
                pass
        if auto_marked_page and auto_detect_page is not None:
            try:
                auto_detect_page.evaluate(
                    "() => document.querySelectorAll(\"[data-qcm-auto-img='1']\").forEach(e => e.removeAttribute('data-qcm-auto-img'))"
                )
            except Exception:
                pass


_EXAM_GUIDELINES_RE = re.compile(
    r"(?:section\s+[12]\s+sur\s+2|pas\s+de\s+point\s+n[ée]gatif|livret\s+d['’]examen|"
    r"griser\s+les\s+cases|feuille\s+de\s+r[ée]ponses|dur[ée]e\s+de\s+l['’][ée]preuve|"
    r"instructions?\s+de\s+l['’]examen|consignes?\s+(?:de\s+l['’][ée]preuve|g[ée]n[ée]rales)|"
    r"ex\s*5\s*[-–]\s*phrases\s+[àa]\s+trous|vous\s+allez\s+[ée]couter\s+des\s+enregistrements|"
    r"no\s+negative\s+points|exam\s+guidelines)",
    re.IGNORECASE,
)


def _is_exam_guidelines_page(page: Page, text: str = "") -> bool:
    """Détecte un écran de consignes d'examen (à ne JAMAIS stocker comme fiche de vocabulaire !)."""
    url = (page.url or "").lower()
    if "/exam/" in url or "/mock-exam/" in url:
        return True
    try:
        if page.locator("[data-testid='guidelines-description'], [data-testid*='guideline']").count() > 0:
            return True
    except Exception:
        pass
    if text and _EXAM_GUIDELINES_RE.search(text):
        return True
    return False


def capture_lesson_sheet(page: Page, lesson_file: Path | None = None) -> str:
    """Capture le texte d'une fiche de vocabulaire / leçon affichée avant l'exercice (jamais un planning ni des consignes d'examen)."""
    if _NON_LESSON_URL_RE.search(page.url or "") or _is_exam_guidelines_page(page):
        return ""
    try:
        raw = page.evaluate(_CAPTURE_LESSON_SHEET_JS) or ""
        text = clean_dom_text(str(raw).replace("\r\n", "\n"))
    except Exception as exc:
        logger.warning("Capture de la fiche de vocabulaire échouée : %s", exc)
        return ""

    # Une vraie fiche de vocabulaire/cours contient un texte substantiel (>= 250 caractères) et pas des consignes d'examen
    if not text or len(text) < 250 or _EXAM_GUIDELINES_RE.search(text):
        return ""

    if lesson_file is not None:
        try:
            lesson_file.parent.mkdir(parents=True, exist_ok=True)
            lesson_file.write_text(text, encoding="utf-8")
            logger.info(
                "Fiche de vocabulaire/leçon capturée (%d caractères) et sauvegardée dans %s.",
                len(text),
                lesson_file.name,
            )
        except Exception as exc:
            logger.warning("Sauvegarde %s échouée : %s", lesson_file, exc)
    else:
        logger.info("Fiche de vocabulaire/leçon capturée (%d caractères).", len(text))

    return text


def reset_lesson_context(state: SessionState, lesson_file: Path | None = None) -> None:
    """Réinitialise le contexte de fiche en mémoire (et supprime le fichier temporaire s'il existe)."""
    had_ctx = bool(state.lesson_context)
    state.lesson_context = ""
    removed = False
    if lesson_file is not None and lesson_file.exists():
        try:
            lesson_file.unlink()
            removed = True
        except Exception:
            pass
    if had_ctx or removed:
        logger.info("Contexte de fiche/vocabulaire réinitialisé.")


_DISMISS_STRAY_POPUP_JS = """
() => {
  // Ferme uniquement les overlays/enquêtes parasites (jamais la modale de transcription [data-testid='modal'])
  const overlays = Array.from(document.querySelectorAll("div.fixed.inset-0, [class*='z-overlay'], [role='alertdialog']"));
  for (const ov of overlays) {
    const st = window.getComputedStyle(ov);
    if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') continue;
    if (ov.matches("[data-testid='modal']") || ov.querySelector("[data-testid='modal-content']")) continue;
    const txt = (ov.innerText || '').toLowerCase();
    const looksLikeSurveyOrBanner = /améliorer la plateforme|feedback|sondage|cookie|consent|enquête|survey|plus tard|fermer/.test(txt);
    if (!looksLikeSurveyOrBanner) continue;
    const closeBtn = Array.from(ov.querySelectorAll('button, a')).find(b => {
      const bt = (b.innerText || b.getAttribute('aria-label') || '').trim().toLowerCase();
      return /^(×|✕|x|fermer|close|plus tard|non merci|refuser|dismiss|skip|ignorer)$/.test(bt)
        || /close|fermer/.test((b.getAttribute('aria-label') || '').toLowerCase());
    });
    if (closeBtn) {
      closeBtn.click();
      return true;
    }
  }
  return false;
}
"""

_EXTRACT_SELECT_INFO_JS = """
(el) => {
  try {
    if (el.disabled) return { skip: true };
    const nameId = `${el.id || ''} ${el.name || ''} ${el.getAttribute('aria-label') || ''}`.toLowerCase();
    if (/tri|sort|filter|lang|locale|theme|page|limit|size/.test(nameId)) return { skip: true };

    let cur = el.parentElement;
    while (cur && cur !== document.body) {
      if (['HEADER', 'NAV', 'FOOTER'].includes(cur.tagName)) return { skip: true };
      const cls = (cur.className && typeof cur.className === 'string') ? cur.className : '';
      if (/z-overlay|sidebar/i.test(cls)) return { skip: true };
      cur = cur.parentElement;
    }

    const rawOpts = Array.from(el.options || []);
    const options = [];
    const values = [];
    let firstIsPlaceholder = false;
    rawOpts.forEach((opt, i) => {
      const txt = (opt.textContent || '').replace(/\\s+/g, ' ').trim();
      const val = (opt.value || '').trim();
      const isPlaceholder = i === 0 && (
        !val || !txt || /^(?:-+|select|choose|choisir|sélectionner|\\.{2,}|\\?)/i.test(txt) || opt.disabled
      );
      if (isPlaceholder) {
        firstIsPlaceholder = true;
        return;
      }
      if (txt && !opt.disabled) {
        options.push(txt);
        values.push(val);
      }
    });
    if (options.length < 2) return { skip: true };

    const alreadyAnswered = firstIsPlaceholder
      ? (el.selectedIndex > 0 && Boolean((el.value || '').trim()))
      : false;

    const scope = el.closest("[id='question-wrapper'], [id='questionWithTabs'], article, form, section, #rowMid, #trainingPartContent, main") || el.parentElement;
    let sentence = '';
    if (scope) {
      const markerAttr = 'data-qcm-active-select';
      el.setAttribute(markerAttr, '1');
      try {
        const clone = scope.cloneNode(true);
        clone.querySelectorAll('script, style, svg, button').forEach(n => n.remove());
        clone.querySelectorAll('select').forEach(sel => {
          const span = document.createElement('span');
          span.textContent = sel.getAttribute(markerAttr) === '1' ? ' [BLANK] ' : ' [___] ';
          sel.replaceWith(span);
        });
        sentence = (clone.innerText || clone.textContent || '')
          .replace(/\\r\\n/g, '\\n')
          .replace(/[ \\t]+/g, ' ')
          .trim()
          .slice(0, 2500);
      } finally {
        el.removeAttribute(markerAttr);
      }
    }
    return { skip: false, options, values, alreadyAnswered, sentence };
  } catch (e) {
    return { skip: true };
  }
}
"""

_FORCE_SELECT_OPTION_JS = """
(el, targetValue) => {
  try {
    el.scrollIntoView({ block: 'center', inline: 'nearest' });
    el.value = targetValue;
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
    return el.value === targetValue;
  } catch (e) {
    return false;
  }
}
"""


def dismiss_stray_popups(page: Page) -> bool:
    """Ferme les popups/sondages/bannières cookies parasites sans toucher à la modale de transcription."""
    try:
        closed = bool(page.evaluate(_DISMISS_STRAY_POPUP_JS))
        if closed:
            logger.info("Popup/enquête parasite fermée automatiquement.")
            page.wait_for_timeout(200)
        return closed
    except Exception:
        return False


def select_option_and_verify(
    page: Page,
    block: QuestionBlock,
    choice_idx: int,
    step_index: int,
) -> bool:
    """Sélectionne une option dans un <select> avec vérification et fallback JS."""
    sel_loc = block.select_element
    if sel_loc is None:
        return False
    label = block.option_texts[choice_idx]
    val = block.option_values[choice_idx] if choice_idx < len(block.option_values) else ""

    try:
        sel_loc.evaluate("el => el.scrollIntoView({ block: 'center', inline: 'nearest' })")
    except Exception:
        pass

    # Tentative 1 : Playwright select_option(value/label)
    try:
        if val:
            sel_loc.select_option(value=val, timeout=5000)
        else:
            sel_loc.select_option(label=label, timeout=5000)
        page.wait_for_timeout(150)
        cur_val = str(sel_loc.evaluate("el => (el.value || '').trim()") or "")
        if (val and cur_val == val) or cur_val:
            logger.info("Question %d [SELECT] | Option #%d (%r) confirmée sélectionnée.", step_index, choice_idx, label)
            return True
    except Exception as exc:
        logger.warning("Question %d [SELECT] | select_option échoué (%s) -> fallback JS.", step_index, exc)

    # Tentative 2 : JS direct + change event
    try:
        if val and bool(sel_loc.evaluate(_FORCE_SELECT_OPTION_JS, val)):
            logger.info("Question %d [SELECT] | Option #%d (%r) confirmée (JS).", step_index, choice_idx, label)
            return True
    except Exception as exc:
        logger.error("Question %d [SELECT] | Échec fallback JS : %s", step_index, exc)
    return False


def extract_select_blocks(
    page: Page, selectors: dict[str, Any]
) -> tuple[str, list[QuestionBlock]]:
    """Détecte les listes déroulantes (<select>) d'un exercice de texte à trous."""
    sel_query = selectors.get("select_inputs") or "select"
    visible_selects = _all_visible_locators(page, sel_query)
    if not visible_selects:
        return "", []

    context_text = extract_reading_context(page, selectors)
    blocks: list[QuestionBlock] = []
    idx = 0

    for sel_loc in visible_selects:
        try:
            info = sel_loc.evaluate(_EXTRACT_SELECT_INFO_JS)
        except Exception:
            continue
        if not isinstance(info, dict) or info.get("skip"):
            continue
        opts = list(info.get("options") or [])
        vals = list(info.get("values") or [])
        if len(opts) < 2:
            continue

        idx += 1
        sentence = clean_dom_text(info.get("sentence") or "")
        blocks.append(
            QuestionBlock(
                index=idx,
                question_text=sentence or f"Choose the best option for [BLANK] #{idx}",
                option_texts=opts,
                option_elements=[],
                container=page,
                already_answered=bool(info.get("alreadyAnswered")),
                number=idx,
                is_bare=False,
                kind="select",
                select_element=sel_loc,
                option_values=vals,
            )
        )

    return context_text, blocks


_FORBIDDEN_CHECKBOX_RE = re.compile(
    r"(?:quitter|sans\s+la?\s*valider|sans\s+valider|leave\s+without|ne\s+plus\s+afficher|"
    r"accepter|conditions|cgu|cookie|newsletter|politique|confidentialit|rester\s+connect)",
    re.IGNORECASE,
)

_FILTER_CHECKBOX_JS = """
(el) => {
  try {
    let cur = el;
    while (cur && cur !== document.body) {
      if (['HEADER', 'NAV', 'FOOTER', 'ASIDE'].includes(cur.tagName)) return { skip: true };
      const role = (cur.getAttribute && cur.getAttribute('role')) || '';
      if (role === 'alertdialog') return { skip: true };
      const txt = (cur.innerText || '').toLowerCase();
      if (role === 'dialog' && /quitter l'activit|sans la valider|leave without/.test(txt)) {
        return { skip: true };
      }
      cur = cur.parentElement;
    }
    const htmlFor = el.getAttribute ? el.getAttribute('for') : null;
    let inp = null;
    if (el.tagName && el.tagName.toLowerCase() === 'input') {
      inp = el;
    } else if (htmlFor) {
      inp = document.getElementById(htmlFor);
    } else if (el.previousElementSibling && el.previousElementSibling.tagName && el.previousElementSibling.tagName.toLowerCase() === 'input') {
      inp = el.previousElementSibling;
    } else if (el.querySelector) {
      inp = el.querySelector("input[type='checkbox']");
    }
    if (inp && inp.disabled) return { skip: true };
    if (inp) {
      if (!inp.dataset.qcmCbKey) {
        inp.dataset.qcmCbKey = String(Math.random()).slice(2);
      }
      return { skip: false, key: inp.dataset.qcmCbKey };
    }
    if (!el.dataset.qcmCbKey) {
      el.dataset.qcmCbKey = String(Math.random()).slice(2);
    }
    return { skip: false, key: el.dataset.qcmCbKey };
  } catch (e) {
    return { skip: true };
  }
}
"""


def extract_checkbox_blocks(
    page: Page, selectors: dict[str, Any]
) -> tuple[str, list[QuestionBlock]]:
    """Détecte les questions à choix multiples (cases à cocher) en filtrant les cases UI/quitter."""
    cb_sel = selectors.get("checkbox_options") or "input[type='checkbox'] + label, label:has(input[type='checkbox']), [role='checkbox']"
    q_container_sel = selectors.get("question_container")
    q_text_sel = selectors.get("question_text")

    containers = _all_visible_locators(page, q_container_sel) if q_container_sel else []
    context_text = extract_reading_context(page, selectors)
    blocks: list[QuestionBlock] = []

    roots: list[Page | Locator] = list(containers) if containers else [page]
    for idx, root in enumerate(roots, start=1):
        raw_texts, raw_elems = _extract_options_from_root(root, cb_sel, None)
        opt_texts: list[str] = []
        opt_elems: list[Locator] = []
        seen_keys: set[str] = set()
        seen_norm_texts: set[str] = set()

        for txt, elem in zip(raw_texts, raw_elems):
            if _FORBIDDEN_CHECKBOX_RE.search(txt):
                logger.debug("Case à cocher UI/quitter ignorée : %r", txt[:80])
                continue
            try:
                meta = elem.evaluate(_FILTER_CHECKBOX_JS)
            except Exception:
                continue
            if not isinstance(meta, dict) or meta.get("skip"):
                continue
            key = str(meta.get("key") or "")
            norm_txt = txt.strip().lower()
            if (key and key in seen_keys) or norm_txt in seen_norm_texts:
                continue
            if key:
                seen_keys.add(key)
            seen_norm_texts.add(norm_txt)
            opt_texts.append(txt)
            opt_elems.append(elem)

        # Une vraie question multi-choix doit avoir au moins 2 choix DISTINCTS
        if len(opt_elems) < 2 or len(seen_norm_texts) < 2:
            continue
        q_txt = _read_text_if_present(root, q_text_sel)
        if not q_txt and root is not page:
            q_txt = _read_text_if_present(page, q_text_sel)
        if not q_txt:
            continue
        blocks.append(
            QuestionBlock(
                index=idx,
                question_text=q_txt,
                option_texts=opt_texts,
                option_elements=opt_elems,
                container=root,
                already_answered=_is_block_answered(root),
                number=_extract_block_number(root, q_txt, idx),
                kind="multi_select",
            )
        )

    return context_text, blocks


def extract_reading_context(page: Page, selectors: dict[str, Any]) -> str:
    """Extrait le texte de lecture (y compris multi-onglets Document 1 / Document 2 en Reading Part 7)."""
    ctx_sel = selectors.get("context_container")
    if ctx_sel:
        txt = _read_text_if_present(page, ctx_sel)
        if txt:
            return txt

    # Vérifie si le panneau de lecture comporte plusieurs onglets de documents (ex. Document 1 / Document 2 / Texte 1)
    try:
        reading_tabs = _all_visible_locators(
            page,
            "#rowMid [role='tab'], #trainingPartContent [role='tab'], #questionWithTabs [role='tab'], main [role='tab'], [data-testid*='document-tab'], [data-testid*='text-tab']",
        )
        doc_tabs: list[tuple[Locator, str]] = []
        for tab in reading_tabs:
            label = _safe_inner_text(tab)
            if not label or len(label) > 40:
                continue
            if re.search(r"(?:doc|text|article|email|mail|letter|chart|table|memo|part|tab|passage|\b[1-3]\b)", label, re.IGNORECASE):
                doc_tabs.append((tab, label))

        if 2 <= len(doc_tabs) <= 4:
            sections: list[str] = []
            seen_texts: set[str] = set()
            for tab_loc, tab_label in doc_tabs:
                try:
                    tab_loc.click(timeout=DOM_READ_TIMEOUT_MS)
                    page.wait_for_timeout(200)
                    part_txt = clean_dom_text((page.evaluate(_EXTRACT_READING_CONTEXT_JS) or "").replace("\r\n", "\n"))
                    if part_txt and part_txt not in seen_texts:
                        seen_texts.add(part_txt)
                        sections.append(f"=== {tab_label} ===\n{part_txt}")
                except Exception:
                    continue
            # Revient proprement sur le 1er onglet
            try:
                doc_tabs[0][0].click(timeout=DOM_READ_TIMEOUT_MS)
                page.wait_for_timeout(150)
            except Exception:
                pass
            if sections:
                combined = "\n\n".join(sections)[:10000]
                logger.info(
                    "Texte de lecture multi-onglets extrait (%d onglets, %d caractères).",
                    len(sections),
                    len(combined),
                )
                return combined
    except Exception:
        pass

    try:
        auto_txt = clean_dom_text((page.evaluate(_EXTRACT_READING_CONTEXT_JS) or "").replace("\r\n", "\n"))
        if auto_txt:
            logger.info("Texte de lecture (hors questions) auto-extrait (%d caractères).", len(auto_txt))
        return auto_txt
    except Exception as exc:
        logger.debug("Auto-extraction du texte de lecture ignorée : %s", exc)
        return ""


def _all_visible_locators(root: Page | Locator, selector: str | None) -> list[Locator]:
    if not selector:
        return []
    try:
        loc = root.locator(selector)
        count = loc.count()
    except Exception:
        return []
    visible: list[Locator] = []
    for idx in range(count):
        item = loc.nth(idx)
        try:
            if item.is_visible():
                visible.append(item)
        except Exception:
            continue
    return visible


def _first_visible_locator(root: Page | Locator, selector: str | None) -> Locator | None:
    found = _all_visible_locators(root, selector)
    return found[0] if found else None


def _safe_inner_text(loc: Locator) -> str:
    try:
        return clean_dom_text(loc.inner_text(timeout=DOM_READ_TIMEOUT_MS) or "")
    except Exception:
        return ""


def _read_text_if_present(root: Page | Locator, selector: str | None) -> str:
    loc = _first_visible_locator(root, selector)
    if loc is None:
        return ""
    return _safe_inner_text(loc)


def _extract_options_from_root(
    root: Page | Locator, options_sel: str, option_text_subsel: str | None
) -> tuple[list[str], list[Locator]]:
    """Extrait les options visibles avec timeout court et fallback immédiat si option_text ne matche pas."""
    visible_items = _all_visible_locators(root, options_sel)
    option_texts: list[str] = []
    option_elements: list[Locator] = []
    warned_subsel = False

    for item in visible_items:
        txt = ""
        if option_text_subsel:
            try:
                sub = item.locator(option_text_subsel)
                if sub.count() > 0:
                    txt = _safe_inner_text(sub.first)
                elif not warned_subsel:
                    logger.warning(
                        "Sélecteur 'option_text' (%r) absent à l'intérieur de 'options' (%r) : repli immédiat sur inner_text() de l'option.",
                        option_text_subsel,
                        options_sel,
                    )
                    warned_subsel = True
            except Exception:
                pass
        if not txt:
            txt = _safe_inner_text(item)
        if txt:
            option_texts.append(txt)
            option_elements.append(item)

    return option_texts, option_elements


def _is_block_answered(container: Page | Locator) -> bool:
    """Vérifie si une option radio/checkbox est déjà sélectionnée dans ce bloc."""
    for sel in ("input[type='radio']:checked", "input[type='checkbox']:checked", "[aria-checked='true']"):
        try:
            if container.locator(sel).count() > 0:
                return True
        except Exception:
            continue
    return False


_IS_OPTION_CHECKED_JS = """
(el) => {
  try {
    if (el.checked === true) return true;
    if (el.getAttribute && el.getAttribute('aria-checked') === 'true') return true;
    const htmlFor = el.getAttribute ? el.getAttribute('for') : null;
    if (htmlFor) {
      const target = document.getElementById(htmlFor);
      if (target && target.checked === true) return true;
    }
    const prev = el.previousElementSibling;
    if (prev && prev.tagName && prev.tagName.toLowerCase() === 'input' && prev.checked === true) {
      return true;
    }
    const inside = el.querySelector ? el.querySelector("input[type='radio'], input[type='checkbox']") : null;
    if (inside && inside.checked === true) return true;
    return false;
  } catch (e) {
    return false;
  }
}
"""

_FORCE_CHECK_OPTION_JS = """
(el) => {
  try {
    el.scrollIntoView({ block: 'center', inline: 'nearest' });
    const htmlFor = el.getAttribute ? el.getAttribute('for') : null;
    let input = null;
    if (el.tagName && el.tagName.toLowerCase() === 'input') {
      input = el;
    } else if (htmlFor) {
      input = document.getElementById(htmlFor);
    } else if (el.previousElementSibling && el.previousElementSibling.tagName && el.previousElementSibling.tagName.toLowerCase() === 'input') {
      input = el.previousElementSibling;
    } else if (el.querySelector) {
      input = el.querySelector("input[type='radio'], input[type='checkbox']");
    }

    if (typeof el.click === 'function') {
      el.click();
    }
    if (input && !input.checked) {
      input.checked = true;
      input.dispatchEvent(new Event('input', { bubbles: true }));
      input.dispatchEvent(new Event('change', { bubbles: true }));
    }
    return input ? Boolean(input.checked) : true;
  } catch (e) {
    return false;
  }
}
"""


_FORCE_FILL_INPUT_JS = """
(el, value) => {
  try {
    el.scrollIntoView({ block: 'center', inline: 'nearest' });
    el.focus();
    const proto = el.tagName && el.tagName.toLowerCase() === 'textarea'
      ? window.HTMLTextAreaElement.prototype
      : window.HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
    if (setter) {
      setter.call(el, value);
    } else {
      el.value = value;
    }
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
    el.dispatchEvent(new Event('blur', { bubbles: true }));
    return (el.value || '').trim() === value.trim();
  } catch (e) {
    return false;
  }
}
"""

_EXTRACT_BLANK_INFO_JS = """
(el) => {
  try {
    // Rejette les champs hors contenu (header, nav, sidebar, recherche, overlay, disabled/readonly)
    if (el.disabled || el.readOnly) return { skip: true };
    const type = (el.getAttribute('type') || 'text').toLowerCase();
    if (!['text', ''].includes(type) && el.tagName.toLowerCase() !== 'textarea') return { skip: true };
    const nameId = `${el.id || ''} ${el.name || ''} ${el.getAttribute('placeholder') || ''} ${el.getAttribute('aria-label') || ''}`.toLowerCase();
    if (/search|recherch|email|password|login|coupon|promo/.test(nameId)) return { skip: true };

    let cur = el.parentElement;
    while (cur && cur !== document.body) {
      if (['HEADER', 'NAV', 'FOOTER'].includes(cur.tagName)) return { skip: true };
      const role = (cur.getAttribute && cur.getAttribute('role')) || '';
      if (role === 'navigation' || role === 'banner' || role === 'search') return { skip: true };
      const cls = (cur.className && typeof cur.className === 'string') ? cur.className : '';
      if (/z-overlay|sidebar|cookie/i.test(cls)) return { skip: true };
      cur = cur.parentElement;
    }

    // Trouve le meilleur conteneur de texte entourant ce trou (bloc question, paragraphe ou zone contenu)
    const scope = el.closest("[id='question-wrapper'], [id='questionWithTabs'], article, form, section, #rowMid, #trainingPartContent, main") || el.parentElement;
    let sentenceWithBlank = '';
    if (scope) {
      const markerAttr = 'data-qcm-active-blank';
      el.setAttribute(markerAttr, '1');
      try {
        const clone = scope.cloneNode(true);
        clone.querySelectorAll('script, style, svg, button').forEach(n => n.remove());
        clone.querySelectorAll('input, textarea').forEach(inp => {
          const span = document.createElement('span');
          if (inp.getAttribute(markerAttr) === '1') {
            span.textContent = ' [BLANK] ';
          } else {
            const v = (inp.value || '').trim();
            span.textContent = v ? ` ${v} ` : ' [___] ';
          }
          inp.replaceWith(span);
        });
        sentenceWithBlank = (clone.innerText || clone.textContent || '')
          .replace(/\\r\\n/g, '\\n')
          .replace(/[ \\t]+/g, ' ')
          .trim()
          .slice(0, 2500);
      } finally {
        el.removeAttribute(markerAttr);
      }
    }

    return {
      skip: false,
      value: (el.value || '').trim(),
      placeholder: (el.getAttribute('placeholder') || '').trim(),
      ariaLabel: (el.getAttribute('aria-label') || '').trim(),
      sentence: sentenceWithBlank,
    };
  } catch (e) {
    return { skip: true };
  }
}
"""


def _read_input_value(loc: Locator) -> str:
    try:
        return (loc.input_value(timeout=DOM_READ_TIMEOUT_MS) or "").strip()
    except Exception:
        try:
            return str(loc.evaluate("el => (el.value || '').trim()") or "").strip()
        except Exception:
            return ""


def fill_blank_and_verify(
    page: Page,
    block: QuestionBlock,
    answer: str,
    step_index: int,
) -> bool:
    """Centre le champ libre, saisit la réponse, vérifie el.value avec 3 niveaux de retry (Vue/React safe)."""
    inp = block.input_element
    if inp is None:
        return False
    expected = answer.strip()

    try:
        inp.evaluate("el => el.scrollIntoView({ block: 'center', inline: 'nearest' })")
    except Exception:
        try:
            inp.scroll_into_view_if_needed(timeout=DOM_READ_TIMEOUT_MS)
        except Exception:
            pass

    # Tentative 1 : clic + fill Playwright standard
    try:
        inp.click(timeout=5000)
        inp.fill(expected, timeout=5000)
        page.wait_for_timeout(150)
        if _read_input_value(inp) == expected:
            logger.info("Question %d [CHAMP LIBRE] | Réponse %r confirmée saisie.", step_index, expected)
            return True
    except Exception as exc:
        logger.warning("Question %d [CHAMP LIBRE] | fill standard échoué (%s) -> tentative 2 (frappe clavier).", step_index, exc)

    # Tentative 2 : clic forcé + Ctrl+A + frappe clavier réaliste (déclenche keydown/input/keyup)
    try:
        inp.click(force=True, timeout=5000)
        page.keyboard.press("Control+a")
        page.keyboard.press("Backspace")
        page.keyboard.type(expected, delay=30)
        page.wait_for_timeout(150)
        if _read_input_value(inp) == expected:
            logger.info("Question %d [CHAMP LIBRE] | Réponse %r confirmée (tentative 2 clavier).", step_index, expected)
            return True
    except Exception as exc:
        logger.warning("Question %d [CHAMP LIBRE] | frappe clavier échouée (%s) -> tentative 3 (JS setter).", step_index, exc)

    # Tentative 3 : setter natif JS + événements input/change/blur (compatible Vue/React)
    try:
        ok = bool(inp.evaluate(_FORCE_FILL_INPUT_JS, expected))
        page.wait_for_timeout(150)
        if ok or _read_input_value(inp) == expected:
            logger.info("Question %d [CHAMP LIBRE] | Réponse %r confirmée (tentative 3 JS).", step_index, expected)
            return True
    except Exception as exc:
        logger.error("Question %d [CHAMP LIBRE] | Échec tentative 3 JS : %s", step_index, exc)

    logger.error("Question %d [CHAMP LIBRE] | Impossible de confirmer la saisie de %r.", step_index, expected)
    return False


def extract_fill_blank_blocks(
    page: Page, selectors: dict[str, Any]
) -> tuple[str, list[QuestionBlock]]:
    """Détecte les champs texte libre (<input type='text'>, <textarea>) d'un exercice de texte à trous."""
    blank_sel = selectors.get("fill_blank_inputs") or "input[type='text'], input:not([type]), textarea"
    visible_inputs = _all_visible_locators(page, blank_sel)
    if not visible_inputs:
        return "", []

    context_text = extract_reading_context(page, selectors)
    blocks: list[QuestionBlock] = []
    idx = 0

    for inp in visible_inputs:
        try:
            info = inp.evaluate(_EXTRACT_BLANK_INFO_JS)
        except Exception:
            continue
        if not isinstance(info, dict) or info.get("skip"):
            continue

        idx += 1
        val = (info.get("value") or "").strip()
        sentence = clean_dom_text(info.get("sentence") or "")
        hint_parts = [p for p in (info.get("placeholder"), info.get("ariaLabel")) if p]
        hint = " | ".join(hint_parts)

        blocks.append(
            QuestionBlock(
                index=idx,
                question_text=sentence or f"Fill in [BLANK] #{idx}",
                option_texts=[],
                option_elements=[],
                container=page,
                already_answered=bool(val),
                number=idx,
                is_bare=False,
                kind="fill_blank",
                input_element=inp,
                hint=hint,
            )
        )

    return context_text, blocks


def _is_option_selected(option_loc: Locator, block_container: Page | Locator) -> bool:
    """Vérifie si l'option cliquée (ou le bloc parent) est effectivement cochée dans le DOM."""
    try:
        if bool(option_loc.evaluate(_IS_OPTION_CHECKED_JS)):
            return True
    except Exception:
        pass
    if block_container is not None:
        return _is_block_answered(block_container)
    return False


def click_option_and_verify(
    page: Page,
    block: QuestionBlock,
    choice_idx: int,
    step_index: int,
) -> bool:
    """Centre l'option, clique dessus, vérifie qu'elle est bien cochée (:checked) avec 3 niveaux de retry."""
    chosen_loc = block.option_elements[choice_idx]
    opt_label = block.option_texts[choice_idx]

    # Tentative 1 : scroll au centre du viewport (évite les headers sticky) + clic standard
    try:
        chosen_loc.evaluate("el => el.scrollIntoView({ block: 'center', inline: 'nearest' })")
    except Exception:
        try:
            chosen_loc.scroll_into_view_if_needed(timeout=DOM_READ_TIMEOUT_MS)
        except Exception:
            pass

    try:
        chosen_loc.click(timeout=5000)
        page.wait_for_timeout(180)
        if _is_option_selected(chosen_loc, block.container):
            logger.info("Question %d | Option #%d (%r) confirmée cochée.", step_index, choice_idx, opt_label)
            return True
    except Exception as exc:
        logger.warning("Question %d | Clic standard échoué (%s), passage au retry force...", step_index, exc)

    # Tentative 2 : re-centrage + clic forcé (outrepasse une interception sticky/overlay)
    logger.warning(
        "Question %d | Option #%d (%r) non cochée après clic standard -> tentative 2 (force=True).",
        step_index,
        choice_idx,
        opt_label,
    )
    try:
        chosen_loc.evaluate("el => el.scrollIntoView({ block: 'center', inline: 'nearest' })")
    except Exception:
        pass
    try:
        chosen_loc.click(force=True, timeout=5000)
        page.wait_for_timeout(180)
        if _is_option_selected(chosen_loc, block.container):
            logger.info(
                "Question %d | Option #%d (%r) confirmée cochée (tentative 2).",
                step_index,
                choice_idx,
                opt_label,
            )
            return True
    except Exception as exc:
        logger.warning("Question %d | Clic forcé échoué (%s), passage au retry JS...", step_index, exc)

    # Tentative 3 : activation DOM + événements input/change (compatible Vue/React)
    logger.warning(
        "Question %d | Option #%d (%r) toujours non cochée -> tentative 3 (JS click + change).",
        step_index,
        choice_idx,
        opt_label,
    )
    try:
        chosen_loc.evaluate(_FORCE_CHECK_OPTION_JS)
        page.wait_for_timeout(180)
        if _is_option_selected(chosen_loc, block.container):
            logger.info(
                "Question %d | Option #%d (%r) confirmée cochée (tentative 3 JS).",
                step_index,
                choice_idx,
                opt_label,
            )
            return True
    except Exception as exc:
        logger.error("Question %d | Échec tentative 3 JS : %s", step_index, exc)

    logger.error(
        "Question %d | ATTENTION : impossible de confirmer le cochage de l'option #%d (%r).",
        step_index,
        choice_idx,
        opt_label,
    )
    return False


def extract_question_blocks(
    page: Page, selectors: dict[str, Any]
) -> tuple[str, list[QuestionBlock]]:
    """Extrait le contexte global et TOUS les blocs questions visibles (mono- ou multi-questions)."""
    q_container_sel = selectors.get("question_container")
    q_text_sel = selectors.get("question_text")
    options_sel = selectors.get("options")
    option_text_subsel = selectors.get("option_text")
    context_sel = selectors.get("context_container")

    if not options_sel:
        logger.debug("Sélecteur 'options' absent/null dans selectors.json.")
        return "", []

    logger.debug(
        "Extraction DOM | container=%r | question=%r | options=%r | option_text=%r | context=%r",
        q_container_sel,
        q_text_sel,
        options_sel,
        option_text_subsel,
        context_sel,
    )

    context_text = extract_reading_context(page, selectors)
    blocks: list[QuestionBlock] = []

    containers = _all_visible_locators(page, q_container_sel) if q_container_sel else []

    # Cas 1 : plusieurs blocs questions individuels détectés (ex. 5 blocs '[id="question-wrapper"]')
    if len(containers) > 1:
        for idx, cont in enumerate(containers, start=1):
            q_txt = _read_text_if_present(cont, q_text_sel)
            opt_texts, opt_elems = _extract_options_from_root(cont, options_sel, option_text_subsel)
            if len(opt_elems) >= 2:
                q_num = _extract_block_number(cont, q_txt, idx)
                bare = _is_bare_question_block(q_txt, opt_texts)
                blocks.append(
                    QuestionBlock(
                        index=idx,
                        question_text=q_txt or f"Number {q_num}",
                        option_texts=opt_texts,
                        option_elements=opt_elems,
                        container=cont,
                        already_answered=_is_block_answered(cont),
                        number=q_num,
                        is_bare=bare,
                    )
                )
        if blocks:
            return context_text, blocks

    # Cas 2 : 0 ou 1 conteneur global, mais plusieurs titres 'question_text' + options réparties (ex. 5 x 4 = 20)
    search_root: Page | Locator = containers[0] if len(containers) == 1 else page
    all_q_locs = _all_visible_locators(search_root, q_text_sel)
    if not all_q_locs and search_root is not page:
        all_q_locs = _all_visible_locators(page, q_text_sel)

    all_opt_texts, all_opt_elems = _extract_options_from_root(
        search_root, options_sel, option_text_subsel
    )
    if not all_opt_elems and search_root is not page:
        all_opt_texts, all_opt_elems = _extract_options_from_root(
            page, options_sel, option_text_subsel
        )

    q_texts = [_safe_inner_text(loc) for loc in all_q_locs]
    q_texts = [t for t in q_texts if t]

    if len(q_texts) > 1 and len(all_opt_elems) >= len(q_texts) * 2 and len(all_opt_elems) % len(q_texts) == 0:
        per_q = len(all_opt_elems) // len(q_texts)
        logger.info(
            "Multi-questions détecté sans conteneur individuel : %d questions x %d options (%d options totales).",
            len(q_texts),
            per_q,
            len(all_opt_elems),
        )
        for idx, q_txt in enumerate(q_texts):
            start = idx * per_q
            end = start + per_q
            slice_texts = all_opt_texts[start:end]
            q_num = _extract_block_number(search_root, q_txt, idx + 1)
            blocks.append(
                QuestionBlock(
                    index=idx + 1,
                    question_text=q_txt,
                    option_texts=slice_texts,
                    option_elements=all_opt_elems[start:end],
                    container=search_root,
                    already_answered=False,
                    number=q_num,
                    is_bare=_is_bare_question_block(q_txt, slice_texts),
                )
            )
        return context_text, blocks

    # Cas 3 : page classique à 1 question (ou 1 bloc radio nu dont le texte vient de la modale)
    if len(all_opt_elems) >= 2:
        q_txt = q_texts[0] if q_texts else ""
        q_num = _extract_block_number(search_root, q_txt, 1)
        bare = _is_bare_question_block(q_txt, all_opt_texts)
        if q_txt or bare:
            blocks.append(
                QuestionBlock(
                    index=1,
                    question_text=q_txt or f"Number {q_num}",
                    option_texts=all_opt_texts,
                    option_elements=all_opt_elems,
                    container=search_root,
                    already_answered=_is_block_answered(search_root),
                    number=q_num,
                    is_bare=bare,
                )
            )

    if blocks:
        return context_text, blocks

    # Cas 4 : exercice avec menus déroulants (<select>)
    sel_context, sel_blocks = extract_select_blocks(page, selectors)
    if sel_blocks:
        return sel_context or context_text, sel_blocks

    # Cas 5 : exercice de texte à trous en champ libre (<input type='text'> / <textarea>)
    fb_context, fb_blocks = extract_fill_blank_blocks(page, selectors)
    if fb_blocks:
        return fb_context or context_text, fb_blocks

    # Cas 6 : exercice à choix multiples (cases à cocher)
    cb_context, cb_blocks = extract_checkbox_blocks(page, selectors)
    if cb_blocks:
        return cb_context or context_text, cb_blocks

    return context_text, blocks


def extract_question_payload(
    page: Page, selectors: dict[str, Any]
) -> tuple[str, str, list[str], list[Locator]] | None:
    """Wrapper rétrocompatible retournant le premier bloc question détecté."""
    context_text, blocks = extract_question_blocks(page, selectors)
    if not blocks:
        return None
    b = blocks[0]
    return context_text, b.question_text, b.option_texts, b.option_elements


def is_result_screen_visible(page: Page, selectors: dict[str, Any]) -> bool:
    """Détecte l'écran de résultat (via URL /result ou sélecteur dédié) sans faux positif sur un QCM actif."""
    url = (page.url or "").strip()
    if _RE_RESULT_URL.search(url):
        return True

    result_sel = selectors.get("result_screen")
    if not result_sel or not isinstance(result_sel, str):
        return False

    # Garde-fou : un sélecteur de bloc question ne peut jamais identifier un écran de fin
    low = result_sel.lower()
    if any(tok in low for tok in ("question", "radio", "option", "sidebar", "transcript")):
        return False

    if _first_visible_locator(page, result_sel) is None:
        return False

    # S'il reste des boutons radio actifs (non désactivés) sur la page, le QCM est toujours en cours
    try:
        if page.locator("input[type='radio']:not([disabled])").count() >= 2:
            return False
    except Exception:
        pass

    return True


def _page_blocks_signature(blocks: list[QuestionBlock]) -> tuple[tuple[str, tuple[str, ...]], ...]:
    return tuple((b.question_text, tuple(b.option_texts)) for b in blocks)


def wait_for_next_page_dom_ready(
    page: Page,
    selectors: dict[str, Any],
    prev_signature: tuple[tuple[str, tuple[str, ...]], ...],
    timeout_sec: float = 8.0,
) -> None:
    """Attend la fin complète de la transition SPA (évite de mélanger anciennes et nouvelles questions)."""
    deadline = time.monotonic() + timeout_sec
    last_sig: tuple[tuple[str, tuple[str, ...]], ...] | None = None
    stable_ticks = 0

    while time.monotonic() < deadline:
        if is_result_screen_visible(page, selectors):
            return
        _, cur_blocks = extract_question_blocks(page, selectors)
        cur_sig = _page_blocks_signature(cur_blocks)

        # Attend qu'aucune question/option ne chevauche l'ancienne page et que le DOM se stabilise sur 2 lectures
        prev_texts = {q for q, _ in prev_signature}
        cur_texts = {q for q, _ in cur_sig}
        all_new = bool(cur_sig) and cur_sig != prev_signature and not (
            len(prev_texts) > 0 and len(cur_texts) > 0 and prev_texts == cur_texts and cur_sig == prev_signature
        )
        # Vérifie aussi qu'aucune ancienne option exacte n'est restée mélangée si plusieurs blocs existent
        if all_new and cur_sig == last_sig:
            stable_ticks += 1
            if stable_ticks >= 2:
                return
        else:
            stable_ticks = 0
            last_sig = cur_sig

        page.wait_for_timeout(250)


def _is_clickable_nav_button(loc: Locator, *, allow_redo: bool = False) -> bool:
    """Vérifie qu'un bouton de navigation est actif et ne correspond pas à une action de recul/skip."""
    try:
        if loc.is_disabled():
            return False
    except Exception:
        pass
    txt = _safe_inner_text(loc).lower()
    redo_words = ("relancer", "refaire", "recommencer", "réessayer", "retry")
    for bad in _FORBIDDEN_NAV_TEXT:
        if allow_redo and bad in redo_words:
            continue
        if bad in txt:
            return False
    return True


_DETECT_STUDY_ACTIVITY_JS = """
() => {
  document.querySelectorAll("[data-qcm-study-validate]").forEach(e => e.removeAttribute("data-qcm-study-validate"));
  document.querySelectorAll("[data-qcm-study-scroll]").forEach(e => e.removeAttribute("data-qcm-study-scroll"));

  const isVisible = (el) => {
    if (!el) return false;
    const st = window.getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') return false;
    const r = el.getBoundingClientRect();
    return r.width > 12 && r.height > 10;
  };
  const norm = (el) => (el ? (el.innerText || el.textContent || '') : '').replace(/\\r\\n/g, '\\n').replace(/[ \\t]+/g, ' ').trim();

  // S'il y a un vrai QCM radio ou select actif sur la page, ce n'est pas une fiche d'étude seule
  const visibleRadios = Array.from(document.querySelectorAll("input[type='radio']:not([disabled])")).filter(el => {
    const lbl = el.nextElementSibling || el.parentElement;
    return isVisible(el) || (lbl && isVisible(lbl));
  });
  if (visibleRadios.length >= 2) return { is_study_activity: false };

  // S'il s'agit d'un écran de consignes d'examen (ex. 'Listening / Reading - Section 1 sur 2'), ce n'est PAS une fiche de vocabulaire
  if (document.querySelector("[data-testid='guidelines-description'], [data-testid*='guideline']")) {
    return { is_study_activity: false };
  }
  const pageUrlLow = (window.location.href || '').toLowerCase();
  const bodyTxt = (document.body ? (document.body.innerText || '') : '');
  if ((pageUrlLow.includes('/exam/') || pageUrlLow.includes('/mock-exam/'))
      && !/quitter\\s+l['’]activit[ée]\\s+sans\\s+la\\s+valider/i.test(bodyTxt)) {
    return { is_study_activity: false };
  }
  if (/section\\s+[12]\\s+sur\\s+2|pas\\s+de\\s+point\\s+n[ée]gatif|livret\\s+d['’]examen|griser\\s+les\\s+cases/i.test(bodyTxt)
      && !/quitter\\s+l['’]activit[ée]\\s+sans\\s+la\\s+valider/i.test(bodyTxt)) {
    return { is_study_activity: false };
  }

  // Cherche d'abord un tiroir/modale/panneau d'activité ouvert par-dessus la page (ex. fiche grammaire sur /user-plannings/...)
  const hasLeaveWithoutValidate = /quitter\\s+l['’]activit[ée]\\s+sans\\s+la\\s+valider|leave\\s+without\\s+validat/i.test(bodyTxt);

  const overlayCandidates = Array.from(
    document.querySelectorAll("[role='dialog'], [aria-modal='true'], [data-testid*='modal'], [data-testid*='drawer'], [data-testid*='sheet'], [data-testid*='activity-content'], [class*='slide-over']")
  ).filter(el => {
    if (!isVisible(el)) return false;
    if (el.querySelector("main, [data-testid='sidebar']")) return false;
    if (el.matches("[data-testid='modal']") && el.querySelector("[data-testid='modal-content']")) {
      const t = norm(el);
      if (/^\\s*(?:Number|Question)\\s+1\\b/im.test(t)) return false; // Modale de transcription QCM
    }
    const r = el.getBoundingClientRect();
    if (r.width < 320 || r.height < 220) return false;
    const t = norm(el);
    const tl = t.toLowerCase();
    if (/améliorer la plateforme|sondage|cookie|consent/.test(tl) && t.length < 500) return false;
    // Ignore tout conteneur qui englobe la liste des modules du planning
    if (/module\\s*1\\b[\\s\\S]{0,120}\\d+\\s*\\/\\s*\\d+\\s*activit/i.test(t) && !/quitter\\s+l['’]activit[ée]\\s+sans\\s+la\\s+valider/i.test(t)) {
      return false;
    }
    return true;
  });

  // Choisit le panneau superposé le plus pertinent (celui qui contient la notice quitter ou le plus de texte de cours)
  let root = null;
  let isOverlay = false;
  if (overlayCandidates.length > 0) {
    overlayCandidates.sort((a, b) => {
      const aHas = /quitter\\s+l['’]activit[ée]\\s+sans\\s+la\\s+valider/i.test(norm(a)) ? 1 : 0;
      const bHas = /quitter\\s+l['’]activit[ée]\\s+sans\\s+la\\s+valider/i.test(norm(b)) ? 1 : 0;
      if (aHas !== bHas) return bHas - aHas;
      return norm(b).length - norm(a).length;
    });
    root = overlayCandidates[0];
    isOverlay = true;
  } else if (hasLeaveWithoutValidate) {
    // Trouve le conteneur qui porte la mention "quitter l'activité sans la valider"
    const allDivs = Array.from(document.querySelectorAll('section, article, main, div'));
    for (const d of allDivs) {
      if (!isVisible(d)) continue;
      const t = norm(d);
      if (/quitter\\s+l['’]activit[ée]\\s+sans\\s+la\\s+valider/i.test(t) && t.length >= 120 && t.length <= 20000) {
        if (!root || norm(d).length > norm(root).length) {
          const r = d.getBoundingClientRect();
          if (r.width >= 320 && r.height >= 200) {
            root = d;
            isOverlay = true;
          }
        }
      }
    }
  }

  const onPlanningUrl = /\\/(?:user-plannings?|plannings?)(?:$|[/?#])/i.test(window.location.href);
  if (!root) {
    if (onPlanningUrl) return { is_study_activity: false };
    root = document.querySelector('#rowMid') || document.querySelector('#trainingPartContent') || document.querySelector('main');
    if (!root) return { is_study_activity: false };
  }

  const rootTxt = norm(root);
  if (!hasLeaveWithoutValidate && rootTxt.length < 220) {
    return { is_study_activity: false };
  }

  // Titre de la fiche/activité
  const headingEl = root.querySelector('h1, h2, h3');
  const title = headingEl && isVisible(headingEl) ? norm(headingEl).slice(0, 140) : '';

  // Recherche du bouton de validation/fin d'activité (y compris lorsqu'il est encore DISABLED pendant le minuteur !)
  const validateRe = /(?:valider\\s+l['’]activit[ée]|terminer\\s+l['’]activit[ée]|valider\\s+la\\s+fiche|fermer\\s+et\\s+valider|marquer\\s+comme\\s+(?:lu|termin[ée]|fait)|j['’]ai\\s+(?:termin[ée]|compris|lu)|compl[ée]ter|passer\\s+[àa]\\s+l['’]exercice|s['’]entra[îi]ner|activit[ée]\\s+suivante|exercice\\s+suivant|^valider$|^terminer$|^continuer$|^suivant$|^complete$|^finish$|^validate$|^mark\\s+as\\s+done$|^continue$|^next$)/i;
  const rejectBtnRe = /(?:quitter|sans\\s+la\\s+valider|annuler|retour|pr[ée]c[ée]dent|passer$|skip|refaire|recommencer|changer\\s+de\\s+parcours|cr[ée]er|transcript)/i;

  const isBtnDisabled = (btn) => {
    if (btn.disabled) return true;
    if (btn.getAttribute('aria-disabled') === 'true') return true;
    const cls = (btn.className && typeof btn.className === 'string') ? btn.className : '';
    if (/cursor-not-allowed|pointer-events-none|btn-disabled|is-disabled/i.test(cls)) return true;
    return false;
  };

  let bestBtn = null;
  let bestScore = -1;
  const btns = Array.from(root.querySelectorAll("button, a, [role='button']"));
  for (const btn of btns) {
    if (!isVisible(btn)) continue;
    const bt = norm(btn);
    if (!bt || bt.length > 70 || rejectBtnRe.test(bt)) continue;
    const isPrimary = validateRe.test(bt);
    const isSafeCloseAfterValidation = !hasLeaveWithoutValidate && /^(?:fermer|close)$/i.test(bt);
    if (!isPrimary && !isSafeCloseAfterValidation) continue;
    let score = isPrimary ? 10 : 3;
    if (/valider|terminer|marquer|compris|compl[ée]ter|validate|finish|complete/i.test(bt)) score += 20;
    if (/activit[ée]|fiche|exercice/i.test(bt)) score += 10;
    if (!isBtnDisabled(btn)) score += 5;
    if (score > bestScore) {
      bestScore = score;
      bestBtn = btn;
    }
  }

  // Exige une vraie preuve d'activité fiche (soit la notice "quitter sans valider", soit titre + contenu pédagogique >= 180c + bouton)
  const chunks = [];
  const seen = new Set();
  for (const el of root.querySelectorAll('h1, h2, h3, h4, p, li, dt, dd, td, th, blockquote')) {
    if (!isVisible(el)) continue;
    if (el.closest('button, nav, header, footer')) continue;
    const t = norm(el);
    if (!t || t.length < 3) continue;
    if (/quitter\\s+l['’]activit[ée]\\s+sans\\s+la\\s+valider/i.test(t)) continue;
    if (seen.has(t)) continue;
    seen.add(t);
    chunks.push(t);
  }
  const lessonText = chunks.join('\\n').slice(0, 10000);

  if (!hasLeaveWithoutValidate && (!bestBtn || !title || lessonText.length < 180)) {
    return { is_study_activity: false };
  }

  let validateSel = null;
  let validateText = '';
  let validateDisabled = false;
  if (bestBtn) {
    bestBtn.setAttribute('data-qcm-study-validate', '1');
    validateSel = "[data-qcm-study-validate='1']";
    validateText = norm(bestBtn).slice(0, 80);
    validateDisabled = isBtnDisabled(bestBtn);
  }

  // Détecte un éventuel compte à rebours visible (ex. "00:45", "1 min 20", "45s")
  let countdownText = '';
  const timerMatch = rootTxt.match(/(?:\\b\\d{1,2}:\\d{2}\\b|\\b\\d+\\s*(?:sec|secondes?|s|min|minutes?)\\s*(?:restantes?|avant|pour\\s+valider))/i);
  if (timerMatch) countdownText = timerMatch[0];

  // Trouve un conteneur scrollable interne à l'activité pour pouvoir scroller jusqu'en bas
  let scrollSel = null;
  const scrollCandidates = [root, ...Array.from(root.querySelectorAll('div, section, article'))];
  for (const sc of scrollCandidates) {
    if (!isVisible(sc)) continue;
    const st = window.getComputedStyle(sc);
    if ((st.overflowY === 'auto' || st.overflowY === 'scroll') && sc.scrollHeight > sc.clientHeight + 60) {
      sc.setAttribute('data-qcm-study-scroll', '1');
      scrollSel = "[data-qcm-study-scroll='1']";
      break;
    }
  }

  return {
    is_study_activity: true,
    is_overlay: isOverlay,
    has_leave_warning: hasLeaveWithoutValidate,
    title,
    lesson_text: lessonText,
    validate_btn_selector: validateSel,
    validate_btn_text: validateText,
    validate_btn_disabled: validateDisabled,
    countdown_text: countdownText,
    scrollable_selector: scrollSel,
  };
}
"""


def _wait_post_validation_settle(
    page: Page,
    pacing_cfg: dict[str, Any],
    keepalive_sec: float,
    state: SessionState,
    max_session_sec: float,
    reason: str = "validation serveur",
) -> bool:
    """Pause dédiée après validation/soumission avant de quitter l'activité afin qu'elle soit bien enregistrée."""
    pv_min = float(pacing_cfg.get("post_validation_wait_min_sec", 5))
    pv_max = float(pacing_cfg.get("post_validation_wait_max_sec", 8))
    if pv_max < pv_min:
        pv_min, pv_max = pv_max, pv_min
    if pv_max <= 0:
        return not state.stop_requested
    wait_sec = random.uniform(pv_min, pv_max)
    logger.info(
        "Pause post-validation (%s) : attente %.1fs avant de quitter l'activité...",
        reason,
        wait_sec,
    )
    paced_sleep(page, wait_sec, keepalive_sec, state, max_session_sec)
    return not state.stop_requested


def _confirm_submit_modal_if_present(page: Page) -> bool:
    """Clique sur un éventuel dialogue de confirmation post-soumission (jamais 'Quitter sans valider')."""
    confirm_js = """
    () => {
      const dialogs = Array.from(document.querySelectorAll("[role='dialog'], [role='alertdialog'], [aria-modal='true'], div.fixed.inset-0"));
      const okRe = /^(?:confirmer|oui|valider|valider mes r[ée]ponses|terminer|terminer l['’]exercice|soumettre|confirm|yes|submit|finish)$/i;
      const badRe = /quitter|sans\\s+la\\s+valider|annuler|non|cancel|back|retour/i;
      for (const dlg of dialogs) {
        const st = window.getComputedStyle(dlg);
        if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') continue;
        const dlgTxt = (dlg.innerText || '').toLowerCase();
        if (/quitter l['’]activit[ée] sans la valider/.test(dlgTxt)) continue;
        for (const btn of Array.from(dlg.querySelectorAll('button'))) {
          if (btn.disabled) continue;
          const r = btn.getBoundingClientRect();
          if (r.width <= 10 || r.height <= 10) continue;
          const bt = (btn.innerText || '').replace(/\\s+/g, ' ').trim();
          if (!bt || badRe.test(bt)) continue;
          if (okRe.test(bt)) {
            btn.click();
            return bt;
          }
        }
      }
      return '';
    }
    """
    try:
        clicked = str(page.evaluate(confirm_js) or "").strip()
        if clicked:
            logger.info("Dialogue de confirmation post-soumission validé (%r).", clicked)
            page.wait_for_timeout(400)
            return True
    except Exception:
        pass
    return False


def _scroll_study_activity(page: Page, scroll_sel: str | None, fraction: float) -> None:
    """Fait défiler progressivement une fiche d'étude jusqu'à `fraction` (0..1) pour valider la lecture."""
    try:
        page.evaluate(
            """([sel, frac]) => {
              const target = sel ? document.querySelector(sel) : null;
              if (target && target.scrollHeight > target.clientHeight + 20) {
                target.scrollTo({ top: Math.round((target.scrollHeight - target.clientHeight) * frac), behavior: 'smooth' });
              } else {
                const maxY = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
                window.scrollTo({ top: Math.round(maxY * frac), behavior: 'smooth' });
              }
            }""",
            [scroll_sel, max(0.0, min(1.0, fraction))],
        )
    except Exception:
        pass


def handle_study_sheet_activity(
    page: Page,
    pacing_cfg: dict[str, Any],
    keepalive_sec: float,
    state: SessionState,
    max_session_sec: float,
    lesson_file: Path | None = None,
    dry_run: bool = False,
) -> bool:
    """Gère une activité fiche de cours/vocabulaire (y compris en overlay sur /user-plannings/...) :

    1. Capture la fiche dans lesson_context pour les QCM suivants.
    2. Ne coche JAMAIS 'Je souhaite quitter l'activité sans la valider'.
    3. Scrolle la fiche et attend le temps minimum + déverrouillage complet du bouton Valider/Terminer.
    4. Clique sur Valider/Terminer puis attend la pause post-validation pour que l'activité soit comptée.
    """
    try:
        info = page.evaluate(_DETECT_STUDY_ACTIVITY_JS)
    except Exception as exc:
        logger.debug("Détection activité fiche ignorée : %s", exc)
        return False

    if not isinstance(info, dict) or not info.get("is_study_activity"):
        return False

    title = str(info.get("title") or "Fiche d'étude")
    lesson_text = clean_dom_text(str(info.get("lesson_text") or "").replace("\r\n", "\n"))
    if len(lesson_text) >= 120:
        state.lesson_context = lesson_text
        state.lessons_captured += 1
        if lesson_file is not None:
            try:
                lesson_file.parent.mkdir(parents=True, exist_ok=True)
                lesson_file.write_text(lesson_text, encoding="utf-8")
            except Exception:
                pass
        logger.info(
            "Activité fiche/leçon détectée : %r (%d caractères mémorisés pour les exercices suivants).",
            title,
            len(lesson_text),
        )
    else:
        logger.info("Activité fiche/leçon détectée : %r.", title)

    if dry_run:
        logger.info(
            "[DRY-RUN] Activité fiche détectée (%r, bouton=%r, verrouillé=%s). Aucune action effectuée.",
            title,
            info.get("validate_btn_text") or "-",
            info.get("validate_btn_disabled"),
        )
        return False

    min_wait = float(pacing_cfg.get("activity_validation_min_sec", 35))
    max_wait = max(min_wait + 30.0, float(pacing_cfg.get("activity_validation_max_wait_sec", 240)))
    started = time.monotonic()
    last_status_log = 0.0
    scroll_done_steps = 0

    logger.info(
        "Attente validation de l'activité %r (minimum %.0fs, max %.0fs avant validation — ne quitte jamais sans valider)...",
        title,
        min_wait,
        max_wait,
    )

    while not state.stop_requested:
        elapsed = time.monotonic() - started
        if (time.monotonic() - state.session_start_mono) >= max_session_sec:
            state.stop_requested = True
            return False

        # Défilement progressif de la fiche (33%, 66%, 100%)
        if scroll_done_steps == 0 and elapsed >= 3.0:
            _scroll_study_activity(page, info.get("scrollable_selector"), 0.35)
            scroll_done_steps = 1
        elif scroll_done_steps == 1 and elapsed >= max(8.0, min_wait * 0.45):
            _scroll_study_activity(page, info.get("scrollable_selector"), 0.72)
            scroll_done_steps = 2
        elif scroll_done_steps == 2 and elapsed >= max(14.0, min_wait * 0.75):
            _scroll_study_activity(page, info.get("scrollable_selector"), 1.0)
            scroll_done_steps = 3

        try:
            cur = page.evaluate(_DETECT_STUDY_ACTIVITY_JS)
        except Exception:
            cur = None

        if not isinstance(cur, dict) or not cur.get("is_study_activity"):
            logger.info("Activité fiche %r terminée/fermée après %.1fs.", title, elapsed)
            _wait_post_validation_settle(
                page, pacing_cfg, keepalive_sec, state, max_session_sec, "fin d'activité fiche"
            )
            return True

        btn_sel = cur.get("validate_btn_selector")
        btn_txt = str(cur.get("validate_btn_text") or "")
        btn_disabled = bool(cur.get("validate_btn_disabled"))
        countdown = str(cur.get("countdown_text") or "")
        timer_still_active = bool(countdown) and not re.fullmatch(r"0{1,2}:00|0\s*s(?:ec)?", countdown.strip(), re.IGNORECASE)

        if elapsed >= min_wait and btn_sel and not btn_disabled and not timer_still_active:
            loc = _first_visible_locator(page, btn_sel)
            if loc is not None and _is_clickable_nav_button(loc):
                logger.info(
                    "Activité fiche %r prête après %.1fs : clic sur le bouton de validation %r.",
                    title,
                    elapsed,
                    btn_txt or btn_sel,
                )
                try:
                    loc.scroll_into_view_if_needed(timeout=DOM_READ_TIMEOUT_MS)
                    loc.click(timeout=5000)
                except Exception as exc:
                    logger.warning("Clic validation fiche (%r) échoué : %s", btn_txt, exc)
                    paced_sleep(page, 2.0, keepalive_sec, state, max_session_sec)
                    continue

                _wait_post_validation_settle(
                    page, pacing_cfg, keepalive_sec, state, max_session_sec, f"validation '{btn_txt}'"
                )
                return True

        if elapsed >= max_wait:
            logger.warning(
                "Temps d'attente maximal (%.0fs) atteint sur l'activité fiche %r (bouton=%r, verrouillé=%s, chrono=%r).",
                max_wait,
                title,
                btn_txt or "absent",
                btn_disabled,
                countdown or "-",
            )
            return False

        if (elapsed - last_status_log) >= 15.0:
            logger.info(
                "Activité fiche %r en cours de validation (%.0fs écoulées | min=%.0fs | bouton=%r %s | chrono=%s)...",
                title,
                elapsed,
                min_wait,
                btn_txt or "en attente",
                "verrouillé" if btn_disabled else "actif",
                countdown or "-",
            )
            last_status_log = elapsed

        paced_sleep(page, 2.5, keepalive_sec, state, max_session_sec)

    return False


_FIND_PLANNING_TARGET_JS = """
(opts) => {
  const completedKeys = new Set(Array.isArray(opts && opts.completedKeys) ? opts.completedKeys : []);
  const allowGenericCards = Boolean(opts && opts.allowGenericCards);
  const redoMode = Boolean(opts && opts.redoMode);
  document.querySelectorAll("[data-qcm-plan-target]").forEach(e => e.removeAttribute("data-qcm-plan-target"));

  const mainRoot = document.querySelector('main') || document.body;
  if (!mainRoot) return null;

  const isVisible = (el) => {
    if (!el) return false;
    const st = window.getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') return false;
    const r = el.getBoundingClientRect();
    return r.width > 20 && r.height > 14;
  };
  const isSidebarOrHeader = (el) => {
    let cur = el;
    while (cur && cur !== mainRoot && cur !== document.body) {
      if (['ASIDE', 'HEADER', 'FOOTER'].includes(cur.tagName)) return true;
      if (cur.getAttribute && cur.getAttribute('data-testid') === 'sidebar') return true;
      const cls = (cur.className && typeof cur.className === 'string') ? cur.className : '';
      if (/z-overlay/i.test(cls)) return true;
      cur = cur.parentElement;
    }
    return false;
  };
  const norm = (el) => (el ? (el.innerText || el.textContent || '') : '').replace(/\\s+/g, ' ').trim();
  const activityStartRe = /^(?:commencer|d[ée]marrer|continuer|s['’]entra[îi]ner|lancer|start|continue|ouvrir|acc[ée]der)$/i;
  const redoActionRe = /^(?:relancer|refaire|recommencer|r[ée]essayer|restart|retry|redo|retake)$/i;
  const anyActionBtnRe = /^(?:commencer|d[ée]marrer|continuer|s['’]entra[îi]ner|lancer|start|continue|ouvrir|acc[ée]der|relancer|refaire|recommencer|r[ée]essayer|restart|retry|redo|retake)$/i;
  const forbiddenRe = redoMode
    ? /changer de parcours|mes parcours|cr[ée]er un parcours|ajouter un nouvel|retour|quitter|accueil|pr[ée]c[ée]dent|correction|voir le r[ée]sultat|passer\\b/i
    : /changer de parcours|mes parcours|cr[ée]er un parcours|ajouter un nouvel|retour|quitter|accueil|pr[ée]c[ée]dent|correction|voir le r[ée]sultat|r[ée]essayer|recommencer|refaire|relancer|passer\\b/i;

  const findEnclosingRow = (btn) => {
    let best = btn;
    let cur = btn.parentElement;
    for (let depth = 0; depth < 5 && cur && cur !== mainRoot && cur !== document.body; depth++) {
      const actionBtns = Array.from(cur.querySelectorAll("button, a, [role='button']"))
        .filter(b => isVisible(b) && anyActionBtnRe.test(norm(b)));
      if (actionBtns.length === 1) {
        best = cur;
      } else if (actionBtns.length > 1) {
        break;
      }
      cur = cur.parentElement;
    }
    return best;
  };

  const cleanRowIdentity = (txt) => (txt || '')
    .toLowerCase()
    .replace(/(?:relancer|refaire|recommencer|r[ée]essayer|commencer|d[ée]marrer|continuer|lancer|voir la correction|correction|valid[ée]e?|termin[ée]e?)/gi, ' ')
    .replace(/\\b\\d{2}\\/\\d{2}\\/\\d{4}\\b/g, ' ')
    .replace(/\\b\\d{1,3}\\s*%/g, ' ')
    .replace(/\\s+/g, ' ')
    .trim()
    .slice(0, 70);

  const makeTaskKey = (el, txt, rowEl, ordinalTag) => {
    const href = (el.getAttribute && el.getAttribute('href')) || '';
    if (href && !href.startsWith('#')) return `href:${href.split('#')[0].toLowerCase()}`;
    const basis = cleanRowIdentity(rowEl ? norm(rowEl) : txt) || (txt || '').toLowerCase().slice(0, 70);
    return ordinalTag ? `row:${basis}#${ordinalTag}` : `txt:${basis}`;
  };
  const isAlreadyDoneInSession = (el, txt, rowEl, ordinalTag) => {
    const k = makeTaskKey(el, txt, rowEl, ordinalTag);
    return completedKeys.has(k);
  };
  const completedTextRe = /(?:(?:^|\\D)100\\s*%|termin[ée]e?|compl[ée]t[ée]e?|completed|valid[ée]e?|refaire|recommencer|revoir|voir la correction|correction|score\\s*:)/i;
  const scorePctRe = /(?:^|\\D)(?:100|[1-9]\\d?)\\s*%/;

  const isGreenColor = (cssColor) => {
    if (!cssColor) return false;
    const m = String(cssColor).match(/rgba?\\((\\d+)\\s*,\\s*(\\d+)\\s*,\\s*(\\d+)/i);
    if (!m) return false;
    const r = parseInt(m[1], 10), g = parseInt(m[2], 10), b = parseInt(m[3], 10);
    return g >= 110 && g > r + 25 && g > b + 15;
  };

  const isCardCompleted = (card) => {
    const t = norm(card);
    if (completedTextRe.test(t) || scorePctRe.test(t)) return true;
    if (card.querySelector("[data-testid*='done'], [data-testid*='check'], [data-testid*='complete'], [data-testid*='valid'], [class*='success'], [class*='emerald'], [class*='green'], [aria-label*='termin' i], [aria-label*='valid' i], [aria-label*='compl' i]")) {
      return true;
    }
    const svgs = Array.from(card.querySelectorAll('svg'));
    for (const svg of svgs) {
      const st = window.getComputedStyle(svg);
      if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') continue;
      const sr = svg.getBoundingClientRect();
      if (sr.width < 8 || sr.height < 8) continue;
      if (isGreenColor(st.color) || isGreenColor(st.fill) || isGreenColor(st.stroke)) return true;
      const p = svg.querySelector('path, circle, polyline');
      if (p) {
        const pst = window.getComputedStyle(p);
        if (isGreenColor(pst.fill) || isGreenColor(pst.stroke)) return true;
      }
    }
    return false;
  };

  // 1. Repère TOUS les modules du planning (triés strictement par numéro Module 1, 2, 3, 4...)
  const modules = [];
  const seenModEl = new Set();
  const modClickables = Array.from(mainRoot.querySelectorAll("button, a, [role='button'], [aria-expanded], summary"));
  for (const el of modClickables) {
    if (seenModEl.has(el) || !isVisible(el) || isSidebarOrHeader(el) || el.disabled) continue;
    const txt = norm(el);
    if (!txt || txt.length > 260 || forbiddenRe.test(txt)) continue;
    if (/\\d+\\s*\\/\\s*\\d+\\s*module/i.test(txt)) continue;
    const frac = txt.match(/(\\d+)\\s*\\/\\s*(\\d+)\\s*(?:activit|exercic|le[çc]on|lesson|step|[ée]tape)?/i);
    if (!frac) continue;
    const done = parseInt(frac[1], 10);
    const total = parseInt(frac[2], 10);
    if (total <= 0) continue;
    const modMatch = txt.match(/(?:module|chapitre|partie|unit|section)\\s*(\\d+)/i);
    const modNum = modMatch ? parseInt(modMatch[1], 10) : (1000 + modules.length);
    const expanded = el.getAttribute('aria-expanded') === 'true';
    seenModEl.add(el);
    modules.push({ el, num: modNum, done, total, expanded, txt, rect: el.getBoundingClientRect() });
  }

  modules.sort((a, b) => a.num - b.num);
  const summary = modules.slice(0, 12).map(m => `M${m.num}(${m.done}/${m.total}${m.expanded ? ',open' : ''})`).join(', ');

  // 2. Si une liste de modules existe sur cette page : ORDRE STRICT OBLIGATOIRE (jamais sauter au module suivant !)
  if (modules.length > 0) {
    const candidateModIndices = [];
    if (redoMode) {
      for (let i = 0; i < modules.length; i++) candidateModIndices.push(i);
    } else {
      const firstIdx = modules.findIndex(m => m.done < m.total);
      if (firstIdx !== -1) candidateModIndices.push(firstIdx);
    }
    if (candidateModIndices.length === 0) {
      return { kind: 'all_done', summary };
    }

    const modSet = new Set(modules.map(m => m.el));
    for (const modIdx of candidateModIndices) {
      const mod = modules[modIdx];
      const nextMod = modules[modIdx + 1] || null;
      const containsOtherModule = (node) => {
        if (!node) return false;
        for (const m of modules) {
          if (m.el !== mod.el && (node === m.el || node.contains(m.el))) return true;
        }
        return false;
      };

      if (!mod.expanded) {
        if (redoMode && completedKeys.has(`mod_done:M${mod.num}`)) continue;
        mod.el.setAttribute('data-qcm-plan-target', '1');
        return {
          kind: 'module_expand',
          text: mod.txt.slice(0, 90),
          summary,
          module_num: mod.num,
          selector: "[data-qcm-plan-target='1']",
        };
      }

      // Module déjà déplié : localise son panneau d'activités (4 stratégies)
      let panel = null;
      const ctrlId = mod.el.getAttribute('aria-controls');
      if (ctrlId) {
        const ctrlEl = document.getElementById(ctrlId);
        if (ctrlEl && isVisible(ctrlEl) && !containsOtherModule(ctrlEl)) {
          panel = ctrlEl;
        }
      }
      if (!panel && mod.el.nextElementSibling && isVisible(mod.el.nextElementSibling) && !containsOtherModule(mod.el.nextElementSibling)) {
        panel = mod.el.nextElementSibling;
      }
      if (!panel && mod.el.parentElement && mod.el.parentElement.nextElementSibling
          && isVisible(mod.el.parentElement.nextElementSibling)
          && !containsOtherModule(mod.el.parentElement.nextElementSibling)) {
        panel = mod.el.parentElement.nextElementSibling;
      }
      if (!panel) {
        let anc = mod.el.parentElement;
        for (let depth = 0; depth < 5 && anc && anc !== mainRoot && anc !== document.body; depth++) {
          if (containsOtherModule(anc)) break;
          const txt = norm(anc);
          if (txt.length > mod.txt.length + 15) {
            panel = anc;
            break;
          }
          anc = anc.parentElement;
        }
      }

      const minY = mod.rect.bottom - 6;
      const maxY = nextMod ? (nextMod.rect.top + 8) : 1e9;
      const searchScope = panel || mainRoot;
      const rawNodes = Array.from(
        searchScope.querySelectorAll("a, button, [role='button'], [tabindex='0'], [class*='cursor-pointer'], [data-testid*='activity'], li")
      );

      const candidates = [];
      for (const el of rawNodes) {
        if (el === mod.el || mod.el.contains(el) || modSet.has(el)) continue;
        if (containsOtherModule(el)) continue;
        if (!isVisible(el) || isSidebarOrHeader(el) || el.disabled) continue;
        const r = el.getBoundingClientRect();
        if (!panel && (r.top < minY || r.bottom > maxY)) continue;
        if (r.height < 20 || r.width < 40) continue;
        const t = norm(el);
        if (!t || t.length < 3 || t.length > 350 || forbiddenRe.test(t)) continue;
        const tag = el.tagName.toLowerCase();
        if (tag === 'div' && el.querySelectorAll("a, button, [role='button'], li").length >= 2) continue;
        const st = window.getComputedStyle(el);
        const isInteractive = ['a', 'button'].includes(tag)
          || el.getAttribute('role') === 'button'
          || el.getAttribute('tabindex') === '0'
          || st.cursor === 'pointer'
          || (el.getAttribute('data-testid') || '').toLowerCase().includes('activity');
        if (!isInteractive) {
          if (tag === 'li' && !el.querySelector("a, button, [role='button'], [class*='cursor-pointer']")) {
            // fallback card
          } else {
            continue;
          }
        }
        candidates.push({ el, text: t, rect: r, completed: isCardCompleted(el), rowEl: findEnclosingRow(el) });
      }

      const actionRe = redoMode ? anyActionBtnRe : activityStartRe;
      const deduped = [];
      for (const c of candidates) {
        const childAction = candidates.find(other => other !== c && c.el.contains(other.el) && actionRe.test(other.text));
        if (childAction) {
          if (c.completed) childAction.completed = true;
          childAction.rowEl = c.el;
          continue;
        }
        const parentCard = candidates.find(other => other !== c && other.el.contains(c.el) && !actionRe.test(c.text));
        if (parentCard && !actionRe.test(c.text)) continue;
        deduped.push(c);
      }

      deduped.sort((a, b) => (a.rect.top - b.rect.top) || (a.rect.left - b.rect.left));

      if (deduped.length > 0) {
        const completedCount = deduped.filter(c => c.completed).length;
        let chosen = null;
        let chosenIdx = -1;
        let pickReason = redoMode ? 'redo_next' : 'first_uncompleted';

        if (redoMode) {
          for (let ci = 0; ci < deduped.length; ci++) {
            const c = deduped[ci];
            const tagId = `M${mod.num}_${ci + 1}`;
            if (!isAlreadyDoneInSession(c.el, c.text, c.rowEl, tagId)) {
              chosen = c;
              chosenIdx = ci;
              break;
            }
          }
          if (!chosen) {
            // Toutes les activités de ce module ont déjà été refaites dans cette session -> passer au module suivant !
            continue;
          }
        } else if (completedCount === 0 && mod.done > 0 && mod.done < deduped.length && deduped.length >= mod.total) {
          chosen = deduped[mod.done];
          chosenIdx = mod.done;
          pickReason = `order_index_${mod.done + 1}_of_${deduped.length}`;
        } else {
          chosenIdx = deduped.findIndex((c, ci) => !c.completed && !isAlreadyDoneInSession(c.el, c.text, c.rowEl, `M${mod.num}_${ci + 1}`));
          chosen = chosenIdx >= 0 ? deduped[chosenIdx] : null;
        }

        if (chosen) {
          const tagId = `M${mod.num}_${chosenIdx + 1}`;
          const rowTxt = norm(chosen.rowEl || chosen.el);
          chosen.el.setAttribute('data-qcm-plan-target', '1');
          return {
            kind: redoMode ? 'module_activity_redo' : 'module_activity',
            text: (rowTxt || chosen.text).slice(0, 90),
            card_text: rowTxt.slice(0, 220),
            task_key: makeTaskKey(chosen.el, chosen.text, chosen.rowEl, tagId),
            summary,
            module_num: mod.num,
            pick_reason: pickReason,
            found_cards: deduped.length,
            completed_cards: completedCount,
            selector: "[data-qcm-plan-target='1']",
          };
        }
      }

      if (!redoMode) {
        const diagNodes = Array.from((panel || mainRoot).querySelectorAll('*'))
          .filter(el => {
            if (el === mod.el || mod.el.contains(el) || !isVisible(el) || isSidebarOrHeader(el)) return false;
            const r = el.getBoundingClientRect();
            if (!panel && (r.top < minY || r.bottom > maxY)) return false;
            const t = norm(el);
            return t.length >= 3 && t.length <= 120 && el.children.length <= 4;
          })
          .slice(0, 8)
          .map(el => `${el.tagName.toLowerCase()}[tid=${el.getAttribute('data-testid') || '-'},cur=${window.getComputedStyle(el).cursor}]:${norm(el).slice(0, 40)}`);

        return {
          kind: 'module_open_no_items',
          summary,
          module_num: mod.num,
          band_min_y: minY,
          band_max_y: nextMod ? maxY : null,
          diag: diagNodes.join(' | '),
        };
      }
    }

    return { kind: 'all_done', summary };
  }

  // 3. Page hors liste de modules (tout environnement : Examens blancs, Entraînements, catalogue, autre plateforme QCM)
  const taskLinkSel = [
    "a[href*='/activity/']",
    "a[href*='/content/']",
    "a[href*='/lesson/']",
    "a[href*='/practice/']",
    "a[href*='/training/']",
    "a[href*='/quiz/']",
    "a[href*='/exam/']",
    "a[href*='/exercise/']",
    "a[href*='/test/']",
    "a[href*='/sheet/']",
    "a[href*='/chapter/']",
    "a[href*='/unit/']",
  ].join(', ');
  let linkOrd = 0;
  for (const a of Array.from(mainRoot.querySelectorAll(taskLinkSel))) {
    if (!isVisible(a) || isSidebarOrHeader(a)) continue;
    const href = (a.getAttribute('href') || '').toLowerCase();
    if (/\\/result(?:$|[/?#])/.test(href)) continue;
    const txt = norm(a);
    if (!txt || forbiddenRe.test(txt)) continue;
    linkOrd += 1;
    const rawCard = a.parentElement ? (a.parentElement.closest('li, article, section') || a.parentElement) : a;
    const card = (rawCard && rawCard.querySelectorAll('a[href]').length <= 1) ? rawCard : a;
    if (!redoMode && isCardCompleted(card)) continue;
    if (isAlreadyDoneInSession(a, txt, card, `L${linkOrd}`)) continue;
    a.setAttribute('data-qcm-plan-target', '1');
    return {
      kind: redoMode ? 'redo_button' : 'activity_link',
      text: txt.slice(0, 90),
      card_text: norm(card).slice(0, 220),
      task_key: makeTaskKey(a, txt, card, `L${linkOrd}`),
      selector: "[data-qcm-plan-target='1']",
    };
  }

  // Boutons d'action directe : en mode normal 'Commencer'/'Lancer'/'Continuer', en mode redo AUSSI 'Relancer'/'Refaire'/'Recommencer'
  const btnMatcher = redoMode ? anyActionBtnRe : activityStartRe;
  let btnOrd = 0;
  for (const btn of Array.from(mainRoot.querySelectorAll("button, a, [role='button']"))) {
    if (!isVisible(btn) || isSidebarOrHeader(btn) || btn.disabled) continue;
    const txt = norm(btn);
    if (!txt || forbiddenRe.test(txt)) continue;
    if (btnMatcher.test(txt)) {
      btnOrd += 1;
      const row = findEnclosingRow(btn);
      const rowTxt = norm(row);
      const isRedoBtn = redoActionRe.test(txt);
      if (isAlreadyDoneInSession(btn, txt, row, `B${btnOrd}`)) continue;
      btn.setAttribute('data-qcm-plan-target', '1');
      return {
        kind: isRedoBtn ? 'redo_button' : 'start_button',
        text: (rowTxt && row !== btn ? `${rowTxt.slice(0, 65)} [${txt}]` : txt).slice(0, 90),
        card_text: rowTxt.slice(0, 220),
        task_key: makeTaskKey(btn, txt, row, `B${btnOrd}`),
        selector: "[data-qcm-plan-target='1']",
      };
    }
  }

  // 4. Cartes/lignes cliquables génériques dans <main> (tout site/section sans lien explicite ni bouton)
  if (allowGenericCards) {
    const genericUiRe = /filtre|filter|trier|sort|recherch|search|param[èe]tre|setting|profil|profile|compte|account|aide|help|faq|langue|language|notification|statistique|stat|d[ée]connexion|logout|abonnement|tarif|pricing|tous|all$/i;
    const genericNodes = Array.from(
      mainRoot.querySelectorAll("a[href], [data-testid*='activity'], [data-testid*='exercise'], [data-testid*='training'], [data-testid*='card'], [class*='cursor-pointer']")
    );
    let genOrd = 0;
    for (const el of genericNodes) {
      if (!isVisible(el) || isSidebarOrHeader(el) || el.disabled) continue;
      if (el.closest('nav, [role="tablist"], form')) continue;
      const href = (el.getAttribute('href') || '').toLowerCase();
      if (href && (href.startsWith('#') || /\\/result(?:$|[/?#])|\\/settings|\\/profile|\\/account|\\/logout/.test(href))) continue;
      const r = el.getBoundingClientRect();
      if (r.width < 120 || r.height < 36 || r.height > 420) continue;
      const txt = norm(el);
      if (!txt || txt.length < 4 || txt.length > 260) continue;
      if (forbiddenRe.test(txt) || genericUiRe.test(txt)) continue;
      if (el.tagName === 'DIV' && el.querySelectorAll('a[href], button, li').length >= 3) continue;
      genOrd += 1;
      if (!redoMode && isCardCompleted(el)) continue;
      if (isAlreadyDoneInSession(el, txt, el, `G${genOrd}`)) continue;
      el.setAttribute('data-qcm-plan-target', '1');
      return {
        kind: redoMode ? 'redo_button' : 'generic_task',
        text: txt.slice(0, 90),
        card_text: txt.slice(0, 220),
        task_key: makeTaskKey(el, txt, el, `G${genOrd}`),
        selector: "[data-qcm-plan-target='1']",
      };
    }
  }

  return { kind: 'none', summary: '' };
}
"""


def _confirm_redo_modal_if_present(page: Page) -> bool:
    """Si cliquer sur 'Relancer' ouvre une modale de confirmation ('Êtes-vous sûr ?'), la valide."""
    js = """
    () => {
      const dialogs = Array.from(document.querySelectorAll("[role='dialog'], [role='alertdialog'], [aria-modal='true'], div.fixed.inset-0"));
      const okRe = /^(?:relancer|confirmer|oui|recommencer|refaire|d[ée]marrer|continuer|confirm|yes|restart|retry)$/i;
      const badRe = /annuler|non|fermer|cancel|close|quitter|sans\\s+la\\s+valider/i;
      for (const dlg of dialogs) {
        const st = window.getComputedStyle(dlg);
        if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') continue;
        const txt = (dlg.innerText || '').toLowerCase();
        if (/quitter l['’]activit[ée] sans la valider/.test(txt)) continue;
        if (txt.length > 600) continue;
        for (const btn of Array.from(dlg.querySelectorAll('button'))) {
          if (btn.disabled) continue;
          const r = btn.getBoundingClientRect();
          if (r.width <= 12 || r.height <= 12) continue;
          const bt = (btn.innerText || '').replace(/\\s+/g, ' ').trim();
          if (!bt || badRe.test(bt)) continue;
          if (okRe.test(bt)) {
            btn.click();
            return bt;
          }
        }
      }
      return '';
    }
    """
    try:
        clicked = str(page.evaluate(js) or "").strip()
        if clicked:
            logger.info("Modale de confirmation 'Relancer' validée (%r).", clicked)
            page.wait_for_timeout(400)
            return True
    except Exception:
        pass
    return False


def _find_uncompleted_planning_target(
    page: Page,
    llm: LocalLLMClient | None = None,
    auto_mode: bool = False,
    state: SessionState | None = None,
    allow_generic_cards: bool = False,
    redo_mode: bool = False,
) -> tuple[Locator | None, str, str, bool, dict[str, Any]]:
    """Sur TOUT environnement (planning, entraînement, examens, catalogue, LMS), trouve la prochaine tâche (ou 'Relancer')."""
    completed_list = sorted(state.completed_task_keys) if state is not None else []
    try:
        info = page.evaluate(
            _FIND_PLANNING_TARGET_JS,
            {
                "completedKeys": completed_list,
                "allowGenericCards": allow_generic_cards,
                "redoMode": redo_mode,
            },
        )
    except Exception as exc:
        logger.debug("Evaluation _FIND_PLANNING_TARGET_JS échouée : %s", exc)
        return None, "", "", False, {}
    if not isinstance(info, dict):
        return None, "", "", False, {}

    summary = str(info.get("summary") or "")
    kind = str(info.get("kind") or "none")
    if summary:
        logger.info("Planning modules (ordre strict%s) : %s", ", mode Relancer" if redo_mode else "", summary)

    if kind == "all_done":
        logger.info(
            "Planning : tous les exercices %s sont terminés !",
            "à relancer dans cette session" if redo_mode else "du parcours",
        )
        return None, "", summary, True, info

    sel = info.get("selector")
    is_redo_kind = kind in ("redo_button", "module_activity_redo")
    if sel:
        loc = _first_visible_locator(page, sel)
        if loc is not None and _is_clickable_nav_button(loc, allow_redo=is_redo_kind or redo_mode):
            extra = ""
            if kind in ("module_activity", "module_activity_redo"):
                extra = f" [M{info.get('module_num')}, {info.get('pick_reason')}, cartes={info.get('found_cards')}, terminées={info.get('completed_cards')}]"
            logger.info(
                "Tâche suivante dans l'ordre (%s%s) -> %r",
                kind,
                extra,
                info.get("text", ""),
            )
            return loc, sel, summary, True, info

    if kind == "module_open_no_items":
        logger.warning(
            "Planning : Module %s est ouvert mais aucune activité cliquable détectée directement (diag=%s).",
            info.get("module_num"),
            info.get("diag") or "-",
        )
        if auto_mode and llm is not None:
            llm_sel = detect_next_action_button_with_llm(
                page,
                llm,
                min_y=info.get("band_min_y"),
                max_y=info.get("band_max_y"),
                exclude_modules=True,
            )
            if llm_sel:
                for loc in _all_visible_locators(page, llm_sel):
                    if _is_clickable_nav_button(loc, allow_redo=redo_mode):
                        return loc, llm_sel, summary, True, info
        return None, "", summary, True, info

    return None, "", summary, False, info


def _record_pending_task_meta(
    page: Page,
    state: SessionState | None,
    btn_text: str,
    meta: dict[str, Any] | None = None,
) -> None:
    """Mémorise le hub d'origine, la clé de tâche et la durée affichée sur la carte/intro avant d'entrer."""
    if state is None:
        return
    m = meta or {}
    kind = str(m.get("kind") or "")
    # Ne pas écraser l'activité en cours lors d'un simple dépliage d'accordéon
    if kind == "module_expand":
        _remember_hub_url(page, state)
        return
    _remember_hub_url(page, state)
    t_key = str(m.get("task_key") or "").strip()
    if not t_key and btn_text:
        t_key = f"txt:{btn_text.strip().lower()[:80]}"
    if t_key:
        state.current_task_key = t_key
    dur = parse_duration_seconds(btn_text)
    if dur is None:
        card_txt = str(m.get("card_text") or "")
        dur = parse_duration_seconds(card_txt)
    if dur is None:
        # Vérifie aussi si la page d'intro affiche 'Durée estimée : X min'
        page_dur, _, _ = detect_page_allotted_time(page)
        dur = page_dur
    if dur is not None:
        state.next_activity_allotted_sec = dur
        logger.info("Durée impartie repérée avant entrée dans la tâche : %.0fs (%.1f min).", dur, dur / 60.0)


def _find_next_progression_button(
    page: Page,
    selectors: dict[str, Any],
    llm: LocalLLMClient | None = None,
    auto_mode: bool = False,
    state: SessionState | None = None,
) -> tuple[Locator | None, str, str, dict[str, Any]]:
    """Trouve le meilleur bouton/carte pour avancer vers la tâche suivante (ou 'Relancer' si demandé / tout fini)."""
    on_result = is_result_screen_visible(page, selectors)
    prefer_redo = bool(state is not None and state.redo_completed)

    # 1. Sur tout environnement hors écran de résultat :
    #    - Si --redo / -Relancer est actif : cible immédiatement les exercices à relancer (jamais 2 fois le même !)
    #    - Sinon : cherche d'abord les tâches non terminées, puis bascule automatiquement sur 'Relancer' s'il n'en reste plus
    if not on_result:
        if prefer_redo:
            redo_loc, redo_sel, redo_sig, handled_redo, redo_meta = _find_uncompleted_planning_target(
                page, llm=llm, auto_mode=auto_mode, state=state, allow_generic_cards=False, redo_mode=True
            )
            if redo_loc is not None:
                return redo_loc, redo_sel, redo_sig, redo_meta
            if handled_redo and redo_meta.get("kind") == "all_done":
                return None, "", redo_sig, redo_meta
        else:
            plan_loc, plan_sel, plan_sig, handled_planning, meta = _find_uncompleted_planning_target(
                page, llm=llm, auto_mode=auto_mode, state=state, allow_generic_cards=False, redo_mode=False
            )
            if plan_loc is not None:
                return plan_loc, plan_sel, plan_sig, meta
            if handled_planning and meta.get("kind") != "all_done":
                return None, "", plan_sig, meta

    # 2. Boutons explicites de suite ('Activité suivante', 'Exercice suivant', 'Suivant', 'Continuer', 'Démarrer', ...)
    candidates: list[str] = []
    cfg_sel = selectors.get("next_form_button")
    if isinstance(cfg_sel, str) and cfg_sel.strip():
        candidates.append(cfg_sel.strip())
    candidates.extend(_DEFAULT_NEXT_FORM_SELECTORS)

    for sel in candidates:
        for loc in _all_visible_locators(page, sel):
            if _is_clickable_nav_button(loc):
                return loc, sel, "", {"kind": "next_button"}

    # 3. Hors écran de résultat : scan universel des cartes cliquables + repli automatique sur les boutons 'Relancer'
    if not on_result:
        if not prefer_redo:
            # Repli automatique : si aucun exercice neuf n'est trouvé sur la page, relance le 1er exercice non encore refait !
            redo_loc, redo_sel, redo_sig, _, redo_meta = _find_uncompleted_planning_target(
                page, llm=llm, auto_mode=auto_mode, state=state, allow_generic_cards=False, redo_mode=True
            )
            if redo_loc is not None:
                return redo_loc, redo_sel, redo_sig, redo_meta

        gen_loc, gen_sel, gen_sig, _, gen_meta = _find_uncompleted_planning_target(
            page, llm=llm, auto_mode=auto_mode, state=state, allow_generic_cards=True, redo_mode=prefer_redo
        )
        if gen_loc is not None:
            return gen_loc, gen_sel, gen_sig, gen_meta

        if not prefer_redo:
            gen_redo_loc, gen_redo_sel, gen_redo_sig, _, gen_redo_meta = _find_uncompleted_planning_target(
                page, llm=llm, auto_mode=auto_mode, state=state, allow_generic_cards=True, redo_mode=True
            )
            if gen_redo_loc is not None:
                return gen_redo_loc, gen_redo_sel, gen_redo_sig, gen_redo_meta

    # 4. Repli LLM [AUTO-NAV] universel dans <main>
    if auto_mode and llm is not None:
        llm_sel = detect_next_action_button_with_llm(page, llm)
        if llm_sel:
            for loc in _all_visible_locators(page, llm_sel):
                if _is_clickable_nav_button(loc):
                    return loc, llm_sel, "", {"kind": "llm_nav"}

    return None, "", "", {}


def _wait_remaining_form_time(
    page: Page,
    form_start: float,
    target_form_sec: float,
    keepalive_sec: float,
    state: SessionState,
    max_session_sec: float,
    label: str,
    live_deadline_mono: float | None = None,
    safety_margin_sec: float = 20.0,
) -> bool:
    """Attend le temps imparti restant (borné par le chrono temps réel s'il existe). Retourne False si arrêté."""
    now = time.monotonic()
    remaining = target_form_sec - (now - form_start)
    if live_deadline_mono is not None:
        max_safe_wait = max(0.0, (live_deadline_mono - safety_margin_sec) - now)
        if remaining > max_safe_wait:
            logger.info(
                "Chrono en direct détecté : attente bornée à %.1fs (au lieu de %.1fs) pour soumettre %.0fs avant la fin.",
                max_safe_wait,
                remaining,
                safety_margin_sec,
            )
            remaining = max_safe_wait
    if remaining > 0.5:
        logger.info(
            "Attente du temps imparti (%s) : %.1fs restantes pour atteindre la durée cible (%.1fs, avec keepalive)...",
            label,
            remaining,
            target_form_sec,
        )
        paced_sleep(page, remaining, keepalive_sec, state, max_session_sec)
    return not state.stop_requested


_FIND_RETURN_TO_LIST_JS = """
() => {
  document.querySelectorAll("[data-qcm-return-btn]").forEach(e => e.removeAttribute("data-qcm-return-btn"));

  const isVisible = (el) => {
    if (!el) return false;
    const st = window.getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') return false;
    const r = el.getBoundingClientRect();
    return r.width > 16 && r.height > 14;
  };
  const norm = (el) => (el ? (el.innerText || el.textContent || '') : '').replace(/\\s+/g, ' ').trim();
  const rejectRe = /changer de parcours|cr[ée]er|correction|voir la correction|r[ée]essayer|recommencer|refaire|d[ée]connexion|logout|sans\\s+la\\s+valider/i;

  // Priorité 1 : lien direct vers /user-plannings/<id>
  for (const a of Array.from(document.querySelectorAll("a[href*='/user-plannings/'], a[href*='/plannings/']"))) {
    if (!isVisible(a)) continue;
    const txt = norm(a);
    if (rejectRe.test(txt)) continue;
    a.setAttribute('data-qcm-return-btn', '1');
    return { kind: 'planning_link', text: txt.slice(0, 80) || a.getAttribute('href'), selector: "[data-qcm-return-btn='1']" };
  }

  // Priorité 2 : bouton explicite de retour à la liste / au parcours / catalogue / fin d'écran de résultat
  const returnRe = /(?:retour\\s+au\\s+parcours|retour\\s+[àa]\\s+la\\s+liste|retour\\s+au\\s+planning|revenir\\s+au\\s+parcours|retour\\s+aux\\s+(?:activit[ée]s|exercices|entra[îi]nements|modules|cours)|voir\\s+le\\s+parcours|mon\\s+parcours|retour\\s+au\\s+(?:module|cours)|back\\s+to\\s+(?:path|list|planning|modules|course|exercises|dashboard|home)|all\\s+exercises|^retour$|^terminer$|^fermer$|^quitter$|^close$|^done$)/i;
  const mainRoot = document.querySelector('main') || document.body;
  let best = null;
  let bestScore = -1;
  for (const el of Array.from(mainRoot.querySelectorAll("button, a, [role='button']"))) {
    if (!isVisible(el) || el.disabled) continue;
    const txt = norm(el);
    if (!txt || txt.length > 70 || rejectRe.test(txt)) continue;
    if (!returnRe.test(txt)) continue;
    let score = 10;
    if (/parcours|liste|planning|activit[ée]s|exercices|entra[îi]nements|module|cours|path|list|course/i.test(txt)) score += 25;
    if (/^retour$/i.test(txt)) score += 10;
    if (score > bestScore) {
      bestScore = score;
      best = el;
    }
  }
  if (best) {
    best.setAttribute('data-qcm-return-btn', '1');
    return { kind: 'return_button', text: norm(best).slice(0, 80), selector: "[data-qcm-return-btn='1']" };
  }

  // Priorité 3 : lien de section dans la barre latérale / navigation ('Parcours', 'Entraînement', 'Examens', 'Exercices', 'Cours')
  for (const a of Array.from(document.querySelectorAll("[data-testid='sidebar'] a, aside a, nav a"))) {
    if (!isVisible(a)) continue;
    const txt = norm(a);
    if (/^(?:parcours|entra[îi]nements?|exercices?|examens?|cours|modules?|my\\s+path|planning|training|practice|courses?)$/i.test(txt)) {
      a.setAttribute('data-qcm-return-btn', '1');
      return { kind: 'sidebar_section', text: txt, selector: "[data-qcm-return-btn='1']" };
    }
  }

  return null;
}
"""


def _find_return_to_list_button(page: Page) -> tuple[Locator | None, str, str]:
    """Après une activité terminée, trouve le bouton/lien pour retourner à la liste/hub d'activités."""
    try:
        info = page.evaluate(_FIND_RETURN_TO_LIST_JS)
    except Exception:
        return None, "", ""
    if not isinstance(info, dict) or not info.get("selector"):
        return None, "", ""
    loc = _first_visible_locator(page, info["selector"])
    if loc is None:
        return None, "", ""
    return loc, str(info["selector"]), str(info.get("text") or info["selector"])


def _return_to_planning_list(
    page: Page,
    state: SessionState,
    keepalive_sec: float,
    max_session_sec: float,
    *,
    force_leave_current: bool = False,
) -> bool:
    """Retourne à la liste/hub des activités quel que soit l'environnement (bouton retour, URL hub, planning ou go_back)."""
    cur_url = (page.url or "").split("#")[0]
    if not force_leave_current and _RE_PLANNING_DETAIL_URL.search(cur_url):
        return True

    # 1. Clique sur un bouton/lien 'Retour au parcours' / 'Retour à la liste' / 'Fermer' / section sidebar
    ret_btn, ret_sel, ret_txt = _find_return_to_list_button(page)
    if ret_btn is not None:
        logger.info(
            "Aucun bouton 'Suivant' disponible : retour automatique vers la liste via %r (%s).",
            ret_txt,
            ret_sel,
        )
        try:
            ret_btn.scroll_into_view_if_needed(timeout=DOM_READ_TIMEOUT_MS)
            ret_btn.click(timeout=5000)
            paced_sleep(page, random.uniform(2.0, 3.5), keepalive_sec, state, max_session_sec)
            if (page.url or "").split("#")[0] != cur_url or _NON_LESSON_URL_RE.search(page.url or ""):
                _remember_planning_url(page, state)
                return True
        except Exception as exc:
            logger.debug("Clic retour liste échoué (%s) -> fallback URL hub.", exc)

    # 2. Fallback direct : navigue vers la dernière URL hub/catalogue ou planning mémorisée (tout environnement)
    target_hub = state.last_hub_url or state.planning_url
    if force_leave_current and target_hub == cur_url and state.planning_url and state.planning_url != cur_url:
        target_hub = state.planning_url
    if target_hub and target_hub != cur_url:
        logger.info(
            "Retour direct vers la liste/hub mémorisée (%s) pour continuer la tâche suivante.",
            target_hub,
        )
        try:
            page.goto(target_hub, wait_until="domcontentloaded", timeout=15000)
            paced_sleep(page, random.uniform(2.5, 4.0), keepalive_sec, state, max_session_sec)
            return True
        except Exception as exc:
            logger.warning("Retour direct vers %s échoué : %s", target_hub, exc)

    # 3. Ultime filet universel : retour navigateur (page.go_back) sur tout site inconnu
    try:
        logger.info("Repli universel : retour arrière navigateur (go_back) vers la liste précédente...")
        page.go_back(wait_until="domcontentloaded", timeout=10000)
        paced_sleep(page, random.uniform(2.0, 3.5), keepalive_sec, state, max_session_sec)
        if (page.url or "").split("#")[0] != cur_url:
            return True
    except Exception as exc:
        logger.debug("go_back ignoré : %s", exc)

    return False


def advance_to_next_form(
    page: Page,
    llm: LocalLLMClient,
    selectors: dict[str, Any],
    state: SessionState,
    keepalive_sec: float,
    max_session_sec: float,
    auto_mode: bool = False,
    max_hops: int = 8,
    lesson_file: Path | None = None,
    pacing_cfg: dict[str, Any] | None = None,
) -> bool:
    """Enchaîne automatiquement après une tâche finie quel que soit l'environnement (Suivant -> Liste/Hub -> Tâche suivante)."""
    p_cfg = pacing_cfg or {}
    lesson_min = float(p_cfg.get("lesson_read_min_sec", 15))
    lesson_max = float(p_cfg.get("lesson_read_max_sec", 35))
    res_min = float(p_cfg.get("result_pause_min_sec", 6))
    res_max = float(p_cfg.get("result_pause_max_sec", 10))
    visited_actions: set[tuple[str, str, str]] = set()
    did_result_pause = False

    for hop in range(1, max_hops + 1):
        if state.stop_requested:
            return False

        _remember_planning_url(page, state)
        cur_url = (page.url or "").split("#")[0]
        on_result_screen = is_result_screen_visible(page, selectors)

        # Pause dédiée sur l'écran de résultat avant toute navigation de sortie (valide bien l'activité côté serveur)
        if on_result_screen and not did_result_pause and res_max > 0:
            pause_sec = random.uniform(res_min, max(res_min, res_max))
            logger.info("Pause sur l'écran de résultat : %.1fs avant de quitter l'activité...", pause_sec)
            paced_sleep(page, pause_sec, keepalive_sec, state, max_session_sec)
            did_result_pause = True
            if state.stop_requested:
                return False

        # Vérifie si le QCM suivant (questions non répondues) ou une fiche est déjà affiché(e)
        if not on_result_screen:
            _, blocks = extract_question_blocks(page, selectors)
            if any(not b.already_answered for b in blocks):
                logger.info("Nouveau QCM détecté (%d bloc(s) prêts) après %d transition(s).", len(blocks), hop - 1)
                return True
            try:
                study_chk = page.evaluate(_DETECT_STUDY_ACTIVITY_JS)
                if isinstance(study_chk, dict) and study_chk.get("is_study_activity"):
                    logger.info(
                        "Nouvelle activité fiche/leçon détectée (%r) après %d transition(s).",
                        study_chk.get("title") or "Fiche",
                        hop - 1,
                    )
                    return True
            except Exception:
                pass

        btn, matched_sel, plan_sig, meta = _find_next_progression_button(
            page, selectors, llm=llm, auto_mode=auto_mode, state=state
        )
        if btn is None:
            # Si tous les modules de ce parcours sont terminés, remonte à la liste des parcours/hub
            if meta.get("kind") == "all_done":
                if _return_to_planning_list(
                    page, state, keepalive_sec, max_session_sec, force_leave_current=True
                ):
                    continue
            # Sinon, retourne automatiquement à la liste/hub des activités pour lancer la suivante !
            if on_result_screen or not _NON_LESSON_URL_RE.search(cur_url):
                if _return_to_planning_list(page, state, keepalive_sec, max_session_sec):
                    continue
            logger.info(
                "Aucun bouton de suite ni retour vers la liste disponible sur '%s'.",
                page.url,
            )
            return False

        btn_text = _safe_inner_text(btn) or matched_sel
        action_key = (cur_url, plan_sig, btn_text[:80])
        if action_key in visited_actions:
            if on_result_screen and _return_to_planning_list(page, state, keepalive_sec, max_session_sec):
                continue
            logger.warning(
                "Anti-boucle navigation : action %r déjà exécutée sur '%s' -> arrêt de l'enchaînement.",
                btn_text[:60],
                cur_url,
            )
            return False
        visited_actions.add(action_key)

        # Mémorise le hub d'origine, la tâche ciblée et la durée impartie affichée sur la carte/intro
        if not on_result_screen:
            _record_pending_task_meta(page, state, btn_text, meta)
            lesson_txt = capture_lesson_sheet(page, lesson_file=lesson_file)
            if lesson_txt:
                state.lesson_context = lesson_txt
                read_sec = random.uniform(lesson_min, max(lesson_min, lesson_max))
                logger.info(
                    "Temps de lecture imparti sur la fiche de vocabulaire : %.1fs avant de continuer...",
                    read_sec,
                )
                paced_sleep(page, read_sec, keepalive_sec, state, max_session_sec)
                if state.stop_requested:
                    return False

        logger.info(
            "Enchaînement tâche suivante (étape %d/%d) : clic sur %r (%s).",
            hop,
            max_hops,
            btn_text,
            matched_sel,
        )
        try:
            btn.evaluate("el => el.scrollIntoView({ block: 'center', inline: 'nearest' })")
        except Exception:
            try:
                btn.scroll_into_view_if_needed(timeout=DOM_READ_TIMEOUT_MS)
            except Exception:
                pass
        try:
            btn.click(timeout=5000)
        except Exception as exc:
            logger.warning("Clic sur bouton suivant (%r) échoué : %s", btn_text, exc)
            if on_result_screen and _return_to_planning_list(page, state, keepalive_sec, max_session_sec):
                continue
            return False

        if meta.get("kind") in ("redo_button", "module_activity_redo"):
            paced_sleep(page, 0.8, keepalive_sec, state, max_session_sec)
            _confirm_redo_modal_if_present(page)

        paced_sleep(page, random.uniform(2.0, 3.5), keepalive_sec, state, max_session_sec)

        # Après clic, re-vérifie immédiatement si le QCM suivant ou une fiche est chargé(e)
        if not is_result_screen_visible(page, selectors):
            _, blocks = extract_question_blocks(page, selectors)
            if any(not b.already_answered for b in blocks):
                logger.info("QCM suivant prêt (%d bloc(s) détecté(s)) !", len(blocks))
                return True
            try:
                study_chk = page.evaluate(_DETECT_STUDY_ACTIVITY_JS)
                if isinstance(study_chk, dict) and study_chk.get("is_study_activity"):
                    logger.info("Activité fiche suivante prête (%r) !", study_chk.get("title") or "Fiche")
                    return True
            except Exception:
                pass

    return False


def resolve_pacing_profile(
    config: dict[str, Any], profile_name: str | None = None
) -> tuple[str, dict[str, Any]]:
    """Résout le profil de pacing (long, short, ...) depuis config.json."""
    pacing_root = config.get("pacing") or {}
    profiles = pacing_root.get("profiles")

    if isinstance(profiles, dict) and profiles:
        chosen_name = profile_name or pacing_root.get("default_profile") or next(iter(profiles))
        if chosen_name not in profiles:
            available = ", ".join(sorted(profiles.keys()))
            raise ValueError(
                f"Profil de pacing inconnu : '{chosen_name}'. Profils disponibles : {available}."
            )
        merged = {
            k: v for k, v in pacing_root.items() if k not in ("profiles", "default_profile")
        }
        merged.update(profiles[chosen_name])
        return str(chosen_name), merged

    # Rétrocompatibilité si config.json utilise un bloc pacing plat sans 'profiles'
    if profile_name:
        raise ValueError(
            f"Profil '{profile_name}' demandé mais 'pacing.profiles' est absent de config.json."
        )
    return "default", dict(pacing_root)


def run_single_form(
    page: Page,
    llm: LocalLLMClient,
    config: dict[str, Any],
    selectors: dict[str, Any],
    state: SessionState,
    max_session_sec: float,
    dry_run: bool = False,
    profile_name: str | None = None,
    auto_mode: bool = False,
    selectors_path: Path | None = None,
    dump_path: Path | None = None,
    lesson_file: Path | None = None,
    audio_transcriber: LocalAudioTranscriber | None = None,
    audio_sniffer: AudioNetworkSniffer | None = None,
    adaptive_pacing: bool = True,
) -> bool:
    """Exécute un formulaire QCM complet avec pacing adaptatif (temps imparti) ou profil configuré."""
    active_profile, pacing_cfg = resolve_pacing_profile(config, profile_name)
    if not adaptive_pacing:
        pacing_cfg = dict(pacing_cfg)
        pacing_cfg["adaptive"] = {"enabled": False}
    session_cfg = config["session"]

    min_dur = float(pacing_cfg.get("min_duration_sec", 345))
    max_dur = float(pacing_cfg.get("max_duration_sec", 525))
    if max_dur < min_dur:
        min_dur, max_dur = max_dur, min_dur

    adaptive_cfg = pacing_cfg.get("adaptive") or {}
    safety_margin_sec = float(adaptive_cfg.get("safety_margin_sec", 20))
    target_form_sec = random.uniform(min_dur, max_dur)
    live_deadline_mono: float | None = None
    estimated_steps = max(1, int(pacing_cfg.get("estimated_steps_per_form", 10)))
    keepalive_sec = float(pacing_cfg.get("keepalive_interval_sec", 20))
    jitter_min = float(pacing_cfg.get("action_jitter_min_sec", 0.6))
    jitter_max = float(pacing_cfg.get("action_jitter_max_sec", 1.8))
    result_timeout_ms = int(session_cfg.get("result_timeout_ms", 15000))

    form_start = time.monotonic()
    step_index = 0
    section_step_index = 0
    remap_attempts_on_step = 0
    unanswered_retry_passes = 0
    consecutive_llm_errors = 0
    idle_since: float | None = None
    visited_intro_counts: dict[tuple[str, str, str], int] = {}
    last_intro_url: str = ""
    stall_recovery_sec = float(session_cfg.get("stall_recovery_sec", 30))

    logger.info(
        "Début formulaire #%d [profil: %s | adaptatif: %s] — durée de repli : %.1fs (entre %.0fs et %.0fs).",
        state.forms_completed + 1,
        active_profile,
        "oui" if bool(adaptive_cfg.get("enabled", True)) else "non",
        target_form_sec,
        min_dur,
        max_dur,
    )

    while not state.stop_requested:
        if (time.monotonic() - state.session_start_mono) >= max_session_sec:
            logger.info("Durée maximale de session atteinte.")
            state.stop_requested = True
            return False

        _remember_planning_url(page, state)

        if is_result_screen_visible(page, selectors):
            if step_index > 0:
                if not _wait_remaining_form_time(
                    page,
                    form_start,
                    target_form_sec,
                    keepalive_sec,
                    state,
                    max_session_sec,
                    "avant passage au QCM suivant",
                    live_deadline_mono=live_deadline_mono,
                    safety_margin_sec=safety_margin_sec,
                ):
                    return False
                if not _wait_post_validation_settle(
                    page, pacing_cfg, keepalive_sec, state, max_session_sec, "écran de résultat"
                ):
                    return False
                logger.info("Écran de résultat détecté : formulaire validé.")
                return True
            # Déjà sur un écran de résultat (0 question traitée) -> retourne automatiquement à la liste/activité suivante !
            if not dry_run:
                logger.info(
                    "Écran de résultat déjà affiché ('%s') : retour autonome vers la liste/activité suivante...",
                    page.url,
                )
                advanced = advance_to_next_form(
                    page=page,
                    llm=llm,
                    selectors=selectors,
                    state=state,
                    keepalive_sec=keepalive_sec,
                    max_session_sec=max_session_sec,
                    auto_mode=auto_mode,
                    lesson_file=lesson_file,
                    pacing_cfg=pacing_cfg,
                )
                if advanced:
                    form_start = time.monotonic()
                    continue
            logger.info(
                "Toujours sur un écran de résultat ('%s') avec 0 question traitée — en attente d'un nouvel exercice...",
                page.url,
            )
            paced_sleep(page, 4.0, keepalive_sec, state, max_session_sec)
            continue

        mute_audio_elements(page, selectors)
        dismiss_stray_popups(page)

        context_text, blocks = extract_question_blocks(page, selectors)
        if not blocks:
            # 1. Vérifie d'abord si une activité fiche/leçon (grammaire/vocabulaire, y compris en overlay) est ouverte
            if handle_study_sheet_activity(
                page=page,
                pacing_cfg=pacing_cfg,
                keepalive_sec=keepalive_sec,
                state=state,
                max_session_sec=max_session_sec,
                lesson_file=lesson_file,
                dry_run=dry_run,
            ):
                if state.current_task_key:
                    state.completed_task_keys.add(state.current_task_key)
                    state.current_task_key = ""
                state.next_activity_allotted_sec = None
                visited_intro_counts.clear()
                idle_since = None
                form_start = time.monotonic()
                logger.info("Activité fiche validée ! Poursuite automatique vers la prochaine activité...")
                continue

            logger.info(
                "Aucun bloc question extrait sur '%s' avec container=%r | question=%r | options=%r.",
                page.url,
                selectors.get("question_container"),
                selectors.get("question_text"),
                selectors.get("options"),
            )
            if auto_mode and selectors_path is not None and remap_attempts_on_step < 2:
                remap_attempts_on_step += 1
                try:
                    updated = auto_map_page(
                        page=page,
                        llm=llm,
                        selectors_path=selectors_path,
                        existing_selectors=selectors,
                        dump_path=dump_path,
                    )
                    selectors.update(updated)
                    context_text, blocks = extract_question_blocks(page, selectors)
                except Exception as exc:
                    logger.warning("[AUTO-MAP] Re-mapping échoué : %s", exc)
            if not blocks:
                # 2. Navigation autonome universelle (planning, entraînement, examens, catalogue, autre LMS)
                if not dry_run:
                    cur_intro_url = (page.url or "").split("#")[0]
                    if cur_intro_url != last_intro_url:
                        visited_intro_counts.clear()
                        last_intro_url = cur_intro_url
                    intro_btn, intro_sel, plan_sig, intro_meta = _find_next_progression_button(
                        page, selectors, llm=llm if auto_mode else None, auto_mode=auto_mode, state=state
                    )
                    if intro_btn is None and intro_meta.get("kind") == "all_done":
                        if _return_to_planning_list(
                            page, state, keepalive_sec, max_session_sec, force_leave_current=True
                        ):
                            idle_since = None
                            continue
                    if intro_btn is not None:
                        intro_label = (_safe_inner_text(intro_btn) or intro_sel)[:80]
                        action_key = (cur_intro_url, plan_sig, intro_label)
                        tries = visited_intro_counts.get(action_key, 0)
                        if tries >= 2:
                            # Marque la cible récalcitrante comme déjà tentée pour ne pas bloquer indéfiniment
                            failed_key = str(intro_meta.get("task_key") or "")
                            if failed_key and intro_meta.get("kind") not in ("module_expand",):
                                state.completed_task_keys.add(failed_key)
                                logger.warning(
                                    "Tâche %r bloquée après 2 essais -> passage à la suivante dans la liste.",
                                    intro_label,
                                )
                                visited_intro_counts.pop(action_key, None)
                                continue
                            logger.warning(
                                "Anti-boucle : l'action %r sur '%s' (%s) a échoué 2 fois sans ouvrir l'activité. "
                                "Tentative de retour au hub...",
                                intro_label,
                                cur_intro_url,
                                plan_sig or "hors-planning",
                            )
                            if _return_to_planning_list(
                                page, state, keepalive_sec, max_session_sec, force_leave_current=True
                            ):
                                visited_intro_counts.clear()
                                continue
                            paced_sleep(page, 6.0, keepalive_sec, state, max_session_sec)
                            continue
                        visited_intro_counts[action_key] = tries + 1
                        _record_pending_task_meta(page, state, intro_label, intro_meta)
                        lesson_txt = capture_lesson_sheet(page, lesson_file=lesson_file)
                        if lesson_txt:
                            state.lesson_context = lesson_txt
                            state.lessons_captured += 1
                            l_min = float(pacing_cfg.get("lesson_read_min_sec", 15))
                            l_max = float(pacing_cfg.get("lesson_read_max_sec", 35))
                            read_sec = random.uniform(l_min, max(l_min, l_max))
                            logger.info(
                                "Temps de lecture imparti sur la fiche de vocabulaire : %.1fs avant d'entrer dans l'exercice...",
                                read_sec,
                            )
                            paced_sleep(page, read_sec, keepalive_sec, state, max_session_sec)
                            if state.stop_requested:
                                return False
                        logger.info(
                            "Navigation autonome : clic automatique sur %r (%s).",
                            _safe_inner_text(intro_btn) or intro_sel,
                            intro_sel,
                        )
                        try:
                            intro_btn.evaluate("el => el.scrollIntoView({ block: 'center', inline: 'nearest' })")
                        except Exception:
                            try:
                                intro_btn.scroll_into_view_if_needed(timeout=DOM_READ_TIMEOUT_MS)
                            except Exception:
                                pass
                        try:
                            intro_btn.click(timeout=5000)
                        except Exception as exc:
                            logger.debug("Clic standard navigation échoué (%s) -> essai force=True.", exc)
                            try:
                                intro_btn.click(force=True, timeout=5000)
                            except Exception as exc2:
                                logger.debug("Clic intro ignoré : %s", exc2)
                                continue
                        if intro_meta.get("kind") in ("redo_button", "module_activity_redo"):
                            paced_sleep(page, 0.8, keepalive_sec, state, max_session_sec)
                            _confirm_redo_modal_if_present(page)
                        paced_sleep(page, random.uniform(2.0, 3.5), keepalive_sec, state, max_session_sec)
                        idle_since = None
                        continue

                now_m = time.monotonic()
                if idle_since is None:
                    idle_since = now_m
                elif (now_m - idle_since) >= stall_recovery_sec:
                    logger.warning(
                        "Page inactive depuis %.0fs : fermeture popups parasites et retour autonome vers la liste/hub...",
                        now_m - idle_since,
                    )
                    dismiss_stray_popups(page)
                    if not dry_run:
                        _return_to_planning_list(
                            page, state, keepalive_sec, max_session_sec, force_leave_current=True
                        )
                    idle_since = now_m

                logger.info("En attente d'une question ou de l'écran de résultat...")
                paced_sleep(page, 2.0, keepalive_sec, state, max_session_sec)
                if is_result_screen_visible(page, selectors):
                    return True
                continue

        # Calibre (ou recalibre si une nouvelle section chronométrée démarre, ex. Listening 45m -> Reading 75m)
        need_calibrate = (step_index == 0)
        page_allotted: float | None = None
        is_live_timer = False
        raw_timer_lbl = ""
        if need_calibrate:
            page_allotted, is_live_timer, raw_timer_lbl = detect_page_allotted_time(page)
        elif live_deadline_mono is not None and bool(adaptive_cfg.get("enabled", True)):
            page_allotted, is_live_timer, raw_timer_lbl = detect_page_allotted_time(page)
            if page_allotted is not None and is_live_timer:
                expected_left = max(0.0, live_deadline_mono - time.monotonic())
                # Si le chrono remonte nettement (+3 min), une nouvelle section d'examen vient de commencer !
                if (page_allotted - expected_left) > 180.0:
                    need_calibrate = True
                    logger.info(
                        "Nouvelle section chronométrée détectée (%s = %.1f min vs %.1f min restantes) -> recalibrage du pacing !",
                        raw_timer_lbl,
                        page_allotted / 60.0,
                        expected_left / 60.0,
                    )

        if need_calibrate:
            form_start = time.monotonic()
            section_step_index = 0
            chosen_allotted = page_allotted if page_allotted is not None else state.next_activity_allotted_sec
            state.next_activity_allotted_sec = None
            new_target, used_adaptive, safe_cap = compute_adaptive_target_sec(
                allotted_sec=chosen_allotted,
                is_live_countdown=bool(is_live_timer and page_allotted is not None),
                pacing_cfg=pacing_cfg,
                fallback_min=min_dur,
                fallback_max=max_dur,
            )
            cur_prog, tot_prog = detect_question_progress(page)
            if used_adaptive and chosen_allotted is not None:
                target_form_sec = new_target
                live_deadline_mono = (form_start + chosen_allotted) if (is_live_timer and page_allotted is not None) else None
                if tot_prog is not None and tot_prog >= len(blocks):
                    estimated_steps = max(len(blocks), tot_prog - max(0, (cur_prog or 1) - 1))
                elif chosen_allotted > 300:
                    # Estime ~28s imparties par question si aucun compteur X/N n'est visible (ex. 45 min -> ~96 Q)
                    estimated_steps = max(int(pacing_cfg.get("estimated_steps_per_form", 10)), int(chosen_allotted / 28))
                src_desc = f"page {raw_timer_lbl!r}" if page_allotted is not None else "carte/intro"
                logger.info(
                    "Pacing adaptatif activé : temps imparti = %.0fs (%.1f min, source=%s, chrono=%s) -> durée cible = %.1fs (%.1f min | étapes est.=%d)%s.",
                    chosen_allotted,
                    chosen_allotted / 60.0,
                    src_desc,
                    "oui" if live_deadline_mono is not None else "non",
                    target_form_sec,
                    target_form_sec / 60.0,
                    estimated_steps,
                    f" (cap sécurité={safe_cap:.0f}s)" if safe_cap is not None else "",
                )
            else:
                live_deadline_mono = None
                if tot_prog is not None and tot_prog >= len(blocks):
                    estimated_steps = tot_prog

        visited_intro_counts.clear()
        idle_since = None
        remap_attempts_on_step = 0
        pending_blocks = [b for b in blocks if not b.already_answered]
        logger.info(
            "Page analysée : %d bloc(s) question détecté(s) (%d à répondre, %d déjà répondu(s)) | sélecteurs : container=%r, question=%r, options=%r",
            len(blocks),
            len(pending_blocks),
            len(blocks) - len(pending_blocks),
            selectors.get("question_container"),
            selectors.get("question_text"),
            selectors.get("options"),
        )

        # Nettoie automatiquement une ancienne fiche qui contiendrait des consignes d'examen (jamais pertinent pour répondre)
        if state.lesson_context and (_EXAM_GUIDELINES_RE.search(state.lesson_context) or _is_exam_guidelines_page(page)):
            logger.info("Contexte de fiche ignoré/nettoyé en mode examen (évite de polluer les réponses).")
            reset_lesson_context(state, lesson_file=lesson_file)

        # Injecte la fiche de vocabulaire/leçon mémorisée en tête de contexte si disponible
        if state.lesson_context:
            lesson_prefix = (
                "Vocabulary / Lesson Sheet (PRIORITIZE exact words/phrases from this sheet when they fit [BLANK]!):\n"
                f"{state.lesson_context}"
            )
            context_text = (
                f"{lesson_prefix}\n\n{context_text}" if context_text else lesson_prefix
            )

        # Déplie/ouvre la transcription (inline ou modale), sinon transcrit localement l'<audio> via Whisper CPU
        transcript_text = extract_transcript_text(page, selectors)
        transcript_source = "Transcript"
        if not transcript_text and audio_transcriber is not None and audio_transcriber.is_available:
            audio_text = audio_transcriber.transcribe_page_audio(
                page, selectors, sniffer=audio_sniffer
            )
            if audio_text:
                transcript_text = audio_text
                transcript_source = "Audio Transcript (Whisper)"
                state.audios_transcribed += 1

        if transcript_text:
            extra_context, _ = merge_modal_questions_into_blocks(blocks, transcript_text)
            if extra_context:
                context_text = (
                    f"{context_text}\n\n{transcript_source}:\n{extra_context}"
                    if context_text
                    else f"{transcript_source}:\n{extra_context}"
                )

        # Répond séquentiellement à chaque bloc question visible sur cette page
        for block_pos, block in enumerate(pending_blocks, start=1):
            if state.stop_requested:
                return False
            if (time.monotonic() - state.session_start_mono) >= max_session_sec:
                logger.info("Durée maximale de session atteinte.")
                state.stop_requested = True
                return False

            step_index += 1
            section_step_index += 1
            image_base64 = capture_question_image_base64(
                block.container, selectors, block_index=block.index, total_blocks=len(blocks)
            )
            if image_base64 is None:
                image_base64 = capture_question_image_base64(
                    page,
                    selectors,
                    auto_detect_page=page,
                    block_index=block.index,
                    total_blocks=len(blocks),
                )
            if image_base64:
                state.images_analyzed += 1

            elapsed_form = time.monotonic() - form_start
            remaining_form = max(0.0, target_form_sec - elapsed_form)
            remaining_blocks_on_page = len(pending_blocks) - block_pos + 1
            remaining_est_steps = max(remaining_blocks_on_page, estimated_steps - section_step_index + 1)
            base_step_wait = remaining_form / remaining_est_steps
            step_wait = max(1.0, base_step_wait * random.uniform(0.8, 1.2))
            step_wait = min(step_wait, remaining_form, 45.0)

            try:
                if block.kind == "fill_blank":
                    logger.info(
                        "Question %d [CHAMP LIBRE] (trou %d/%d) | Phrase : %.110s | Indice : %r | Image : %s | Pacing calculé : %.1fs",
                        step_index,
                        block.index,
                        len(blocks),
                        block.question_text.replace("\n", " "),
                        block.hint or "-",
                        "oui" if image_base64 else "non",
                        step_wait,
                    )
                    logger.info("Question %d [CHAMP LIBRE] | Envoi requête au LLM local (%s)...", step_index, llm.active_base_url)
                    llm_start = time.monotonic()
                    fb_res = llm.fill_blank_json(
                        context_text, block.question_text, hint=block.hint, image_base64=image_base64
                    )
                    consecutive_llm_errors = 0
                    answer_str = fb_res["answer"]
                    reason_txt = fb_res.get("reason") or ""
                    llm_elapsed = time.monotonic() - llm_start

                    logger.info(
                        "Question %d [CHAMP LIBRE] | Réponse LLM -> %r en %.2fs%s",
                        step_index,
                        answer_str,
                        llm_elapsed,
                        f" | Raison : {reason_txt[:140]}" if reason_txt else "",
                    )

                    if dry_run:
                        logger.info(
                            "[DRY-RUN] Simulation champ libre réussie (%d trou(s) détecté(s), réponse #1=%r, pacing prévu=%.1fs). Aucune saisie effectuée.",
                            len(blocks),
                            answer_str,
                            step_wait,
                        )
                        state.stop_requested = True
                        return False

                    wait_left = max(0.0, step_wait - llm_elapsed)
                    if wait_left > 0:
                        logger.info("Question %d | Attente pacing : %.1fs (avec keepalive)...", step_index, wait_left)
                        paced_sleep(page, wait_left, keepalive_sec, state, max_session_sec)
                    if state.stop_requested:
                        return False

                    if fill_blank_and_verify(page, block, answer_str, step_index):
                        state.questions_answered += 1
                        state.fill_blanks_answered += 1
                    paced_sleep(page, random.uniform(jitter_min, jitter_max), keepalive_sec, state, max_session_sec)
                    continue

                if block.kind == "select":
                    num_options = len(block.option_texts)
                    logger.info(
                        "Question %d [SELECT] (trou %d/%d) | Phrase : %.95s | Choix (%d) : %s | Pacing calculé : %.1fs",
                        step_index,
                        block.index,
                        len(blocks),
                        block.question_text.replace("\n", " "),
                        num_options,
                        block.option_texts,
                        step_wait,
                    )
                    llm_start = time.monotonic()
                    decision = llm.choose_answer_json(
                        context_text, block.question_text, block.option_texts, image_base64=image_base64
                    )
                    consecutive_llm_errors = 0
                    choice_idx = max(0, min(int(decision["choice_index"]), num_options - 1))
                    reason_txt = decision.get("reason") or ""
                    llm_elapsed = time.monotonic() - llm_start

                    logger.info(
                        "Question %d [SELECT] | Choix LLM -> #%d (%r) en %.2fs%s",
                        step_index,
                        choice_idx,
                        block.option_texts[choice_idx],
                        llm_elapsed,
                        f" | Raison : {reason_txt[:140]}" if reason_txt else "",
                    )
                    if dry_run:
                        logger.info(
                            "[DRY-RUN] Simulation menu déroulant réussie (%d menu(s), choix #1=%r). Aucune sélection effectuée.",
                            len(blocks),
                            block.option_texts[choice_idx],
                        )
                        state.stop_requested = True
                        return False

                    wait_left = max(0.0, step_wait - llm_elapsed)
                    if wait_left > 0:
                        paced_sleep(page, wait_left, keepalive_sec, state, max_session_sec)
                    if state.stop_requested:
                        return False

                    if select_option_and_verify(page, block, choice_idx, step_index):
                        state.questions_answered += 1
                        state.dropdowns_answered += 1
                    paced_sleep(page, random.uniform(jitter_min, jitter_max), keepalive_sec, state, max_session_sec)
                    continue

                if block.kind == "multi_select":
                    num_options = len(block.option_elements)
                    effective_options = block.option_texts[:num_options]
                    logger.info(
                        "Question %d [MULTI-CHOIX] (bloc %d/%d) | Texte : %.90s | Options (%d) : %s | Pacing calculé : %.1fs",
                        step_index,
                        block.index,
                        len(blocks),
                        block.question_text.replace("\n", " "),
                        num_options,
                        effective_options,
                        step_wait,
                    )
                    llm_start = time.monotonic()
                    decision = llm.choose_multi_answers_json(
                        context_text, block.question_text, effective_options, image_base64=image_base64
                    )
                    consecutive_llm_errors = 0
                    chosen_indices = [
                        i for i in decision["choice_indices"] if 0 <= int(i) < num_options
                    ]
                    reason_txt = decision.get("reason") or ""
                    llm_elapsed = time.monotonic() - llm_start
                    chosen_labels = [effective_options[i] for i in chosen_indices]
                    logger.info(
                        "Question %d [MULTI-CHOIX] | Choix LLM -> %s (%s) en %.2fs%s",
                        step_index,
                        chosen_indices,
                        chosen_labels,
                        llm_elapsed,
                        f" | Raison : {reason_txt[:140]}" if reason_txt else "",
                    )
                    if dry_run:
                        logger.info(
                            "[DRY-RUN] Simulation multi-choix réussie (indices=%s). Aucun clic effectué.",
                            chosen_indices,
                        )
                        state.stop_requested = True
                        return False

                    wait_left = max(0.0, step_wait - llm_elapsed)
                    if wait_left > 0:
                        paced_sleep(page, wait_left, keepalive_sec, state, max_session_sec)
                    if state.stop_requested:
                        return False

                    for ci in chosen_indices:
                        click_option_and_verify(page, block, ci, step_index)
                        paced_sleep(page, random.uniform(0.3, 0.7), keepalive_sec, state, max_session_sec)
                    state.questions_answered += 1
                    state.multi_select_answered += 1
                    continue

                logger.info(
                    "Question %d (bloc %d/%d) | Texte : %.90s | Options (%d) : %s | Image : %s | Pacing calculé : %.1fs",
                    step_index,
                    block.index,
                    len(blocks),
                    block.question_text.replace("\n", " "),
                    len(block.option_texts),
                    block.option_texts,
                    "oui" if image_base64 else "non",
                    step_wait,
                )

                num_options = len(block.option_elements)
                effective_options = block.option_texts[:num_options]
                logger.info("Question %d | Envoi requête au LLM local (%s, %d choix : 0..%d)...", step_index, llm.active_base_url, num_options, num_options - 1)
                llm_start = time.monotonic()
                decision = llm.choose_answer_json(
                    context_text, block.question_text, effective_options, image_base64=image_base64
                )
                consecutive_llm_errors = 0
                choice_idx = max(0, min(int(decision["choice_index"]), num_options - 1))
                reason_txt = decision.get("reason") or ""
                llm_elapsed = time.monotonic() - llm_start

                logger.info(
                    "Question %d | Choix LLM -> choice_index=%d (%r) en %.2fs%s",
                    step_index,
                    choice_idx,
                    block.option_texts[choice_idx],
                    llm_elapsed,
                    f" | Raison : {reason_txt[:140]}" if reason_txt else "",
                )

                if dry_run:
                    logger.info(
                        "[DRY-RUN] Simulation réussie (%d bloc(s) détecté(s) sur la page, choix Q1=%d %r, pacing prévu=%.1fs). Aucun clic effectué.",
                        len(blocks),
                        choice_idx,
                        block.option_texts[choice_idx],
                        step_wait,
                    )
                    state.stop_requested = True
                    return False

                wait_left = max(0.0, step_wait - llm_elapsed)
                if wait_left > 0:
                    logger.info("Question %d | Attente pacing : %.1fs (avec keepalive)...", step_index, wait_left)
                    paced_sleep(page, wait_left, keepalive_sec, state, max_session_sec)
                if state.stop_requested:
                    return False

                logger.info(
                    "Question %d | Clic sur option #%d (%r).",
                    step_index,
                    choice_idx,
                    block.option_texts[choice_idx],
                )
                if click_option_and_verify(page, block, choice_idx, step_index):
                    state.questions_answered += 1
                paced_sleep(
                    page,
                    random.uniform(jitter_min, jitter_max),
                    keepalive_sec,
                    state,
                    max_session_sec,
                )
            except LLMClientError as exc:
                consecutive_llm_errors += 1
                logger.error(
                    "Question %d | Erreur LLM (%d/3 consécutives) : %s",
                    step_index,
                    consecutive_llm_errors,
                    exc,
                )
                if consecutive_llm_errors >= 3:
                    raise
                continue

        # Filet de sécurité avant Suivant/Valider : vérifie qu'aucun bloc de la page n'est resté sans réponse
        paced_sleep(page, 0.4, keepalive_sec, state, max_session_sec)
        _, verify_blocks = extract_question_blocks(page, selectors)
        still_unanswered = [b for b in verify_blocks if not b.already_answered]
        if still_unanswered and unanswered_retry_passes < 2 and not state.stop_requested:
            unanswered_retry_passes += 1
            logger.warning(
                "Contrôle pré-validation : %d/%d bloc(s) encore sans réponse sélectionnée -> passe de rattrapage %d/2 avant de cliquer Suivant/Valider.",
                len(still_unanswered),
                len(verify_blocks),
                unanswered_retry_passes,
            )
            continue

        unanswered_retry_passes = 0

        # Une fois tous les blocs de la page vérifiés cochés, cherche le bouton Suivant ou Soumettre
        next_btn = _first_visible_locator(page, selectors.get("next_button"))
        submit_btn = _first_visible_locator(page, selectors.get("submit_button"))
        logger.info(
            "Fin de page (%d bloc(s) traités) | next_button=%s | submit_button=%s",
            len(blocks),
            "trouvé" if next_btn is not None else "absent",
            "trouvé" if submit_btn is not None else "absent",
        )

        if next_btn is None and submit_btn is None and auto_mode and selectors_path is not None:
            if is_result_screen_visible(page, selectors):
                if step_index > 0:
                    if not _wait_remaining_form_time(
                        page,
                        form_start,
                        target_form_sec,
                        keepalive_sec,
                        state,
                        max_session_sec,
                        "avant passage au QCM suivant",
                        live_deadline_mono=live_deadline_mono,
                        safety_margin_sec=safety_margin_sec,
                    ):
                        return False
                    if not _wait_post_validation_settle(
                        page, pacing_cfg, keepalive_sec, state, max_session_sec, "écran de résultat"
                    ):
                        return False
                logger.info("Écran de résultat détecté ('%s') : formulaire validé.", page.url)
                return True
            logger.info("[AUTO-MAP] Aucun bouton Suivant/Soumettre trouvé : re-mapping des boutons...")
            try:
                updated = auto_map_page(
                    page=page,
                    llm=llm,
                    selectors_path=selectors_path,
                    existing_selectors=selectors,
                    dump_path=dump_path,
                )
                selectors.update(updated)
                next_btn = _first_visible_locator(page, selectors.get("next_button"))
                submit_btn = _first_visible_locator(page, selectors.get("submit_button"))
            except Exception as exc:
                logger.warning("[AUTO-MAP] Échec découverte bouton : %s", exc)

        if next_btn is not None:
            prev_sig = _page_blocks_signature(blocks)
            if audio_sniffer is not None:
                audio_sniffer.clear(page)
            next_btn.scroll_into_view_if_needed()
            next_btn.click()
            wait_for_next_page_dom_ready(page, selectors, prev_sig, timeout_sec=8.0)
            paced_sleep(page, random.uniform(0.4, 0.9), keepalive_sec, state, max_session_sec)
        elif submit_btn is not None:
            # Avant soumission finale, attend le temps imparti restant (borné par le chrono temps réel s'il existe)
            if not _wait_remaining_form_time(
                page,
                form_start,
                target_form_sec,
                keepalive_sec,
                state,
                max_session_sec,
                "avant soumission",
                live_deadline_mono=live_deadline_mono,
                safety_margin_sec=safety_margin_sec,
            ):
                return False

            pre_submit_url = (page.url or "").split("#")[0]
            if audio_sniffer is not None:
                audio_sniffer.clear(page)
            submit_btn.scroll_into_view_if_needed()
            submit_btn.click()

            # Attend brièvement et valide un éventuel dialogue de confirmation ("Confirmer" / "Valider mes réponses")
            paced_sleep(page, 1.8, keepalive_sec, state, max_session_sec)
            if state.stop_requested:
                return False
            if _confirm_submit_modal_if_present(page):
                paced_sleep(page, 1.5, keepalive_sec, state, max_session_sec)
                if state.stop_requested:
                    return False

            # Certains exercices redirigent directement vers la liste /user-plannings/... une fois validés
            post_submit_url = (page.url or "").split("#")[0]
            if not _NON_LESSON_URL_RE.search(pre_submit_url) and _NON_LESSON_URL_RE.search(post_submit_url):
                _remember_planning_url(page, state)
                if not _wait_post_validation_settle(
                    page, pacing_cfg, keepalive_sec, state, max_session_sec, "retour automatique vers le planning"
                ):
                    return False
                logger.info("Soumission validée avec retour automatique vers '%s'.", post_submit_url)
                return True

            if is_result_screen_visible(page, selectors):
                if step_index > 0:
                    if not _wait_remaining_form_time(
                        page,
                        form_start,
                        target_form_sec,
                        keepalive_sec,
                        state,
                        max_session_sec,
                        "avant passage au QCM suivant",
                        live_deadline_mono=live_deadline_mono,
                        safety_margin_sec=safety_margin_sec,
                    ):
                        return False
                if not _wait_post_validation_settle(
                    page, pacing_cfg, keepalive_sec, state, max_session_sec, "soumission validée"
                ):
                    return False
                logger.info("Écran de résultat confirmé ('%s').", selectors.get("result_screen"))
                return True

            # Si de nouveaux blocs questions non répondus apparaissent, c'était une validation d'étape (multi-pages)
            _, next_page_blocks = extract_question_blocks(page, selectors)
            if any(not b.already_answered for b in next_page_blocks):
                logger.info(
                    "Nouvelle page de questions chargée (%d bloc(s)) : poursuite du même formulaire.",
                    len(next_page_blocks),
                )
                continue

            # Sinon, attend explicitement le sélecteur de fin/résultat
            result_sel = selectors.get("result_screen")
            if result_sel:
                try:
                    page.locator(result_sel).first.wait_for(
                        state="visible", timeout=result_timeout_ms
                    )
                    if not _wait_post_validation_settle(
                        page, pacing_cfg, keepalive_sec, state, max_session_sec, "confirmation résultat"
                    ):
                        return False
                    logger.info("Écran de résultat confirmé ('%s').", result_sel)
                    return True
                except Exception:
                    logger.warning(
                        "Sélecteur de résultat '%s' non détecté après %dms.",
                        result_sel,
                        result_timeout_ms,
                    )

            if auto_mode and selectors_path is not None:
                if detect_result_screen_with_llm(page, llm, selectors_path, selectors):
                    if not _wait_post_validation_settle(
                        page, pacing_cfg, keepalive_sec, state, max_session_sec, "confirmation résultat LLM"
                    ):
                        return False
                    logger.info("[AUTO-MAP] Écran de résultat confirmé par le LLM local.")
                    return True

            # Si aucune question non répondue ne reste et qu'un bouton de retour au parcours/liste est apparu, l'exercice est terminé
            ret_btn, _, ret_txt = _find_return_to_list_button(page)
            if ret_btn is not None and not any(not b.already_answered for b in next_page_blocks):
                if not _wait_post_validation_settle(
                    page, pacing_cfg, keepalive_sec, state, max_session_sec, f"fin d'exercice ({ret_txt})"
                ):
                    return False
                logger.info("Fin d'exercice détectée (bouton %r visible après soumission).", ret_txt)
                return True

            logger.warning("Écran de résultat non confirmé : compteur non incrémenté.")
            return False
        else:
            logger.warning(
                "Ni 'next_button' ni 'submit_button' visible sur cette étape. Nouvelle vérification..."
            )
            paced_sleep(page, 2.0, keepalive_sec, state, max_session_sec)

    return False


def validate_setup(
    config_path: Path, selectors_path: Path, profile_name: str | None = None
) -> None:
    """Vérifie la validité de config.json, selectors.json, des profils de pacing et des dépendances."""
    config = load_json_file(config_path)
    selectors = load_json_file(selectors_path)

    for section in ("cdp_url", "llm", "pacing", "session", "inspect"):
        if section not in config:
            raise ValueError(f"Clé manquante dans {config_path.name} : '{section}'")

    pacing = config["pacing"]
    profiles = pacing.get("profiles")
    if isinstance(profiles, dict) and profiles:
        for pname, pcfg in profiles.items():
            if float(pcfg["min_duration_sec"]) <= 0 or float(pcfg["max_duration_sec"]) < float(
                pcfg["min_duration_sec"]
            ):
                raise ValueError(
                    f"pacing.profiles.{pname}.min_duration_sec / max_duration_sec invalides."
                )
        resolve_pacing_profile(config, profile_name)
    else:
        if float(pacing["min_duration_sec"]) <= 0 or float(pacing["max_duration_sec"]) < float(
            pacing["min_duration_sec"]
        ):
            raise ValueError("pacing.min_duration_sec / max_duration_sec invalides.")

    required_selectors = (
        "question_container",
        "question_text",
        "options",
        "next_button",
        "submit_button",
        "result_screen",
        "audio_tag",
    )
    missing = [key for key in required_selectors if key not in selectors]
    if missing:
        raise ValueError(f"Clés manquantes dans {selectors_path.name} : {', '.join(missing)}")

    # Vérifie que le client LLM s'instancie sans erreur
    llm_cfg = config["llm"]
    llm_test = LocalLLMClient(
        base_url=llm_cfg["base_url"],
        fallback_urls=llm_cfg.get("fallback_urls", []),
        api_key=llm_cfg.get("api_key", "lm-studio"),
        model=llm_cfg.get("model"),
        temperature=float(llm_cfg.get("temperature", 0.0)),
        max_tokens=int(llm_cfg.get("max_tokens", 128)),
        disable_reasoning=bool(llm_cfg.get("disable_reasoning", True)),
        timeout_sec=float(llm_cfg.get("timeout_sec", 60)),
        max_retries=int(llm_cfg.get("max_retries", 3)),
    )
    llm_test.close()


def parse_session_duration_min(raw: str) -> float:
    """Parse un temps de travail CLI ('45', '90m', '2h', '1.5h', '1h30', '1h30m', '1:30') en minutes."""
    s = (raw or "").strip().lower().replace(",", ".")
    if not s:
        raise ValueError("Durée de session vide.")
    # Nombre simple -> minutes (ex. '45' ou '90.5')
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        val = float(s)
        if val <= 0:
            raise ValueError(f"Durée de session invalide : {raw!r}")
        return val
    # Format '1h30' / '2h' / '1.5h' / '1h30m'
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*h(?:eures?|rs?)?\s*(?:(\d+(?:\.\d+)?)\s*(?:m|mn|min|mins|minutes?)?)?", s)
    if m:
        hours = float(m.group(1))
        mins = float(m.group(2)) if m.group(2) else 0.0
        total = hours * 60.0 + mins
        if total <= 0:
            raise ValueError(f"Durée de session invalide : {raw!r}")
        return total
    # Format '90m' / '45min' / '45 minutes'
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:m|mn|min|mins|minutes?)", s)
    if m:
        val = float(m.group(1))
        if val <= 0:
            raise ValueError(f"Durée de session invalide : {raw!r}")
        return val
    # Format '1:30' (heures:minutes)
    m = re.fullmatch(r"(\d{1,2})\s*:\s*(\d{2})", s)
    if m:
        total = int(m.group(1)) * 60.0 + int(m.group(2))
        if total <= 0:
            raise ValueError(f"Durée de session invalide : {raw!r}")
        return total
    raise ValueError(
        f"Format de durée non reconnu : {raw!r} (exemples valides : '45', '90m', '2h', '1h30', '1.5h')."
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Runner E2E Playwright (CDP) + LLM local (LM Studio) pour formulaires QCM."
    )
    parser.add_argument("--config", type=Path, default=Path("config.json"), help="Chemin vers config.json")
    parser.add_argument(
        "--selectors", type=Path, default=Path("selectors.json"), help="Chemin vers selectors.json"
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Capture le DOM simplifié et les requêtes XHR/Fetch de l'onglet actif dans un fichier JSON.",
    )
    parser.add_argument(
        "--inspect-out",
        type=Path,
        default=None,
        help="Fichier de sortie pour --inspect (défaut : config.json -> inspect.output_file).",
    )
    parser.add_argument(
        "--inspect-duration",
        type=int,
        default=None,
        help="Durée d'écoute XHR/Fetch en secondes pour --inspect.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "lmstudio", "orchestrator"),
        default="auto",
        help="Backend LLM local : 'auto' (réutilise Orchestrator :1235 si actif, sinon LM Studio :1234), 'lmstudio', ou 'orchestrator' (démarre llama-server MTP).",
    )
    parser.add_argument(
        "--vision",
        action="store_true",
        help="Active mmproj (vision) lors du démarrage du moteur llama-server d'Orchestrator.",
    )
    parser.add_argument(
        "--stop-engine-on-exit",
        action="store_true",
        help="Arrête le moteur llama-server démarré par Orchestrator à la fin de la session.",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Affiche les statistiques cumulées (progress.json) et quitte sans lancer Chrome ni le LLM.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Identifiant du modèle LLM local à utiliser (override config.json -> llm.model).",
    )
    parser.add_argument(
        "--url-contains",
        type=str,
        default=None,
        help="Filtre l'onglet actif contenant cette sous-chaîne d'URL.",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Mode autonome : mappe automatiquement selectors.json via le LLM local si la page ne matche pas, puis exécute le QCM.",
    )
    parser.add_argument(
        "--remap",
        action="store_true",
        help="Force le re-mapping automatique de selectors.json au démarrage (active aussi --auto).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Profil de pacing de repli depuis config.json (ex. 'long' : 345-525s, 'short' : 80-165s).",
    )
    parser.add_argument(
        "--no-adaptive-pacing",
        action="store_true",
        help="Désactive l'adaptation automatique du pacing au temps imparti affiché sur la page.",
    )
    parser.add_argument(
        "--redo",
        "--relancer",
        dest="redo",
        action="store_true",
        help="Refait aussi les exercices déjà terminés (via 'Relancer' / 'Refaire') dans l'ordre sans jamais boucler sur le même.",
    )
    parser.add_argument(
        "--max-session-min",
        type=float,
        default=None,
        help="Override de la durée maximale de session en minutes (ex. 45, 90, 120).",
    )
    parser.add_argument(
        "--duration",
        "--temps",
        dest="duration",
        type=str,
        default=None,
        help="Temps de travail lisible (ex. '45m', '90', '2h', '1h30', '1.5h'). Prioritaire sur --max-session-min.",
    )
    parser.add_argument(
        "--max-forms",
        type=int,
        default=None,
        help="Nombre maximal optionnel de formulaires pour cette session.",
    )
    parser.add_argument(
        "--capture-lesson",
        action="store_true",
        help="Capture la fiche de vocabulaire/leçon affichée dans l'onglet actif dans lesson_context.txt puis quitte.",
    )
    parser.add_argument(
        "--lesson-file",
        type=Path,
        default=Path("lesson_context.txt"),
        help="Fichier texte contenant la fiche de vocabulaire/leçon mémorisée (défaut : lesson_context.txt).",
    )
    parser.add_argument(
        "--reset-context",
        action="store_true",
        help="Réinitialise/efface le contexte de fiche (lesson_context.txt) avant de démarrer.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Lit une étape et interroge le LLM sans cliquer dans la page.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Vérifie la configuration, les sélecteurs et les imports sans se connecter à Chrome.",
    )
    parser.add_argument("--verbose", action="store_true", help="Active les logs DEBUG.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    log_handlers: list[logging.Handler] = [logging.StreamHandler()]
    try:
        log_handlers.append(logging.FileHandler("runner.log", encoding="utf-8"))
    except Exception:
        pass
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=log_handlers,
        force=True,
    )

    try:
        validate_setup(args.config, args.selectors, profile_name=args.profile)
    except Exception as exc:
        logger.error("Erreur de configuration : %s", exc)
        return 1

    if args.stats:
        cfg_stats = load_json_file(args.config)
        p_file = Path(cfg_stats.get("session", {}).get("progress_file", "progress.json"))
        print_progress_stats(p_file)
        return 0

    if args.check:
        cfg_checked = load_json_file(args.config)
        active_prof, prof_cfg = resolve_pacing_profile(cfg_checked, args.profile)
        resolved_min = (
            parse_session_duration_min(args.duration)
            if args.duration
            else (
                args.max_session_min
                if args.max_session_min is not None
                else float(cfg_checked.get("session", {}).get("max_session_min", 120))
            )
        )
        logger.info(
            "[OK] Configuration (%s), profil '%s' (%.0fs–%.0fs), temps de travail=%.1f min, sélecteurs (%s), Playwright et LocalLLMClient valides.",
            args.config,
            active_prof,
            float(prof_cfg["min_duration_sec"]),
            float(prof_cfg["max_duration_sec"]),
            resolved_min,
            args.selectors,
        )
        return 0

    config = load_json_file(args.config)
    selectors = load_json_file(args.selectors)
    cdp_url: str = config["cdp_url"]

    with sync_playwright() as p:
        logger.info("Connexion CDP à %s ...", cdp_url)
        try:
            browser = p.chromium.connect_over_cdp(cdp_url)
        except Exception as exc:
            logger.error(
                "Impossible de s'attacher à Chrome sur %s : %s\n"
                "Lancez d'abord .\\start_chrome.ps1.",
                cdp_url,
                exc,
            )
            return 1

        try:
            context, page = select_active_page(browser, url_contains=args.url_contains)
            logger.info("Onglet actif sélectionné : %s", page.url)

            if args.inspect:
                inspect_cfg = config.get("inspect", {})
                out_file = args.inspect_out or Path(inspect_cfg.get("output_file", "inspect_dump.json"))
                capture_sec = (
                    args.inspect_duration
                    if args.inspect_duration is not None
                    else int(inspect_cfg.get("xhr_capture_sec", 15))
                )
                max_body_chars = int(inspect_cfg.get("max_body_chars", 2000))
                run_inspect_mode(
                    page=page,
                    output_path=out_file,
                    capture_sec=capture_sec,
                    max_body_chars=max_body_chars,
                )
                return 0

            if args.capture_lesson:
                txt = capture_lesson_sheet(page, lesson_file=args.lesson_file)
                if not txt:
                    logger.warning("Aucun contenu de fiche capturé sur '%s'.", page.url)
                    return 1
                logger.info(
                    "[OK] Fiche capturée (%d caractères) dans %s. Lancez maintenant le runner sur l'exercice !",
                    len(txt),
                    args.lesson_file.resolve(),
                )
                return 0

            # Garde document.visibilityState à 'visible' et installe les hooks audio JS/WebAudio (mode examen)
            install_visibility_keep_visible(context, page)
            install_audio_hooks(context, page)

            audio_cfg = config.get("audio") or {}
            audio_transcriber = LocalAudioTranscriber(
                enabled=bool(audio_cfg.get("enabled", True)),
                whisper_cli_path=audio_cfg.get("whisper_cli_path"),
                whisper_model_path=audio_cfg.get("whisper_model_path"),
                ffmpeg_path=audio_cfg.get("ffmpeg_path"),
                language=str(audio_cfg.get("language") or "en"),
                threads=int(audio_cfg.get("threads", 6)),
                timeout_sec=float(audio_cfg.get("timeout_sec", 90)),
            )
            audio_sniffer = AudioNetworkSniffer()
            if audio_transcriber.is_available:
                audio_sniffer.attach(page)
            logger.info("Transcription audio locale (fallback sans transcript) : %s.", audio_transcriber.status_summary())

            llm_cfg = config["llm"]
            orch_cfg = config.get("orchestrator") or {}
            orch_dir = Path(orch_cfg.get("project_dir") or DEFAULT_ORCHESTRATOR_DIR)
            orch_url = str(orch_cfg.get("api_url") or "http://127.0.0.1:1235/v1")
            managed_llama: Any | None = None

            primary_url = llm_cfg["base_url"]
            fallback_urls = list(llm_cfg.get("fallback_urls", []))

            if args.backend == "orchestrator":
                use_vision = bool(args.vision or orch_cfg.get("vision", False))
                ctx_len = int(orch_cfg.get("context_length", 16384))
                gguf_override = str(orch_cfg.get("gguf_override") or "")
                primary_url, managed_llama = ensure_orchestrator_engine(
                    orch_dir,
                    api_url=orch_url,
                    gguf_override=gguf_override,
                    context_length=ctx_len,
                    vision=use_vision,
                )
                fallback_urls = []
            elif args.backend == "lmstudio":
                primary_url = llm_cfg["base_url"]
                fallback_urls = []
            else:
                # Mode 'auto' : si Orchestrator (:1235) est déjà actif, le prioriser sans rien recharger
                st_orch = get_orchestrator_status(orch_dir, api_url=orch_url)
                if st_orch.get("llama_server_up"):
                    primary_url = orch_url
                    fallback_urls = [llm_cfg["base_url"]]

            llm = LocalLLMClient(
                base_url=primary_url,
                fallback_urls=fallback_urls,
                api_key=llm_cfg.get("api_key", "lm-studio"),
                model=args.model or llm_cfg.get("model"),
                temperature=float(llm_cfg.get("temperature", 0.0)),
                max_tokens=int(llm_cfg.get("max_tokens", 600)),
                disable_reasoning=bool(llm_cfg.get("disable_reasoning", True)),
                timeout_sec=float(llm_cfg.get("timeout_sec", 90)),
                max_retries=int(llm_cfg.get("max_retries", 3)),
            )
            detected_model = llm.detect_model()
            logger.info(
                "Client LLM prêt (backend : %s sur %s | modèle : %s).",
                llm.backend,
                llm.active_base_url,
                detected_model,
            )

            auto_mode = bool(args.auto or args.remap)
            inspect_cfg = config.get("inspect", {})
            dump_path = Path(inspect_cfg.get("output_file", "inspect_dump.json"))

            if args.remap or (
                auto_mode
                and extract_question_payload(page, selectors) is None
                and not is_result_screen_visible(page, selectors)
            ):
                selectors = auto_map_page(
                    page=page,
                    llm=llm,
                    selectors_path=args.selectors,
                    existing_selectors=selectors,
                    dump_path=dump_path,
                )

            session_cfg = config["session"]
            if args.duration:
                max_session_min = parse_session_duration_min(args.duration)
            elif args.max_session_min is not None:
                max_session_min = float(args.max_session_min)
            else:
                max_session_min = float(session_cfg.get("max_session_min", 120))
            max_session_sec = max(1.0, max_session_min * 60.0)
            progress_path = Path(session_cfg.get("progress_file", "progress.json"))

            progress_data = load_progress(progress_path)
            initial_lesson = ""
            if args.reset_context:
                if args.lesson_file.exists():
                    try:
                        args.lesson_file.unlink()
                    except Exception:
                        pass
                logger.info("Contexte réinitialisé (--reset-context : %s effacé).", args.lesson_file.name)
            elif args.lesson_file.exists():
                try:
                    initial_lesson = args.lesson_file.read_text(encoding="utf-8").strip()
                    if initial_lesson:
                        logger.info(
                            "Fiche de vocabulaire chargée depuis %s (%d caractères).",
                            args.lesson_file.name,
                            len(initial_lesson),
                        )
                except Exception as exc:
                    logger.warning("Lecture %s ignorée : %s", args.lesson_file, exc)

            state = SessionState(
                session_start_mono=time.monotonic(),
                prior_total_duration_sec=float(progress_data.get("total_duration_sec", 0.0)),
                prior_total_forms=int(progress_data.get("total_forms_completed", 0)),
                lesson_context=initial_lesson,
                planning_url=str(progress_data.get("last_planning_url") or ""),
                last_hub_url=str(progress_data.get("last_hub_url") or progress_data.get("last_planning_url") or ""),
                redo_completed=bool(args.redo),
            )
            if state.redo_completed:
                logger.info("Mode Relancer (--redo) activé : les exercices déjà faits seront refaits dans l'ordre (1 fois chacun max).")
            _remember_planning_url(page, state)

            active_profile, active_pacing = resolve_pacing_profile(config, args.profile)
            session_record: dict[str, Any] = {
                "started_at": datetime.now(timezone.utc).isoformat(),
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "profile": active_profile,
                "backend": llm.backend,
                "model": detected_model,
                "max_session_min": max_session_min,
                "duration_sec": 0.0,
                "forms_completed": 0,
                "questions_answered": 0,
            }
            progress_data["sessions"].append(session_record)

            def _handle_sigint(_signum: int, _frame: Any) -> None:
                if not state.stop_requested:
                    logger.warning("Ctrl+C détecté : arrêt propre en cours et sauvegarde de progress.json...")
                    state.stop_requested = True
                else:
                    raise KeyboardInterrupt

            previous_sigint = signal.signal(signal.SIGINT, _handle_sigint)

            try:
                logger.info(
                    "Démarrage de la session [profil: %s (%.0fs–%.0fs)] (limite : %.1f min | cumul précédent : %.1f min).",
                    active_profile,
                    float(active_pacing["min_duration_sec"]),
                    float(active_pacing["max_duration_sec"]),
                    max_session_min,
                    state.prior_total_duration_sec / 60.0,
                )

                while not state.stop_requested:
                    elapsed_session = time.monotonic() - state.session_start_mono
                    if elapsed_session >= max_session_sec:
                        logger.info("Durée cible de session (%.1f min) atteinte. Arrêt propre.", max_session_min)
                        break

                    if args.max_forms is not None and state.forms_completed >= args.max_forms:
                        logger.info("Nombre maximal de formulaires (%d) atteint.", args.max_forms)
                        break

                    completed = run_single_form(
                        page=page,
                        llm=llm,
                        config=config,
                        selectors=selectors,
                        state=state,
                        max_session_sec=max_session_sec,
                        dry_run=args.dry_run,
                        profile_name=active_profile,
                        auto_mode=auto_mode,
                        selectors_path=args.selectors,
                        dump_path=dump_path,
                        lesson_file=args.lesson_file,
                        audio_transcriber=audio_transcriber,
                        audio_sniffer=audio_sniffer,
                        adaptive_pacing=not bool(args.no_adaptive_pacing),
                    )

                    if completed:
                        state.forms_completed += 1
                        if state.current_task_key:
                            state.completed_task_keys.add(state.current_task_key)
                            state.current_task_key = ""
                        state.next_activity_allotted_sec = None
                        audio_sniffer.clear(page)
                        # Réinitialise le contexte de fiche une fois l'exercice validé pour ne pas polluer le suivant
                        reset_lesson_context(state, lesson_file=args.lesson_file)
                        logger.info(
                            "Formulaire validé ! Compteur session : %d | Total cumulé : %d",
                            state.forms_completed,
                            state.prior_total_forms + state.forms_completed,
                        )
                        save_progress(
                            progress_path,
                            progress_data,
                            session_record,
                            time.monotonic() - state.session_start_mono,
                            state,
                        )

                        # Enchaîne automatiquement sur le QCM suivant (clique 'Suivant', 'Continuer', 'Démarrer', etc.)
                        if not state.stop_requested:
                            advanced = advance_to_next_form(
                                page=page,
                                llm=llm,
                                selectors=selectors,
                                state=state,
                                keepalive_sec=float(config["pacing"].get("keepalive_interval_sec", 20)),
                                max_session_sec=max_session_sec,
                                auto_mode=auto_mode,
                                lesson_file=args.lesson_file,
                                pacing_cfg=active_pacing,
                            )
                            if not advanced and not state.stop_requested:
                                logger.info(
                                    "Aucun QCM suivant lancé automatiquement. "
                                    "Ouvrez le formulaire suivant ou appuyez sur Ctrl+C pour quitter."
                                )
                                paced_sleep(
                                    page,
                                    5.0,
                                    float(config["pacing"].get("keepalive_interval_sec", 20)),
                                    state,
                                    max_session_sec,
                                )
                    else:
                        if not state.stop_requested:
                            logger.warning(
                                "Formulaire non confirmé (écran de résultat absent) — compteur non incrémenté."
                            )
                            paced_sleep(
                                page,
                                3.0,
                                float(config["pacing"].get("keepalive_interval_sec", 20)),
                                state,
                                max_session_sec,
                            )

            except KeyboardInterrupt:
                logger.warning("Interruption clavier forcée.")
            except LLMClientError as exc:
                logger.error("Erreur LLM : %s", exc)
                return 1
            finally:
                signal.signal(signal.SIGINT, previous_sigint)
                llm.close()
                if managed_llama is not None and (
                    args.stop_engine_on_exit or bool(orch_cfg.get("stop_engine_on_exit", False))
                ):
                    try:
                        managed_llama.arreter()
                        logger.info("[ORCHESTRATOR] Moteur llama-server arrêté proprement en fin de session.")
                    except Exception:
                        pass
                final_elapsed = time.monotonic() - state.session_start_mono
                save_progress(progress_path, progress_data, session_record, final_elapsed, state)
                logger.info(
                    "Session terminée — durée : %.1f min | formulaires validés : %d | questions : %d "
                    "(champs libres=%d, selects=%d, multi=%d, images=%d, audios=%d) | cumul total (%s) : %.1f min.",
                    final_elapsed / 60.0,
                    state.forms_completed,
                    state.questions_answered,
                    state.fill_blanks_answered,
                    state.dropdowns_answered,
                    state.multi_select_answered,
                    state.images_analyzed,
                    state.audios_transcribed,
                    progress_path.name,
                    progress_data["total_duration_sec"] / 60.0,
                )
        finally:
            # Déconnexion propre CDP (ne ferme pas l'instance Chrome lancée par start_chrome.ps1)
            browser.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
