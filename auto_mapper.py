"""Auto-découverte autonome des sélecteurs CSS d'une page QCM via DOM + LLM local.

Privilégie les sélecteurs stables (attributs id/data-testid/ARIA, input[type='radio'] + label,
button:has-text('...')) et évite les classes utilitaires Tailwind génériques.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from playwright.sync_api import Page

from llm_client import LocalLLMClient

logger = logging.getLogger("qcm_runner.auto_mapper")

# Placeholders historiques à ne jamais conserver s'ils ne matchent rien sur la page
_LEGACY_PLACEHOLDERS = {
    ".reading-passage, .context-text, article",
    ".question-container, [data-testid='question']",
    ".question-text, h2, legend",
    ".option-item, label.choice, [role='radio']",
    "button.next-btn, button[data-action='next']",
    "button[type='submit'], button.submit-btn",
}

RICH_DOM_JS = """
() => {
  const MAX_ELEMENTS = 160;
  const INTERESTING = [
    'form', 'section', 'article', 'main', 'fieldset', 'legend',
    'h1', 'h2', 'h3', 'h4', 'label', 'button', 'a',
    'input', 'select', 'textarea', 'audio', 'video', 'img',
    '[role="radio"]', '[role="radiogroup"]', '[role="checkbox"]',
    '[role="button"]', '[data-testid]', '[data-question]',
    '[id*="question"]', '[id*="transcript"]', '[id*="audio"]', '[id*="result"]'
  ].join(',');

  // Filtre les classes utilitaires Tailwind / générées qui ne sont pas sémantiques
  const TAILWIND_RE = /^(?:(?:sm|md|lg|xl|2xl|hover|focus|active|group|peer|disabled|dark|desktop-small|mobile|tablet):)?(?:flex|inline-flex|grid|block|inline-block|hidden|relative|absolute|fixed|sticky|static|inset|top|bottom|left|right|z-|w-|h-|min-w|max-w|min-h|max-h|size-|p-|px-|py-|pt-|pb-|pl-|pr-|m-|mx-|my-|mt-|mb-|ml-|mr-|gap-|space-|items-|justify-|self-|content-|place-|col-|row-|text-|font-|leading-|tracking-|bg-|border|rounded|shadow|opacity|transition|duration|cursor|select|overflow|whitespace|truncate|sr-only|container|scrollbar|outline|ring|fill-|stroke-|shrink|grow|basis|order|aspect|object|list|appearance|pointer|touch|will-change|animate|scale|rotate|translate|transform|filter|backdrop|mix-blend|isolation|float|clear|table|align|break|hyphens|indent|decoration|underline|overline|line-through|no-underline|uppercase|lowercase|capitalize|normal-case|italic|not-italic|antialiased|subpixel|tabular|slashed|lining|oldstyle|proportional|diagonal|stacked|group|peer)/;

  function semanticClasses(el) {
    return Array.from(el.classList || [])
      .filter(c => c && c.length >= 2 && c.length <= 45)
      .filter(c => !c.includes(':') && !c.includes('[') && !c.includes('/'))
      .filter(c => !TAILWIND_RE.test(c))
      .filter(c => !/^(ng-|css-[0-9a-f]{5,}|sc-[a-zA-Z]{4,})/.test(c))
      .slice(0, 3);
  }

  function isOverlayNoise(el) {
    let cur = el;
    while (cur && cur !== document.body) {
      const cls = (cur.className && typeof cur.className === 'string') ? cur.className : '';
      if (/z-overlay|modal-backdrop|cookie-banner/i.test(cls)) return true;
      cur = cur.parentElement;
    }
    return false;
  }

  function escapeTextQuote(txt) {
    return txt.replace(/\\\\/g, '\\\\\\\\').replace(/'/g, "\\\\'");
  }

  function buildSelector(el) {
    const tag = el.tagName.toLowerCase();
    const testId = el.getAttribute('data-testid');
    if (testId) return `[data-testid="${testId}"]`;

    // Si un même id est répété sur plusieurs blocs (fréquent en Vue/React), utiliser [id='...']
    if (el.id) {
      const byIdCount = document.querySelectorAll(`[id="${CSS.escape(el.id)}"]`).length;
      if (byIdCount > 1) return `[id='${el.id}']`;
      // Évite les IDs numériques uniques d'une option radio (#radio-47405-163774)
      if (!/\\d{3,}/.test(el.id)) return '#' + CSS.escape(el.id);
    }

    const role = el.getAttribute('role');
    const type = el.getAttribute('type');
    const text = (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim();

    // Boutons : préférer button:has-text('...') si le texte est court et propre
    if (tag === 'button') {
      if (type === 'submit') return "button[type='submit']";
      if (text && text.length <= 40) {
        return `button:has-text('${escapeTextQuote(text)}')`;
      }
      const aria = el.getAttribute('aria-label');
      if (aria && aria.length <= 50) {
        return `button[aria-label='${escapeTextQuote(aria)}']`;
      }
    }

    // Labels associés à des boutons radio/checkbox
    if (tag === 'label') {
      const prev = el.previousElementSibling;
      if (prev && prev.tagName.toLowerCase() === 'input' && prev.type === 'radio') {
        return "input[type='radio'] + label";
      }
      if (prev && prev.tagName.toLowerCase() === 'input' && prev.type === 'checkbox') {
        return "input[type='checkbox'] + label";
      }
      if (el.querySelector("input[type='radio']")) return "label:has(input[type='radio'])";
      if (el.querySelector("input[type='checkbox']")) return "label:has(input[type='checkbox'])";
    }

    if (tag === 'input' && type) return `input[type='${type}']`;
    if (role) return `${tag}[role='${role}']`;

    const classes = semanticClasses(el);
    if (classes.length) return tag + '.' + classes.map(c => CSS.escape(c)).join('.');

    return tag;
  }

  function isVisible(el) {
    const tag = el.tagName.toLowerCase();
    if (tag === 'audio') return true;
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') {
      return false;
    }
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  }

  function safeCount(sel) {
    if (sel.includes(':has-text(')) return -1;
    try { return document.querySelectorAll(sel).length; } catch (e) { return -1; }
  }

  const allNodes = Array.from(document.querySelectorAll(INTERESTING));
  const elements = [];
  const seenKey = new Set();

  for (const el of allNodes) {
    if (elements.length >= MAX_ELEMENTS) break;
    if (isOverlayNoise(el)) continue;

    const tag = el.tagName.toLowerCase();
    const visible = isVisible(el);
    if (!visible && tag !== 'audio') continue;

    const text = (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim();
    const keepWithoutText = ['input', 'select', 'textarea', 'audio', 'video', 'img'].includes(tag);
    if (!text && !keepWithoutText) continue;

    if (tag === 'img') {
      const rect = el.getBoundingClientRect();
      if (rect.width < 48 || rect.height < 48) continue;
    }

    const sel = buildSelector(el);
    const dedup = `${sel}|${text.slice(0, 50)}`;
    if (seenKey.has(dedup)) continue;
    seenKey.add(dedup);

    const entry = {
      tag,
      selector: sel,
      count: safeCount(sel),
    };
    if (el.id) entry.id = el.id;
    if (el.getAttribute('role')) entry.role = el.getAttribute('role');
    if (el.getAttribute('type')) entry.type = el.getAttribute('type');
    if (el.getAttribute('name')) entry.name = el.getAttribute('name');
    if (el.getAttribute('aria-label')) entry.aria = el.getAttribute('aria-label').slice(0, 80);
    if (tag === 'img' && el.getAttribute('alt')) entry.alt = el.getAttribute('alt').slice(0, 80);
    if (text) entry.text = text.slice(0, 150);
    elements.push(entry);
  }

  return {
    url: window.location.href,
    title: document.title,
    audio_count: document.querySelectorAll('audio').length,
    radio_count: document.querySelectorAll("input[type='radio']").length,
    elements,
  };
}
"""

SELECTOR_KEYS: tuple[str, ...] = (
    "context_container",
    "question_container",
    "question_text",
    "question_image",
    "options",
    "option_text",
    "next_button",
    "submit_button",
    "result_screen",
    "next_form_button",
    "audio_tag",
    "audio_play_button",
    "transcript_toggle",
    "transcript_container",
    "transcript_close_button",
)

MAPPER_SYSTEM_PROMPT = (
    "You are an expert Playwright selector mapper for web multiple-choice (QCM) forms.\n"
    "Given a simplified JSON DOM snapshot of the active page, return stable Playwright CSS selectors.\n"
    "Strict rules:\n"
    "- ONLY use selectors present in the DOM snapshot (prefer semantic attributes, [id='...'], ARIA roles, "
    "input[type='radio'] + label, and button:has-text('...') for buttons). NEVER invent fake selectors like 'button.next-btn' or use generic Tailwind utility classes like 'button.group.relative.inline-flex'.\n"
    "- Multi-question pages: if multiple questions are shown on the same page (e.g. count=5 question blocks and count=20 radio options), "
    "'question_container' MUST select each individual question block (count=5, e.g. \"[id='question-wrapper']\"), NOT the whole page wrapper.\n"
    "- 'context_container' must ONLY be set if there is a separate reading passage / article text distinct from the questions; otherwise set it to null (NEVER set it to the whole app/page container).\n"
    "- 'option_text' should almost always be null (the runner reads the option's own text). ONLY set 'option_text' if it is strictly a CHILD element inside each 'options' element.\n"
    "- For 'next_button' / 'submit_button': ONLY pick real progression/submission buttons (e.g. Valider, Suivant, Next, Submit, Terminer) using button:has-text('...'). Do NOT pick 'Skip'/'Passer' or generic multi-match button classes. If no next/submit button is visible yet, return null.\n"
    "- Return null for elements not present on the current page.\n"
    "- Respond ONLY with strict valid JSON matching the schema."
)

MAPPER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        key: {"type": ["string", "null"]} for key in SELECTOR_KEYS
    },
    "required": list(SELECTOR_KEYS),
    "additionalProperties": False,
}

RESULT_DETECT_SYSTEM_PROMPT = (
    "You inspect a web page DOM snapshot taken right after clicking a quiz/form submit button. "
    "Determine whether the page is now showing a quiz completion / score / result screen, "
    "and if so return a reliable selector from the snapshot identifying that result screen "
    "and an optional selector (preferring button:has-text('...')) for any button that starts the next exercise/form. "
    "Respond ONLY with strict JSON."
)

RESULT_DETECT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "is_result_screen": {"type": "boolean"},
        "result_screen_selector": {"type": ["string", "null"]},
        "next_form_button_selector": {"type": ["string", "null"]},
    },
    "required": ["is_result_screen", "result_screen_selector", "next_form_button_selector"],
    "additionalProperties": False,
}

NEXT_NAV_SYSTEM_PROMPT = (
    "You inspect an indexed list of visible clickable buttons/links inside <main> on a web page "
    "(a quiz result screen, a learning path/planning overview, or a quiz start/intro screen). "
    "Pick the SINGLE best element index ('nav_index') that ENTERS or STARTS the NEXT uncompleted exercise/module "
    "in STRICT SEQUENTIAL ORDER (e.g. Module 1 before Module 2, Module 4 before Module 5, Activity 1 before Activity 2).\n"
    "Rules:\n"
    "- ALWAYS follow strict sequential order: pick the FIRST uncompleted module (done < total, e.g. '1 / 4' or '0 / 4') "
    "or FIRST uncompleted activity in order; NEVER skip an earlier uncompleted module.\n"
    "- NEVER pick links that leave/change the path or go backwards ('Changer de parcours', 'Mes parcours', 'Créer', "
    "'Retour', 'Quitter', 'Accueil', 'Correction', 'Réessayer', 'Refaire', 'Passer', 'Skip').\n"
    "- Return found=false and nav_index=null if no clear forward/start activity button exists.\n"
    "- Respond ONLY with strict valid JSON."
)

NEXT_NAV_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "found": {"type": "boolean"},
        "nav_index": {"type": ["integer", "null"]},
        "reason": {
            "type": "string",
            "maxLength": 120,
            "description": "Very short reason (max 15 words).",
        },
    },
    "required": ["found", "nav_index", "reason"],
    "additionalProperties": False,
}

_INDEX_NAV_CLICKABLES_JS = """
(opts) => {
  const minY = (opts && typeof opts.minY === 'number') ? opts.minY : -1e9;
  const maxY = (opts && typeof opts.maxY === 'number') ? opts.maxY : 1e9;
  const excludeModules = Boolean(opts && opts.excludeModules);

  document.querySelectorAll("[data-qcm-nav-idx]").forEach(e => e.removeAttribute("data-qcm-nav-idx"));
  const root = document.querySelector('main') || document.body;
  if (!root) return [];
  const isVisible = (el) => {
    const st = window.getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') return false;
    const r = el.getBoundingClientRect();
    return r.width > 16 && r.height > 14;
  };
  const isAside = (el) => {
    let cur = el;
    while (cur && cur !== root && cur !== document.body) {
      if (['ASIDE', 'HEADER', 'FOOTER'].includes(cur.tagName)) return true;
      if (cur.getAttribute && cur.getAttribute('data-testid') === 'sidebar') return true;
      cur = cur.parentElement;
    }
    return false;
  };
  const modHeaderRe = /(?:module|chapitre|partie|unit|section)\\s*\\d+/i;
  const modFracRe = /\\d+\\s*\\/\\s*\\d+\\s*(?:activit|exercic|leçon|lesson|step|étape)/i;
  const rawNodes = Array.from(
    root.querySelectorAll("button, a, [role='button'], summary, [tabindex='0'], [class*='cursor-pointer'], [data-testid*='activity']")
  );
  const items = [];
  const seenEls = new Set();
  for (const el of rawNodes) {
    if (items.length >= 60) break;
    if (seenEls.has(el) || !isVisible(el) || isAside(el) || el.disabled) continue;
    const r = el.getBoundingClientRect();
    if (r.bottom < minY || r.top > maxY) continue;
    // Si un descendant cliquable direct existe déjà (ex. un <button> dans une carte cursor-pointer), éviter les doublons de texte
    const txt = (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim();
    if (!txt || txt.length > 220) continue;
    if (excludeModules && modHeaderRe.test(txt) && modFracRe.test(txt)) continue;
    if (items.some(it => it.text === txt.slice(0, 140))) continue;
    seenEls.add(el);
    const idx = items.length;
    el.setAttribute('data-qcm-nav-idx', String(idx));
    items.push({
      nav_index: idx,
      tag: el.tagName.toLowerCase(),
      href: el.getAttribute('href') || null,
      expanded: el.getAttribute('aria-expanded') || null,
      text: txt.slice(0, 140),
    });
  }
  return items;
}
"""

_RE_GENERIC_TAILWIND_SEL = re.compile(
    r"^(?:div|span|button|label|a|p)(?:\.(?:flex|grid|inline-flex|relative|group|w-full|w-fit|h-full|space-y-\d+|p-\d+|mx-auto|items-center|justify-center|min-h-0|block|inline-block)){2,}$"
)


def _count_visible(page: Page, selector: str | None) -> int:
    if not selector or not isinstance(selector, str):
        return 0
    try:
        loc = page.locator(selector)
        total = loc.count()
    except Exception:
        return -1
    visible = 0
    for i in range(min(total, 40)):
        try:
            if loc.nth(i).is_visible():
                visible += 1
        except Exception:
            continue
    return visible


def _count_present(page: Page, selector: str | None) -> int:
    if not selector or not isinstance(selector, str):
        return 0
    try:
        return page.locator(selector).count()
    except Exception:
        return -1


def capture_rich_dom(page: Page) -> dict[str, Any]:
    """Capture un snapshot DOM compact avec sélecteurs sémantiques (ARIA, radio, button:has-text)."""
    return page.evaluate(RICH_DOM_JS)


def _heuristic_fallback_selectors(page: Page) -> dict[str, str | None]:
    """Repli heuristique pur DOM basé sur ARIA, input[type='radio'] et texte des boutons."""
    result: dict[str, str | None] = {}

    for cand in (
        "[id='question-wrapper']",
        "[id='questionWithTabs']",
        "[data-testid='question']",
        "[role='radiogroup']",
        "fieldset",
    ):
        if _count_visible(page, cand) >= 1:
            result["question_container"] = cand
            break

    for cand in (
        "input[type='radio'] + label",
        "label:has(input[type='radio'])",
        "[role='radio']",
        "input[type='radio']",
    ):
        if _count_visible(page, cand) >= 2:
            result["options"] = cand
            break

    for cand in ("h2", "legend", "h3", "h1", "[role='heading']"):
        if _count_visible(page, cand) >= 1:
            result["question_text"] = cand
            break

    for btn_sel in (
        "button:has-text('Suivant')",
        "button:has-text('Next')",
        "button:has-text('Continuer')",
        "button:has-text('Continue')",
    ):
        if _count_visible(page, btn_sel) == 1:
            result["next_button"] = btn_sel
            break

    for btn_sel in (
        "button:has-text('Valider')",
        "button:has-text('Terminer')",
        "button:has-text('Corriger')",
        "button:has-text('Submit')",
        "button:has-text('Finish')",
        "button[type='submit']",
    ):
        if _count_visible(page, btn_sel) == 1:
            result["submit_button"] = btn_sel
            break

    return result


def validate_and_merge_selectors(
    page: Page,
    proposed: dict[str, Any],
    existing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Valide chaque sélecteur sur le DOM réel, rejette les sélecteurs trop génériques et nettoie les placeholders."""
    # Ne conserve de l'existant QUE les champs persistants (post-soumission / masqués) hors placeholders morts
    merged: dict[str, Any] = {k: None for k in SELECTOR_KEYS}
    merged["audio_tag"] = "audio"
    for persist_key in ("result_screen", "next_form_button", "transcript_toggle", "transcript_container", "transcript_close_button", "audio_tag"):
        old_val = (existing or {}).get(persist_key)
        if isinstance(old_val, str) and old_val.strip() and old_val.strip() not in _LEGACY_PLACEHOLDERS:
            merged[persist_key] = old_val.strip()

    for key in SELECTOR_KEYS:
        val = proposed.get(key)
        if not isinstance(val, str) or not val.strip():
            continue
        sel = val.strip()

        if sel in _LEGACY_PLACEHOLDERS:
            logger.debug("Placeholder ignoré (%s = %r)", key, sel)
            continue

        if key == "audio_tag":
            # Toujours garder 'audio' (évite qu'un conteneur div soit pris pour une balise <audio>)
            if sel.lower() == "audio":
                merged[key] = "audio"
            continue

        if key in ("result_screen", "next_form_button", "transcript_container", "transcript_close_button"):
            if key == "result_screen" and not _is_safe_result_selector(sel):
                continue
            if key == "next_form_button" and not _is_safe_next_form_selector(sel):
                continue
            if _count_present(page, sel) >= 0:
                merged[key] = sel
            continue

        if key == "option_text":
            # Sera vérifié plus bas comme descendant strict de 'options'
            merged[key] = sel
            continue

        vis_count = _count_visible(page, sel)
        if vis_count < 0:
            logger.debug("Sélecteur proposé syntaxiquement invalide ignoré (%s = %r)", key, sel)
            continue

        if key in ("next_button", "submit_button"):
            # Rejette tout sélecteur de bouton trop générique (ex. classe Tailwind qui matche 7 boutons)
            if vis_count == 0 or vis_count > 2 or _RE_GENERIC_TAILWIND_SEL.match(sel):
                logger.info(
                    "[AUTO-MAP] Sélecteur '%s' rejeté (trop générique ou absent : %r -> %d visible(s)).",
                    key,
                    sel,
                    vis_count,
                )
                continue
            merged[key] = sel
            continue

        if key == "options":
            if vis_count >= 2:
                merged[key] = sel
            continue

        if key in ("context_container", "question_container"):
            # Évite de prendre #app, body ou main comme conteneur de question ou de contexte
            if sel.lower() in ("#app", "body", "main", "#root", "html"):
                continue
            if key == "context_container" and vis_count == 1:
                merged[key] = sel
            elif key == "question_container" and vis_count >= 1:
                merged[key] = sel
            continue

        if vis_count >= 1:
            merged[key] = sel

    # Vérifie que option_text est bien un DESCENDANT d'un élément options (évite le bug timeout 30s x N !)
    if merged.get("option_text") and merged.get("options"):
        try:
            opt_first = page.locator(merged["options"]).first
            sub_count = opt_first.locator(merged["option_text"]).count()
            if sub_count < 1:
                logger.info(
                    "[AUTO-MAP] 'option_text' (%r) n'est pas enfant de 'options' (%r) -> mis à null.",
                    merged["option_text"],
                    merged["options"],
                )
                merged["option_text"] = None
        except Exception:
            merged["option_text"] = None
    else:
        merged["option_text"] = None

    # Replis heuristiques propres (ARIA / input[type='radio'] / button:has-text)
    heuristics = _heuristic_fallback_selectors(page)

    if _count_visible(page, merged.get("options")) < 2 and heuristics.get("options"):
        logger.info("[AUTO-MAP] Repli heuristique 'options' -> %s", heuristics["options"])
        merged["options"] = heuristics["options"]
        merged["option_text"] = None

    if _count_visible(page, merged.get("question_text")) < 1 and heuristics.get("question_text"):
        logger.info("[AUTO-MAP] Repli heuristique 'question_text' -> %s", heuristics["question_text"])
        merged["question_text"] = heuristics["question_text"]

    # Si question_container matche 1 gros wrapper global alors qu'il y a N > 1 questions sur la page,
    # préférer le bloc question individuel s'il existe
    q_text_count = _count_visible(page, merged.get("question_text"))
    q_cont_count = _count_visible(page, merged.get("question_container"))
    if q_text_count > 1 and q_cont_count <= 1:
        h_cont = heuristics.get("question_container")
        if h_cont and _count_visible(page, h_cont) == q_text_count:
            logger.info(
                "[AUTO-MAP] Remplacement du conteneur global (%r) par le bloc question répété (%r, %d blocs).",
                merged.get("question_container"),
                h_cont,
                q_text_count,
            )
            merged["question_container"] = h_cont
        elif q_cont_count == 1 and _RE_GENERIC_TAILWIND_SEL.match(merged.get("question_container") or ""):
            merged["question_container"] = None
    elif q_cont_count < 1:
        merged["question_container"] = heuristics.get("question_container")

    # Si context_container englobe les questions elles-mêmes, le mettre à null pour ne pas dupliquer les questions
    if merged.get("context_container") and merged.get("question_text"):
        try:
            ctx_loc = page.locator(merged["context_container"]).first
            if ctx_loc.locator(merged["question_text"]).count() > 0:
                logger.info(
                    "[AUTO-MAP] 'context_container' (%r) contient les questions -> mis à null.",
                    merged["context_container"],
                )
                merged["context_container"] = None
        except Exception:
            pass

    if not merged.get("next_button") and heuristics.get("next_button"):
        merged["next_button"] = heuristics["next_button"]
    if not merged.get("submit_button") and heuristics.get("submit_button"):
        merged["submit_button"] = heuristics["submit_button"]

    return merged


def save_selectors_atomic(selectors_path: Path, selectors: dict[str, Any]) -> None:
    selectors_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = selectors_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(selectors, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(selectors_path)


_NON_QUIZ_URL_RE = re.compile(
    r"/(?:user-plannings?|plannings?|dashboard|home|accueil|login|signin|result|results|profile|settings|annuaire)(?:$|[/?#])",
    re.IGNORECASE,
)


def auto_map_page(
    page: Page,
    llm: LocalLLMClient,
    selectors_path: Path,
    existing_selectors: dict[str, Any] | None = None,
    dump_path: Path | None = None,
) -> dict[str, Any]:
    """Capture le DOM, demande au LLM local de mapper les sélecteurs, vérifie sur la page et sauvegarde."""
    if _NON_QUIZ_URL_RE.search(page.url or ""):
        logger.info(
            "[AUTO-MAP] Ignoré sur page hors-exercice (%s) : selectors.json protégé.",
            page.url,
        )
        return dict(existing_selectors or {})

    logger.info("[AUTO-MAP] Analyse automatique du DOM de %s ...", page.url)
    dom = capture_rich_dom(page)

    if dump_path is not None:
        try:
            dump_path.write_text(
                json.dumps(dom, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except Exception:
            pass

    user_prompt = (
        "Analyze this simplified DOM snapshot of the active QCM page and return the Playwright CSS selectors JSON.\n"
        f"DOM snapshot:\n{json.dumps(dom, ensure_ascii=False)}"
    )

    proposed = llm.complete_json(
        system_prompt=MAPPER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema_name="qcm_selectors_mapping",
        schema=MAPPER_JSON_SCHEMA,
        max_tokens=900,
    )

    validated = validate_and_merge_selectors(page, proposed, existing=existing_selectors)

    # Garde-fou : ne pas écraser selectors.json si aucune question ni option exploitable n'a été trouvée
    if not validated.get("options") or not validated.get("question_text"):
        logger.warning(
            "[AUTO-MAP] Aucune question/option exploitable détectée sur '%s' (radio_count=%s, question=%r, options=%r). "
            "selectors.json conservé intact — vérifiez que l'onglet actif affiche bien un QCM (ou passez -UrlContains).",
            page.url,
            dom.get("radio_count", 0),
            validated.get("question_text"),
            validated.get("options"),
        )
        return dict(existing_selectors or validated)

    save_selectors_atomic(selectors_path, validated)

    logger.info(
        "[AUTO-MAP] Sélecteurs validés (%s) : container=%r (%d) | question=%r (%d) | options=%r (%d) | option_text=%r | next=%r | submit=%r",
        selectors_path.name,
        validated.get("question_container"),
        _count_visible(page, validated.get("question_container")),
        validated.get("question_text"),
        _count_visible(page, validated.get("question_text")),
        validated.get("options"),
        _count_visible(page, validated.get("options")),
        validated.get("option_text"),
        validated.get("next_button"),
        validated.get("submit_button"),
    )
    return validated


_BAD_RESULT_SEL_TOKENS = (
    "question", "radio", "option", "sidebar", "header", "nav", "menu", "transcript", "audio",
)
_BAD_NEXT_FORM_TOKENS = (
    "sidebar", "menu", "nav", "transcript", "audio", "back", "retour",
    "passer", "skip", "question", "correction", "retry", "réessayer", "recommencer",
    "changer de parcours", "parcours", "quitter", "accueil", "home", "catalogue",
)


def _is_safe_result_selector(sel: str) -> bool:
    low = sel.strip().lower()
    if low in ("#app", "#root", "body", "main", "html"):
        return False
    return not any(tok in low for tok in _BAD_RESULT_SEL_TOKENS)


def _is_safe_next_form_selector(sel: str) -> bool:
    low = sel.strip().lower()
    return not any(tok in low for tok in _BAD_NEXT_FORM_TOKENS)


def detect_result_screen_with_llm(
    page: Page,
    llm: LocalLLMClient,
    selectors_path: Path,
    selectors: dict[str, Any],
) -> bool:
    """Après soumission, demande au LLM si la page affichée est un écran de résultat et mémorise le sélecteur."""
    # Garde-fou : si des radios actifs (non désactivés) sont encore présents, on n'est pas sur un écran de résultat
    try:
        if page.locator("input[type='radio']:not([disabled])").count() >= 2:
            logger.info("[AUTO-MAP] Boutons radio actifs encore présents -> pas un écran de résultat.")
            return False
    except Exception:
        pass

    logger.info("[AUTO-MAP] Vérification automatique de l'écran de résultat post-soumission...")
    dom = capture_rich_dom(page)
    user_prompt = (
        "We just submitted a QCM form. Is this page a completion/result/score screen?\n"
        f"DOM snapshot:\n{json.dumps(dom, ensure_ascii=False)}"
    )
    try:
        res = llm.complete_json(
            system_prompt=RESULT_DETECT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema_name="qcm_result_detection",
            schema=RESULT_DETECT_SCHEMA,
            max_tokens=512,
        )
    except Exception as exc:
        logger.warning("[AUTO-MAP] Échec détection écran de résultat : %s", exc)
        return False

    if not res.get("is_result_screen"):
        return False

    changed = False
    res_sel = res.get("result_screen_selector")
    if (
        isinstance(res_sel, str)
        and res_sel.strip()
        and _is_safe_result_selector(res_sel)
        and _count_visible(page, res_sel.strip()) >= 1
    ):
        selectors["result_screen"] = res_sel.strip()
        changed = True
        logger.info("[AUTO-MAP] Sélecteur 'result_screen' mémorisé : %s", selectors["result_screen"])

    next_form_sel = res.get("next_form_button_selector")
    if (
        isinstance(next_form_sel, str)
        and next_form_sel.strip()
        and _is_safe_next_form_selector(next_form_sel)
        and _count_visible(page, next_form_sel.strip()) == 1
    ):
        selectors["next_form_button"] = next_form_sel.strip()
        changed = True
        logger.info(
            "[AUTO-MAP] Sélecteur 'next_form_button' mémorisé : %s",
            selectors["next_form_button"],
        )

    if changed:
        save_selectors_atomic(selectors_path, selectors)
    return True


def detect_next_action_button_with_llm(
    page: Page,
    llm: LocalLLMClient,
    *,
    min_y: float | None = None,
    max_y: float | None = None,
    exclude_modules: bool = False,
) -> str | None:
    """Demande au LLM local quel bouton/carte indexé de <main> permet d'avancer dans l'ordre strict."""
    eval_opts: dict[str, Any] = {"excludeModules": exclude_modules}
    if min_y is not None:
        eval_opts["minY"] = float(min_y)
    if max_y is not None:
        eval_opts["maxY"] = float(max_y)
    try:
        items = page.evaluate(_INDEX_NAV_CLICKABLES_JS, eval_opts) or []
    except Exception as exc:
        logger.debug("[AUTO-NAV] Indexation boutons échouée : %s", exc)
        return None
    if not items:
        return None

    scope_hint = (
        "These items are strictly inside the FIRST uncompleted module. "
        "Pick the first uncompleted activity (NOT already completed/100%/Refaire/Correction).\n"
        if exclude_modules
        else "Pick the single 'nav_index' of the next uncompleted module/activity/start button in strict order.\n"
    )
    user_prompt = (
        f"URL: {page.url}\n"
        f"{scope_hint}"
        f"Clickable elements in <main>:\n{json.dumps(items, ensure_ascii=False)}"
    )
    try:
        res = llm.complete_json(
            system_prompt=NEXT_NAV_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema_name="qcm_next_navigation",
            schema=NEXT_NAV_SCHEMA,
            max_tokens=512,
        )
    except Exception as exc:
        logger.debug("[AUTO-NAV] Échec détection bouton suivant par LLM : %s", exc)
        return None

    if not res.get("found"):
        logger.info("[AUTO-NAV] LLM n'a trouvé aucun bouton de progression (reason=%r).", res.get("reason", ""))
        return None

    idx = res.get("nav_index")
    if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < len(items)):
        logger.info("[AUTO-NAV] nav_index invalide renvoyé par le LLM : %r", idx)
        return None

    chosen_text = str(items[idx].get("text") or "")
    if not _is_safe_next_form_selector(chosen_text):
        logger.info("[AUTO-NAV] Élément #%d rejeté (action de sortie/recul) : %r", idx, chosen_text)
        return None

    sel = f"[data-qcm-nav-idx='{idx}']"
    if _count_visible(page, sel) >= 1:
        logger.info(
            "[AUTO-NAV] Bouton #%d sélectionné par le LLM : %r (%s)",
            idx,
            chosen_text[:90],
            res.get("reason", ""),
        )
        return sel
    return None
