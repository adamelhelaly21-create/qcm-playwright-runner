"""Mode inspection (--inspect) : capture DOM simplifié et requêtes XHR/Fetch via CDP."""

from __future__ import annotations

import json
import logging
import signal
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from playwright.sync_api import Page, Request, Response

logger = logging.getLogger(__name__)

DOM_SNAPSHOT_JS = """
() => {
  const MAX_ELEMENTS = 250;
  const INTERESTING = [
    'form', 'section', 'article', 'main', 'fieldset', 'legend',
    'h1', 'h2', 'h3', 'h4', 'p', 'label', 'button', 'a',
    'input', 'select', 'textarea', 'audio', 'video', 'img',
    '[role="radio"]', '[role="checkbox"]', '[role="button"]',
    '[role="listitem"]', '[data-testid]', '[data-question]'
  ].join(',');

  function buildSelectorHint(el) {
    if (el.id) return '#' + CSS.escape(el.id);
    const testId = el.getAttribute('data-testid');
    if (testId) return `[data-testid="${testId}"]`;
    const tag = el.tagName.toLowerCase();
    const classes = Array.from(el.classList || [])
      .filter(c => c && !c.startsWith('ng-') && c.length < 40)
      .slice(0, 3);
    if (classes.length) return tag + '.' + classes.map(c => CSS.escape(c)).join('.');
    const role = el.getAttribute('role');
    if (role) return `${tag}[role="${role}"]`;
    const type = el.getAttribute('type');
    if (type) return `${tag}[type="${type}"]`;
    return tag;
  }

  function isVisible(el) {
    if (el.tagName.toLowerCase() === 'audio') return true;
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') {
      return false;
    }
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  }

  const nodes = Array.from(document.querySelectorAll(INTERESTING));
  const elements = [];

  for (const el of nodes) {
    if (elements.length >= MAX_ELEMENTS) break;
    if (!isVisible(el)) continue;

    const text = (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim();
    const tag = el.tagName.toLowerCase();
    const keepWithoutText = ['input', 'select', 'textarea', 'audio', 'video', 'form', 'img', 'button'].includes(tag);
    if (!text && !keepWithoutText) continue;

    const dataAttrs = {};
    for (const attr of Array.from(el.attributes || [])) {
      if (attr.name.startsWith('data-')) {
        dataAttrs[attr.name] = attr.value.slice(0, 80);
      }
    }

    elements.push({
      tag,
      selector_hint: buildSelectorHint(el),
      id: el.id || null,
      classes: Array.from(el.classList || []).slice(0, 6),
      role: el.getAttribute('role') || null,
      type: el.getAttribute('type') || null,
      name: el.getAttribute('name') || null,
      aria_label: el.getAttribute('aria-label') || null,
      data_attrs: Object.keys(dataAttrs).length ? dataAttrs : null,
      text: text ? text.slice(0, 180) : null,
    });
  }

  return {
    url: window.location.href,
    title: document.title,
    audio_count: document.querySelectorAll('audio').length,
    iframe_count: document.querySelectorAll('iframe').length,
    element_count: elements.length,
    elements,
  };
}
"""


def run_inspect_mode(
    page: Page,
    output_path: Path,
    capture_sec: int = 15,
    max_body_chars: int = 2000,
) -> Path:
    """Capture le DOM simplifié et écoute les requêtes XHR/Fetch pendant capture_sec."""
    network_events: list[dict[str, Any]] = []
    pending_requests: dict[int, dict[str, Any]] = {}
    stop_requested = False

    previous_sigint = signal.getsignal(signal.SIGINT)

    def _handle_sigint(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        logger.info("Interruption reçue : finalisation du dump d'inspection...")

    def _on_request(request: Request) -> None:
        if request.resource_type not in ("xhr", "fetch"):
            return
        post_data = None
        try:
            raw_post = request.post_data
            if raw_post:
                post_data = raw_post[:max_body_chars]
        except Exception:
            post_data = "<unreadable>"

        entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": request.resource_type,
            "method": request.method,
            "url": request.url,
            "request_body": post_data,
            "status": None,
            "response_content_type": None,
            "response_body_preview": None,
        }
        pending_requests[id(request)] = entry
        network_events.append(entry)
        logger.info("[XHR/Fetch] %s %s", request.method, request.url)

    def _on_response(response: Response) -> None:
        req = response.request
        if req.resource_type not in ("xhr", "fetch"):
            return
        entry = pending_requests.get(id(req))
        if entry is None:
            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "type": req.resource_type,
                "method": req.method,
                "url": req.url,
                "request_body": None,
            }
            network_events.append(entry)

        entry["status"] = response.status
        content_type = response.headers.get("content-type", "")
        entry["response_content_type"] = content_type

        if any(t in content_type.lower() for t in ("json", "text", "xml", "javascript")):
            try:
                body = response.text()
                entry["response_body_preview"] = body[:max_body_chars]
            except Exception as exc:
                entry["response_body_preview"] = f"<unavailable: {exc}>"

    page.on("request", _on_request)
    page.on("response", _on_response)
    signal.signal(signal.SIGINT, _handle_sigint)

    try:
        logger.info("Capture DOM initiale sur : %s", page.url)
        dom_before = page.evaluate(DOM_SNAPSHOT_JS)

        logger.info(
            "Écoute XHR/Fetch pendant %ds (naviguez/cliquez dans l'onglet ou Ctrl+C pour arrêter plus tôt)...",
            capture_sec,
        )
        deadline = time.monotonic() + max(0, capture_sec)
        while not stop_requested and time.monotonic() < deadline:
            # Permet à Playwright de traiter les événements réseau sans bloquer
            page.wait_for_timeout(250)

        logger.info("Capture DOM finale...")
        try:
            dom_after = page.evaluate(DOM_SNAPSHOT_JS)
        except Exception as exc:
            logger.warning("Capture DOM finale impossible (%s), conservation du snapshot initial.", exc)
            dom_after = dom_before
    finally:
        signal.signal(signal.SIGINT, previous_sigint)
        page.remove_listener("request", _on_request)
        page.remove_listener("response", _on_response)

    dump = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "capture_duration_sec": capture_sec,
        "dom_initial": dom_before,
        "dom_final": dom_after,
        "xhr_fetch_count": len(network_events),
        "xhr_fetch_events": network_events,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(dump, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(
        "[OK] Inspection sauvegardée dans %s (%d éléments DOM, %d requêtes XHR/Fetch).",
        output_path.resolve(),
        dom_after.get("element_count", 0),
        len(network_events),
    )
    return output_path
