"""Client LLM local compatible API OpenAI (LM Studio & llama-server MTP) en httpx pur.

Utilise directement httpx sur l'API REST OpenAI (/v1/chat/completions, /v1/models)
afin d'éviter tout blocage DLL natif Windows Smart App Control (ex. jiter).
Intègre les optimisations Windows/Qwen4 d'orchestrateur-local :
- Normalisation localhost -> 127.0.0.1 + connect timeout 0.5s + trust_env=False.
- Détection du backend et du modèle chargé via /api/v1/models (LM Studio),
  /props (llama-server MTP) puis /v1/models, avec repli sur le port 1235.
- Coupure propre du mode <think> via reasoning_effort="none" et
  chat_template_kwargs={"enable_thinking": False}.
- Support multimodal OpenAI (image_base64 en data URI) + extraction JSON robuste.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are an expert English and multiple-choice (QCM) question-answering assistant. "
    "Carefully read the context/transcript (and image if provided), the question, and EVERY 0-indexed option. "
    "Watch out for distractors (similar-sounding words, wrong tense, off-topic replies, or literal traps). "
    "First write a VERY SHORT reasoning (maximum 15-20 words) in 'reason', "
    "then output the single best 0-indexed integer in 'choice_index'. "
    "Respond ONLY with strict valid JSON matching {\"reason\": \"...\", \"choice_index\": <integer>} "
    "with no markdown or code fences."
)

FILL_BLANK_SYSTEM_PROMPT = (
    "You are an expert English fill-in-the-blank (cloze) assistant. "
    "Given a passage containing [BLANK], an optional Vocabulary/Lesson Sheet, any instruction or word hint, and an optional image, "
    "determine the EXACT word or short phrase that fits grammatically and naturally into [BLANK]. "
    "IMPORTANT: If a Vocabulary/Lesson Sheet is provided, strongly prioritize the exact vocabulary words or expressions from that sheet "
    "(adapting tense or plural form if grammar requires it) over generic synonyms. "
    "Pay close attention to tense, singular/plural agreement, prepositions, collocations, and capitalization. "
    "First write a VERY SHORT reasoning (maximum 15-20 words) in 'reason', "
    "then output ONLY the exact text to type into the blank in 'answer' (no surrounding quotes, no extra explanation). "
    "Respond ONLY with strict valid JSON matching {\"reason\": \"...\", \"answer\": \"...\"} "
    "with no markdown or code fences."
)

MULTI_SELECT_SYSTEM_PROMPT = (
    "You are an expert multiple-choice (multi-select checkbox) assistant. "
    "Given an optional context/transcript/image, a question, and a 0-indexed list of options, "
    "select ALL correct option indices (at least 1). "
    "First write a VERY SHORT reasoning (maximum 15-20 words) in 'reason', "
    "then output the sorted list of correct 0-indexed integers in 'choice_indices'. "
    "Respond ONLY with strict valid JSON matching {\"reason\": \"...\", \"choice_indices\": [<int>, ...]} "
    "with no markdown or code fences."
)

_RE_THINK = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_RE_FENCE_JSON = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.DOTALL | re.IGNORECASE)


class LLMClientError(RuntimeError):
    """Erreur lors de la communication ou du parsing avec le LLM local."""


def _normalize_local_url(url: str) -> str:
    """Normalise une URL locale (localhost -> 127.0.0.1 pour éviter la latence IPv6 Windows)."""
    u = urlsplit((url or "").strip())
    if (
        u.scheme not in ("http", "https")
        or u.hostname not in ("127.0.0.1", "::1", "localhost")
        or u.username is not None
        or u.password is not None
        or u.query
        or u.fragment
        or u.port == 0
        or "\\" in url
        or any(ord(c) <= 32 for c in url)
    ):
        raise ValueError(
            f"URL LLM non locale ou invalide ({url!r}). "
            "Seuls les endpoints sur 127.0.0.1 / localhost sont autorisés."
        )
    if u.hostname == "localhost":
        u = u._replace(netloc="127.0.0.1" + (f":{u.port}" if u.port else ""))
    return u.geturl().rstrip("/")


def _root_url(api_base_url: str) -> str:
    return api_base_url[:-3] if api_base_url.endswith("/v1") else api_base_url


def _is_embedding_model(model_id: str) -> bool:
    low = (model_id or "").lower()
    return "embed" in low or "bge-" in low or "e5-" in low


def _local_timeout(total_sec: float) -> httpx.Timeout:
    """Connect timeout court (0.5s) : sur Windows un port fermé met sinon ~2s à répondre."""
    return httpx.Timeout(total_sec, connect=0.5)


class LocalLLMClient:
    """Client HTTP OpenAI-compatible pour LM Studio (:1234) et llama-server MTP (:1235)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:1234/v1",
        api_key: str = "lm-studio",
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 128,
        disable_reasoning: bool = True,
        timeout_sec: float = 60.0,
        max_retries: int = 3,
        fallback_urls: list[str] | None = None,
    ) -> None:
        self.base_url = _normalize_local_url(base_url)
        self.fallback_urls = [
            _normalize_local_url(u)
            for u in (fallback_urls or [])
            if u and _normalize_local_url(u) != self.base_url
        ]
        self.api_key = api_key
        self._configured_model = model or None
        self._resolved_model: str | None = model or None
        self.active_base_url: str = self.base_url
        self.backend: str = "unknown"  # "lmstudio" | "llama-server" | "openai-compatible"
        self.temperature = float(temperature)
        self.max_tokens = max(16, int(max_tokens))
        self.disable_reasoning = bool(disable_reasoning)
        self.timeout_sec = float(timeout_sec)
        self.max_retries = max(1, int(max_retries))
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        self._http_client = httpx.Client(
            timeout=_local_timeout(self.timeout_sec),
            headers=headers,
            trust_env=False,
        )

    def close(self) -> None:
        try:
            self._http_client.close()
        except Exception:
            pass

    def _probe_endpoint(self, api_url: str) -> tuple[str, list[str]] | None:
        """Sonde un endpoint local via /api/v1/models (LM Studio), /props (llama-server) ou /v1/models."""
        root = _root_url(api_url)
        with httpx.Client(timeout=_local_timeout(3.0), trust_env=False) as probe:
            # 1. Endpoint natif LM Studio (retourne uniquement les modèles réellement chargés)
            try:
                r = probe.get(f"{root}/api/v1/models")
                if r.status_code == 200:
                    data = r.json()
                    if isinstance(data, dict) and "models" in data:
                        loaded: list[str] = []
                        for m in data.get("models", []):
                            if m.get("type") == "embedding":
                                continue
                            instances = m.get("loaded_instances") or []
                            if instances:
                                inst_id = instances[0].get("id") or m.get("key") or ""
                                if inst_id:
                                    loaded.append(str(inst_id))
                        if loaded:
                            return "lmstudio", loaded
            except Exception:
                pass

            # 2. Endpoint natif llama-server (MTP / orchestrateur-local)
            try:
                r_props = probe.get(f"{root}/props")
                if r_props.status_code == 200:
                    props = r_props.json()
                    if isinstance(props, dict) and ("default_generation_settings" in props or "model_path" in props):
                        alias = props.get("model_alias") or Path(str(props.get("model_path") or "local-model")).name
                        return "llama-server", [str(alias)]
            except Exception:
                pass

            # 3. Repli universel OpenAI /v1/models
            try:
                r_v1 = probe.get(f"{api_url}/models")
                if r_v1.status_code == 200:
                    models = [
                        str(m.get("id", ""))
                        for m in (r_v1.json().get("data") or [])
                        if isinstance(m, dict) and m.get("id")
                    ]
                    if models:
                        return "openai-compatible", models
            except Exception:
                pass

        return None

    def detect_model(self, force_refresh: bool = False) -> str:
        """Auto-détecte le serveur actif (LM Studio / llama-server) et le modèle chargé."""
        if self._resolved_model and self.backend != "unknown" and not force_refresh:
            return self._resolved_model

        candidates = [self.base_url, *self.fallback_urls]
        for url in candidates:
            probed = self._probe_endpoint(url)
            if probed is None:
                continue
            backend, model_ids = probed
            non_embedding = [m for m in model_ids if not _is_embedding_model(m)]
            chosen = self._configured_model or (non_embedding[0] if non_embedding else model_ids[0])
            self.backend = backend
            self.active_base_url = url
            self._resolved_model = chosen
            logger.info(
                "Backend LLM détecté : %s sur %s | modèle : %s",
                self.backend,
                self.active_base_url,
                chosen,
            )
            return chosen

        tried = ", ".join(candidates)
        raise LLMClientError(
            f"Aucun modèle LLM chargé détecté sur [{tried}]. "
            "Chargez un modèle dans LM Studio (:1234) ou lancez le serveur llama-server de l'orchestrateur (:1235)."
        )

    @staticmethod
    def build_user_prompt(context: str, question: str, options: list[str]) -> str:
        """Construit le prompt utilisateur structuré."""
        parts: list[str] = []
        cleaned_context = (context or "").strip()
        if cleaned_context:
            parts.append(f"Context:\n{cleaned_context}\n")

        parts.append(f"Question:\n{question.strip()}\n")
        formatted_options = "\n".join(
            f"{idx}: {opt.strip()}" for idx, opt in enumerate(options)
        )
        parts.append(f"Options (0-indexed):\n{formatted_options}\n")
        parts.append(
            f"Return ONLY valid JSON with brief reasoning first, then the index: "
            f"{{\"reason\": \"<1-2 short sentences>\", \"choice_index\": <integer between 0 and {len(options) - 1}>}}"
        )
        return "\n".join(parts)

    @staticmethod
    def build_user_message(
        user_prompt: str, image_base64: str | None = None
    ) -> dict[str, Any]:
        """Formate le message utilisateur en texte ou en multimodal OpenAI (image_url data URI)."""
        if not image_base64 or not image_base64.strip():
            return {"role": "user", "content": user_prompt}

        raw_b64 = image_base64.strip()
        data_uri = (
            raw_b64
            if raw_b64.startswith("data:image/")
            else f"data:image/png;base64,{raw_b64}"
        )
        return {
            "role": "user",
            "content": [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        }

    @staticmethod
    def _extract_json_object(raw_text: str) -> dict[str, Any]:
        """Extraction JSON robuste inspirée d'orchestrateur_lib.llm_client.extraire_json_robuste."""
        cleaned = _RE_THINK.sub("", raw_text or "").strip()
        if not cleaned:
            raise LLMClientError("Réponse vide du LLM après suppression des balises <think>.")

        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

        fence = _RE_FENCE_JSON.search(cleaned)
        if fence:
            try:
                obj = json.loads(fence.group(1))
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass

        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(cleaned[start : end + 1])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                try:
                    obj, end_pos = json.JSONDecoder().raw_decode(cleaned[start:])
                    tail = cleaned[start + end_pos :].strip()
                    if isinstance(obj, dict) and (not tail or set(tail) <= {"}", "`"}):
                        return obj
                except json.JSONDecodeError:
                    pass

        raise LLMClientError(f"JSON invalide retourné par le LLM : {raw_text[:240]!r}")

    @classmethod
    def parse_choice_response(cls, raw_text: str, num_options: int) -> dict[str, Any]:
        """Parse et valide strictement 'choice_index' (int dans [0, num_options - 1]) et 'reason' optionnel."""
        payload = cls._extract_json_object(raw_text)

        if "choice_index" not in payload:
            raise LLMClientError(f"Clé 'choice_index' absente du JSON : {payload!r}")

        choice = payload["choice_index"]
        if isinstance(choice, bool) or not isinstance(choice, int):
            raise LLMClientError(
                f"'choice_index' doit être un entier strict, reçu : {choice!r} ({type(choice).__name__})"
            )

        if not (0 <= choice < num_options):
            raise LLMClientError(
                f"'choice_index' hors bornes ({choice}), attendu dans [0, {num_options - 1}]."
            )

        out: dict[str, Any] = {"choice_index": choice}
        reason = payload.get("reason")
        if isinstance(reason, str) and reason.strip():
            out["reason"] = reason.strip()
        return out

    @classmethod
    def parse_fill_blank_response(cls, raw_text: str) -> dict[str, str]:
        """Parse et valide strictement {'answer': str} (+ 'reason' optionnel) pour un texte à trous."""
        payload = cls._extract_json_object(raw_text)
        if "answer" not in payload:
            raise LLMClientError(f"Clé 'answer' absente du JSON : {payload!r}")

        ans = payload["answer"]
        if not isinstance(ans, str):
            raise LLMClientError(f"'answer' doit être une chaîne, reçu : {ans!r}")

        cleaned = ans.strip().strip('"').strip("'").strip()
        if not cleaned:
            raise LLMClientError("Réponse 'answer' vide retournée par le LLM.")

        out: dict[str, str] = {"answer": cleaned}
        reason = payload.get("reason")
        if isinstance(reason, str) and reason.strip():
            out["reason"] = reason.strip()
        return out

    @classmethod
    def parse_multi_choice_response(
        cls, raw_text: str, num_options: int
    ) -> dict[str, Any]:
        """Parse et valide strictement {'choice_indices': list[int]} dans [0, num_options - 1]."""
        payload = cls._extract_json_object(raw_text)
        raw_indices = payload.get("choice_indices")
        if not isinstance(raw_indices, list) or not raw_indices:
            raise LLMClientError(f"'choice_indices' absent ou vide : {payload!r}")

        valid: list[int] = []
        for idx in raw_indices:
            if isinstance(idx, bool) or not isinstance(idx, int):
                raise LLMClientError(f"Index non entier dans choice_indices : {idx!r}")
            if not (0 <= idx < num_options):
                raise LLMClientError(
                    f"Index {idx} hors bornes [0, {num_options - 1}] dans choice_indices."
                )
            if idx not in valid:
                valid.append(idx)

        valid.sort()
        out: dict[str, Any] = {"choice_indices": valid}
        reason = payload.get("reason")
        if isinstance(reason, str) and reason.strip():
            out["reason"] = reason.strip()
        return out

    def _build_reasoning_fields(self) -> dict[str, Any]:
        """Coupe le raisonnement de façon compatible LM Studio et llama-server (Qwen4)."""
        if not self.disable_reasoning:
            return {}
        extra: dict[str, Any] = {"reasoning_effort": "none"}
        if self.backend == "llama-server":
            extra["chat_template_kwargs"] = {"enable_thinking": False}
        return extra

    def _post_chat_completions(self, payload: dict[str, Any]) -> str:
        """Exécute POST /v1/chat/completions via httpx et retourne le contenu texte."""
        url = f"{self.active_base_url}/chat/completions"
        resp = self._http_client.post(url, json=payload)
        if resp.status_code >= 400:
            raise LLMClientError(
                f"HTTP {resp.status_code} depuis {url} : {resp.text[:400]}"
            )
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise LLMClientError(f"Réponse LLM sans 'choices' : {str(data)[:300]}")
        msg = choices[0].get("message") or {}
        content = (msg.get("content") or "").strip()
        if not content:
            content = (msg.get("reasoning_content") or "").strip()
        return content

    def _request_with_format_fallback(
        self,
        model: str,
        messages: list[dict[str, Any]],
        json_schema_format: dict[str, Any],
        max_tokens: int,
    ) -> str:
        """Tente json_schema strict, puis json_object, puis texte libre en cas d'incompatibilité."""
        base_payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max(16, int(max_tokens)),
            **self._build_reasoning_fields(),
        }
        attempts: list[dict[str, Any]] = [
            {"response_format": json_schema_format},
            {"response_format": {"type": "json_object"}},
            {},
        ]

        last_err: Exception | None = None
        for extra_kwargs in attempts:
            try:
                return self._post_chat_completions({**base_payload, **extra_kwargs})
            except Exception as exc:
                last_err = exc
                err_msg = str(exc).lower()
                if extra_kwargs and any(
                    kw in err_msg
                    for kw in ("response_format", "json_schema", "json_object", "400", "unsupported")
                ):
                    logger.debug("Fallback response_format suite à : %s", exc)
                    continue
                raise

        raise LLMClientError(f"Échec de l'appel LLM local : {last_err}") from last_err

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
        schema: dict[str, Any],
        *,
        max_tokens: int = 800,
        image_base64: str | None = None,
    ) -> dict[str, Any]:
        """Appel JSON structuré générique (utilisé par auto_mapper et autres tâches structurées)."""
        model = self.detect_model()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            self.build_user_message(user_prompt, image_base64=image_base64),
        ]
        json_schema_format = {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": schema,
            },
        }

        last_err: Exception | None = None
        for attempt_num in range(1, self.max_retries + 1):
            try:
                raw = self._request_with_format_fallback(
                    model, messages, json_schema_format, max_tokens=max_tokens
                )
                return self._extract_json_object(raw)
            except Exception as exc:
                last_err = exc
                logger.warning(
                    "Tentative complete_json %d/%d échouée : %s",
                    attempt_num,
                    self.max_retries,
                    exc,
                )

        raise LLMClientError(
            f"Échec complete_json ('{schema_name}') après {self.max_retries} tentatives : {last_err}"
        ) from last_err

    def choose_answer_json(
        self,
        context: str,
        question: str,
        options: list[str],
        image_base64: str | None = None,
    ) -> dict[str, Any]:
        """Retourne un JSON validé {\"choice_index\": int} (avec 'reason' interne pour améliorer la précision)."""
        if not options:
            raise ValueError("La liste d'options ne peut pas être vide.")

        model = self.detect_model()
        user_prompt = self.build_user_prompt(context, question, options)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            self.build_user_message(user_prompt, image_base64=image_base64),
        ]
        # 'reason' court AVANT 'choice_index' pour la précision, avec repli minimal sans 'reason' au dernier retry
        schema_with_reason = {
            "type": "json_schema",
            "json_schema": {
                "name": "mcq_choice",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "reason": {
                            "type": "string",
                            "maxLength": 160,
                            "description": "Very short reasoning (max 20 words).",
                        },
                        "choice_index": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": max(0, len(options) - 1),
                        },
                    },
                    "required": ["reason", "choice_index"],
                    "additionalProperties": False,
                },
            },
        }
        schema_compact = {
            "type": "json_schema",
            "json_schema": {
                "name": "mcq_choice_compact",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "choice_index": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": max(0, len(options) - 1),
                        },
                    },
                    "required": ["choice_index"],
                    "additionalProperties": False,
                },
            },
        }

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            # Si la 1ère tentative a échoué (ex. JSON tronqué), tente sans 'reason' au dernier essai
            use_schema = (
                schema_compact
                if (attempt == self.max_retries and self.max_retries > 1 and last_error is not None)
                else schema_with_reason
            )
            try:
                raw = self._request_with_format_fallback(
                    model, messages, use_schema, max_tokens=max(self.max_tokens, 512)
                )
                result = self.parse_choice_response(raw, len(options))
                logger.debug("Décision LLM (tentative %d) : %s", attempt, result)
                return result
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Tentative LLM %d/%d échouée : %s", attempt, self.max_retries, exc
                )
                if attempt < self.max_retries:
                    if isinstance(exc, (httpx.ConnectError, httpx.TimeoutException)):
                        try:
                            model = self.detect_model(force_refresh=True)
                        except Exception:
                            pass
                    time.sleep(min(4.0, 0.8 * attempt))

        raise LLMClientError(
            f"Échec après {self.max_retries} tentatives LLM : {last_error}"
        ) from last_error

    def choose_answer(
        self,
        context: str,
        question: str,
        options: list[str],
        image_base64: str | None = None,
    ) -> int:
        """Retourne directement l'entier choice_index validé."""
        return self.choose_answer_json(
            context, question, options, image_base64=image_base64
        )["choice_index"]

    def fill_blank_json(
        self,
        context: str,
        question: str,
        hint: str = "",
        image_base64: str | None = None,
    ) -> dict[str, str]:
        """Retourne {'answer': str, 'reason': str} pour remplir un champ texte libre [BLANK]."""
        model = self.detect_model()
        parts: list[str] = []
        if context and context.strip():
            parts.append(f"Passage / Context:\n{context.strip()}\n")
        if question and question.strip():
            parts.append(f"Task / Sentence:\n{question.strip()}\n")
        if hint and hint.strip():
            parts.append(f"Hint / Placeholder:\n{hint.strip()}\n")
        parts.append(
            "Return ONLY valid JSON: {\"reason\": \"<max 20 words>\", \"answer\": \"<exact word or phrase for [BLANK]>\"}"
        )
        user_prompt = "\n".join(parts)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": FILL_BLANK_SYSTEM_PROMPT},
            self.build_user_message(user_prompt, image_base64=image_base64),
        ]
        schema_with_reason = {
            "type": "json_schema",
            "json_schema": {
                "name": "cloze_answer",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "reason": {
                            "type": "string",
                            "maxLength": 160,
                            "description": "Very short reasoning (max 20 words).",
                        },
                        "answer": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 120,
                            "description": "Exact text to type into [BLANK].",
                        },
                    },
                    "required": ["reason", "answer"],
                    "additionalProperties": False,
                },
            },
        }
        schema_compact = {
            "type": "json_schema",
            "json_schema": {
                "name": "cloze_answer_compact",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "answer": {"type": "string", "minLength": 1, "maxLength": 120},
                    },
                    "required": ["answer"],
                    "additionalProperties": False,
                },
            },
        }

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            use_schema = (
                schema_compact
                if (attempt == self.max_retries and self.max_retries > 1 and last_error is not None)
                else schema_with_reason
            )
            try:
                raw = self._request_with_format_fallback(
                    model, messages, use_schema, max_tokens=max(self.max_tokens, 512)
                )
                return self.parse_fill_blank_response(raw)
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Tentative LLM fill_blank %d/%d échouée : %s",
                    attempt,
                    self.max_retries,
                    exc,
                )

        raise LLMClientError(
            f"Échec fill_blank après {self.max_retries} tentatives LLM : {last_error}"
        ) from last_error

    def choose_multi_answers_json(
        self,
        context: str,
        question: str,
        options: list[str],
        image_base64: str | None = None,
    ) -> dict[str, Any]:
        """Retourne {'choice_indices': list[int], 'reason': str} pour une question à choix multiples (checkboxes)."""
        if not options:
            raise ValueError("La liste d'options ne peut pas être vide.")

        model = self.detect_model()
        parts: list[str] = []
        if context and context.strip():
            parts.append(f"Context:\n{context.strip()}\n")
        parts.append(f"Question (multiple answers may apply):\n{question.strip()}\n")
        formatted = "\n".join(f"{i}: {o.strip()}" for i, o in enumerate(options))
        parts.append(f"Options (0-indexed):\n{formatted}\n")
        parts.append(
            f"Return ONLY valid JSON: {{\"reason\": \"<max 20 words>\", \"choice_indices\": [<integers in 0..{len(options) - 1}>]}}"
        )
        user_prompt = "\n".join(parts)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": MULTI_SELECT_SYSTEM_PROMPT},
            self.build_user_message(user_prompt, image_base64=image_base64),
        ]
        schema_with_reason = {
            "type": "json_schema",
            "json_schema": {
                "name": "mcq_multi_choice",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "reason": {"type": "string", "maxLength": 160},
                        "choice_indices": {
                            "type": "array",
                            "items": {
                                "type": "integer",
                                "minimum": 0,
                                "maximum": max(0, len(options) - 1),
                            },
                            "minItems": 1,
                            "maxItems": len(options),
                        },
                    },
                    "required": ["reason", "choice_indices"],
                    "additionalProperties": False,
                },
            },
        }
        schema_compact = {
            "type": "json_schema",
            "json_schema": {
                "name": "mcq_multi_choice_compact",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "choice_indices": {
                            "type": "array",
                            "items": {
                                "type": "integer",
                                "minimum": 0,
                                "maximum": max(0, len(options) - 1),
                            },
                            "minItems": 1,
                            "maxItems": len(options),
                        },
                    },
                    "required": ["choice_indices"],
                    "additionalProperties": False,
                },
            },
        }

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            use_schema = (
                schema_compact
                if (attempt == self.max_retries and self.max_retries > 1 and last_error is not None)
                else schema_with_reason
            )
            try:
                raw = self._request_with_format_fallback(
                    model, messages, use_schema, max_tokens=max(self.max_tokens, 512)
                )
                return self.parse_multi_choice_response(raw, len(options))
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Tentative LLM multi_select %d/%d échouée : %s",
                    attempt,
                    self.max_retries,
                    exc,
                )
                if attempt < self.max_retries:
                    time.sleep(min(4.0, 0.8 * attempt))

        raise LLMClientError(
            f"Échec multi_select après {self.max_retries} tentatives LLM : {last_error}"
        ) from last_error


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Test standalone du client LLM local (LM Studio / llama-server).")
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--fallback-url", default="http://127.0.0.1:1235/v1")
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--live-test",
        action="store_true",
        help="Appelle réellement LM Studio / llama-server sur une question de test.",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Vérifie le parsing JSON strict hors-ligne (sans serveur LLM).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    if args.selftest:
        assert LocalLLMClient.parse_choice_response('{"choice_index": 2}', 4) == {"choice_index": 2}
        assert LocalLLMClient.parse_choice_response(
            '<think>reasoning</think>\n```json\n{"choice_index": 0}\n```', 3
        ) == {"choice_index": 0}
        assert LocalLLMClient.parse_choice_response('{"choice_index": 1}}', 3) == {"choice_index": 1}
        assert _normalize_local_url("http://localhost:1234/v1") == "http://127.0.0.1:1234/v1"
        msg_txt = LocalLLMClient.build_user_message("hello")
        assert msg_txt == {"role": "user", "content": "hello"}
        msg_mm = LocalLLMClient.build_user_message("hello", image_base64="AAAA")
        assert msg_mm == {
            "role": "user",
            "content": [
                {"type": "text", "text": "hello"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        }
        print("[OK] Selftest du parser JSON et du format multimodal LocalLLMClient réussi.")
        return

    client = LocalLLMClient(
        base_url=args.base_url,
        fallback_urls=[args.fallback_url] if args.fallback_url else [],
        model=args.model,
    )
    try:
        model = client.detect_model()
        print(f"[OK] Backend : {client.backend} ({client.active_base_url}) | Modèle : {model}")
        if args.live_test:
            res = client.choose_answer_json(
                context="Paris is the capital of France.",
                question="What is the capital of France?",
                options=["Lyon", "Paris", "Marseille"],
            )
            print(f"[OK] Réponse JSON : {json.dumps(res)}")
    finally:
        client.close()


if __name__ == "__main__":
    _cli()
