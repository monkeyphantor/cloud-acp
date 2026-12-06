#!/usr/bin/env python3
"""Amazon Bedrock ACP agent for Zed.

Needs acp_core.py in the same directory, plus `boto3`.

Features: model discovery with fail-closed availability checks and a disk cache,
EU inference-profile filtering, prompt caching (Claude & Nova), automatic
fallbacks for models that reject caching / maxTokens / toolResult status /
streaming tool use, throttling retries, reasoning shown as thoughts in Zed,
/model-list [--probe], /refresh, /credits, plus the shared core features
(see acp_core.py).

Environment variables:
  AWS_REGION / AWS_DEFAULT_REGION   region (default eu-central-1)
  AWS_PROFILE                       credentials profile
  AWS_BILLING_PROFILE               profile for /credits (default AWS_PROFILE)
  AWS_BILLING_ACCOUNT_ID            account for /credits (default: caller account)
  BEDROCK_DEFAULT_MODEL             default model for new threads
  BEDROCK_MAX_TOKENS                max output tokens per response (default 16384)
  BEDROCK_ALLOW_NON_EU_PROFILES     "1" to also offer global./us./apac. profiles in EU regions
  BEDROCK_MODEL_CACHE_TTL           seconds to reuse the discovered model list (default 21600)
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import acp_core as core  # noqa: E402

import boto3  # noqa: E402
from botocore.config import Config  # noqa: E402
from botocore.exceptions import BotoCoreError, ClientError  # noqa: E402

CACHE_DIR = Path.home() / ".config" / "zed" / "Bedrock" / "bedrock_acp_cache"
SESSIONS_DIR = CACHE_DIR / "sessions"
MODEL_CACHE_PATH = CACHE_DIR / "models.json"

REGION = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "eu-central-1"
PROFILE = os.environ.get("AWS_PROFILE") or None
BILLING_PROFILE = os.environ.get("AWS_BILLING_PROFILE") or PROFILE
BILLING_ACCOUNT_ID = os.environ.get("AWS_BILLING_ACCOUNT_ID") or ""
DEFAULT_MODEL = os.environ.get("BEDROCK_DEFAULT_MODEL") or ""
MAX_TOKENS = core.env_int("BEDROCK_MAX_TOKENS", 16384)
ALLOW_NON_EU = (os.environ.get("BEDROCK_ALLOW_NON_EU_PROFILES") or "").lower() in ("1", "true", "yes")
MODEL_CACHE_TTL = core.env_int("BEDROCK_MODEL_CACHE_TTL", 6 * 3600)
FALLBACK_MODEL = "eu.anthropic.claude-haiku-4-5-20251001-v1:0"

RETRYABLE_CODES = {
    "ThrottlingException", "ServiceUnavailableException", "ModelStreamErrorException",
    "InternalServerException", "ModelNotReadyException", "ModelTimeoutException",
}
CREDENTIAL_ERRORS = {
    "ExpiredTokenException", "ExpiredToken", "UnrecognizedClientException", "InvalidSignatureException",
    "NoCredentialsError", "TokenRetrievalError", "SSOTokenLoadError", "UnauthorizedSSOTokenError",
    "PartialCredentialsError", "ProfileNotFound",
}


def _error_code(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, ClientError):
        err = exc.response.get("Error", {})
        return err.get("Code", "ClientError"), err.get("Message") or str(exc)
    return type(exc).__name__, str(exc)


def _hint(code: str, msg: str) -> str:
    text = f"`{code}`: {msg}"
    low = msg.lower()
    if code in CREDENTIAL_ERRORS or "security token" in low or "sso" in low:
        login = f"aws sso login --profile {PROFILE}" if PROFILE else "aws sso login"
        text += f"\n\nYour AWS credentials look missing or expired. Run `{login}` in a terminal and try again."
    elif "inference profile" in low:
        text += "\n\nThis model needs an inference profile. Pick its `eu.` variant in the model dropdown."
    elif code == "AccessDeniedException":
        text += "\n\nModel access may not be enabled in this account/region, or an SCP blocks it. Try `/model-list --probe`."
    elif code == "ResourceNotFoundException":
        text += "\n\nThe model id was not found in this region. Run `/refresh` and open a new thread."
    elif code in RETRYABLE_CODES:
        text += "\n\nBedrock is busy. Wait a moment and send `continue`."
    return text


class BedrockProvider:
    label = "Bedrock"
    name = "bedrock"
    version = "2.0.0"
    sessions_dir = SESSIONS_DIR
    commands = [
        {"name": "model-list", "description": "List available and filtered-out models (--probe runs a 1-token check)", "input": {"hint": "[--probe]"}},
        {"name": "refresh", "description": "Re-scan Bedrock models and inference profiles"},
        {"name": "credits", "description": "Show AWS account credits (uses AWS_BILLING_PROFILE if set)"},
    ]
    help_lines = [
        "- `/model-list [--probe]`: available and filtered-out models (`--probe` runs a 1-token Converse check)",
        "- `/refresh`: re-scan Bedrock models (open a new thread to update the dropdown)",
        "- `/credits`: AWS account credits",
    ]

    def __init__(self) -> None:
        self._clients = None
        self._clients_lock = threading.Lock()
        self._models: list[dict] | None = None
        self._blocked: list[dict] = []
        self._discovery_error = ""
        self.quirks: dict[str, set[str]] = {}

    # ---- clients

    def clients(self):
        with self._clients_lock:
            if self._clients is None:
                session = boto3.Session(profile_name=PROFILE, region_name=REGION)
                cfg = Config(
                    region_name=REGION,
                    retries={"max_attempts": 8, "mode": "adaptive"},
                    connect_timeout=10,
                    read_timeout=300,
                )
                self._clients = (session.client("bedrock", config=cfg), session.client("bedrock-runtime", config=cfg))
            return self._clients

    # ---- discovery

    def _is_model_available(self, base_model_id: str) -> tuple[bool, str]:
        try:
            resp = self.clients()[0].get_foundation_model_availability(modelId=base_model_id)
            auth = resp.get("authorizationStatus") == "AUTHORIZED"
            entitled = resp.get("entitlementAvailability") == "AVAILABLE"
            agree = (resp.get("agreementAvailability") or {}).get("status", "AVAILABLE")
            status = f"{resp.get('authorizationStatus', '?')}/{resp.get('entitlementAvailability', '?')}/{agree}"
            return auth and entitled and agree in ("AVAILABLE", ""), status
        except (BotoCoreError, ClientError) as exc:
            return False, _error_code(exc)[0]

    def _probe_converse(self, model_id: str) -> tuple[bool, str]:
        try:
            self.clients()[1].converse(
                modelId=model_id,
                messages=[{"role": "user", "content": [{"text": "hi"}]}],
                inferenceConfig={"maxTokens": 1},
            )
            return True, "OK"
        except (BotoCoreError, ClientError) as exc:
            return False, _error_code(exc)[0]

    def _load_disk_cache(self) -> bool:
        try:
            data = json.loads(MODEL_CACHE_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if (
            not isinstance(data, dict)
            or data.get("region") != REGION
            or data.get("profile") != PROFILE
            or data.get("allow_non_eu") != ALLOW_NON_EU
            or time.time() - float(data.get("ts", 0)) > MODEL_CACHE_TTL
            or not data.get("models")
        ):
            return False
        self._models, self._blocked = data["models"], data.get("blocked") or []
        return True

    def _save_disk_cache(self) -> None:
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            MODEL_CACHE_PATH.write_text(json.dumps({
                "ts": time.time(), "region": REGION, "profile": PROFILE, "allow_non_eu": ALLOW_NON_EU,
                "models": self._models, "blocked": self._blocked,
            }), encoding="utf-8")
        except OSError:
            pass

    def discover_models(self, force: bool = False, probe: bool = False) -> list[dict]:
        if self._models is not None and not force and not probe:
            return self._models
        if not force and not probe and self._load_disk_cache():
            return self._models  # type: ignore[return-value]

        candidates: list[dict] = []
        seen: set[str] = set()
        blocked: list[dict] = []
        self._discovery_error = ""
        try:
            bedrock = self.clients()[0]
            for page in bedrock.get_paginator("list_inference_profiles").paginate():
                for p in page.get("inferenceProfileSummaries", []):
                    mid = p.get("inferenceProfileId") or p.get("inferenceProfileArn")
                    if not mid or mid in seen or p.get("status") != "ACTIVE":
                        continue
                    seen.add(mid)
                    arns = p.get("models") or []
                    base_id = arns[0]["modelArn"].rsplit("/", 1)[-1] if arns and "modelArn" in arns[0] else mid.split(".", 1)[-1]
                    entry = {"id": mid, "name": p.get("inferenceProfileName", mid), "base_id": base_id, "type": "profile"}
                    if REGION.startswith("eu-") and not ALLOW_NON_EU and mid.startswith(("global.", "us.", "apac.", "jp.", "au.", "ca.", "us-gov.")):
                        blocked.append({**entry, "status": "NON_EU_PROFILE"})
                        continue
                    candidates.append(entry)
            resp = bedrock.list_foundation_models(byOutputModality="TEXT", byInferenceType="ON_DEMAND")
            for m in resp.get("modelSummaries", []):
                mid = m.get("modelId")
                if mid and mid not in seen and m.get("responseStreamingSupported"):
                    seen.add(mid)
                    prov, name = m.get("providerName", ""), m.get("modelName", mid)
                    candidates.append({"id": mid, "name": f"{prov}: {name}" if prov else name, "base_id": mid, "type": "on-demand"})
        except (BotoCoreError, ClientError) as exc:
            code, msg = _error_code(exc)
            self._discovery_error = _hint(code, msg)
            core.log(f"model discovery failed: {code}: {msg}")

        models: list[dict] = []
        if probe:
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(lambda c: self._probe_converse(c["id"]), candidates))
            for c, (ok, status) in zip(candidates, results):
                (models if ok else blocked).append(c if ok else {**c, "status": status})
        else:
            bases = list({c["base_id"] for c in candidates})
            availability: dict[str, tuple[bool, str]] = {}
            if bases:
                with ThreadPoolExecutor(max_workers=10) as pool:
                    availability = dict(zip(bases, pool.map(self._is_model_available, bases)))
            for c in candidates:
                ok, status = availability.get(c["base_id"], (False, "UNKNOWN"))
                (models if ok else blocked).append(c if ok else {**c, "status": status})

        models.sort(key=lambda m: m["name"].lower())
        if models:
            self._models, self._blocked = models, blocked
            self._save_disk_cache()
        else:
            fb = DEFAULT_MODEL or FALLBACK_MODEL
            self._models, self._blocked = [{"id": fb, "name": f"{fb} (fallback)", "base_id": fb, "type": "fallback"}], blocked
        return self._models

    # ---- provider interface

    def list_models(self) -> list[dict]:
        try:
            return self.discover_models()
        except Exception as exc:  # noqa: BLE001
            core.log(f"list_models failed: {exc}")
            fb = DEFAULT_MODEL or FALLBACK_MODEL
            return [{"id": fb, "name": f"{fb} (fallback)"}]

    def default_model(self, models: list[dict]) -> str:
        ids = {m["id"] for m in models}
        return DEFAULT_MODEL if DEFAULT_MODEL in ids else models[0]["id"]

    def prepare(self, agent, sid: str, sess: dict) -> bool:
        if not sess.get("model"):
            sess["model"] = self.default_model(self.list_models())
            agent.store.save(sid)
        return True

    def describe(self, sess: dict) -> str:
        quirks = sorted(self.quirks.get(sess.get("model", ""), set()))
        extra = f" · auto-fallbacks: {', '.join(quirks)}" if quirks else ""
        return f"Amazon Bedrock · region `{REGION}` · profile `{PROFILE or 'default'}`{extra}"

    @staticmethod
    def legacy_import(messages: list) -> list:
        """Convert a v1 session (raw Bedrock Converse messages) into the neutral format."""
        out: list[dict] = []
        for m in messages:
            role, content = m.get("role"), m.get("content") or []
            if isinstance(content, str):
                content = [{"text": content}]
            if role == "user":
                texts = []
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    if "toolResult" in b:
                        tr = b["toolResult"]
                        output = "".join(c.get("text", "") for c in tr.get("content", []) if isinstance(c, dict))
                        out.append({"role": "tool", "id": tr.get("toolUseId", ""), "name": "", "output": output, "is_error": tr.get("status") == "error"})
                    elif "text" in b:
                        texts.append(b["text"])
                if texts:
                    out.append({"role": "user", "text": "\n".join(texts)})
            elif role == "assistant":
                text = "".join(b.get("text", "") for b in content if isinstance(b, dict) and "text" in b)
                calls = [
                    {"id": b["toolUse"].get("toolUseId", ""), "name": b["toolUse"].get("name", ""), "args": b["toolUse"].get("input") or {}}
                    for b in content if isinstance(b, dict) and "toolUse" in b
                ]
                out.append({"role": "assistant", "text": text, "tool_calls": calls})
        return out

    # ---- request building

    @staticmethod
    def _caching(model_id: str) -> tuple[bool, bool]:
        mid = model_id.lower()
        claude = "anthropic.claude" in mid
        return claude or "amazon.nova" in mid, claude  # (messages/system caching, tool caching)

    def _messages(self, hist: list[dict], status: bool) -> list[dict]:
        out: list[dict] = []

        def add(role: str, blocks: list[dict]) -> None:
            if not blocks:
                return
            if out and out[-1]["role"] == role:
                out[-1]["content"].extend(blocks)  # Converse needs strictly alternating roles
            else:
                out.append({"role": role, "content": blocks})

        for m in hist:
            role = m.get("role")
            if role == "user":
                add("user", [{"text": m.get("text") or "(empty)"}])
            elif role == "assistant":
                blocks: list[dict] = []
                if (m.get("text") or "").strip():
                    blocks.append({"text": m["text"]})
                for tc in m.get("tool_calls") or []:
                    blocks.append({"toolUse": {"toolUseId": tc["id"], "name": tc["name"], "input": tc.get("args") or {}}})
                add("assistant", blocks)
            elif role == "tool":
                res: dict = {"toolUseId": m["id"], "content": [{"text": (m.get("output") or "(no output)") if status else core.tool_result_text(m)}]}
                if status:
                    res["status"] = "error" if m.get("is_error") else "success"
                add("user", [{"toolResult": res}])
        return out

    def _build(self, model: str, system: str, hist: list[dict], tools: list[dict], quirks: set[str]) -> dict:
        cache_msgs, cache_tools = self._caching(model)
        cache_msgs = cache_msgs and "no_cache" not in quirks
        cache_tools = cache_tools and "no_cache" not in quirks
        status = "anthropic.claude" in model.lower() and "no_status" not in quirks

        messages = self._messages(hist, status)
        system_blocks: list[dict] = [{"text": system}]
        tool_specs: list[dict] = [
            {"toolSpec": {"name": t["name"], "description": t["description"], "inputSchema": {"json": t["parameters"]}}}
            for t in tools
        ]
        if cache_msgs:
            system_blocks.append({"cachePoint": {"type": "default"}})
            if messages and messages[-1]["role"] == "user":
                messages[-1]["content"].append({"cachePoint": {"type": "default"}})
        if cache_tools:
            tool_specs.append({"cachePoint": {"type": "default"}})

        kwargs: dict = {"modelId": model, "messages": messages, "system": system_blocks, "toolConfig": {"tools": tool_specs}}
        if "no_max_tokens" not in quirks:
            kwargs["inferenceConfig"] = {"maxTokens": 4096 if "low_max_tokens" in quirks else MAX_TOKENS}
        return kwargs

    @staticmethod
    def _quirk_for(msg: str, quirks: set[str]) -> str | None:
        low = msg.lower()
        if "cache" in low and "no_cache" not in quirks:
            return "no_cache"
        if any(s in low for s in ("maxtokens", "max_tokens", "max tokens", "maximum tokens", "max_new_tokens")):
            if "low_max_tokens" not in quirks:
                return "low_max_tokens"
            if "no_max_tokens" not in quirks:
                return "no_max_tokens"
        if "status" in low and ("toolresult" in low or "tool result" in low) and "no_status" not in quirks:
            return "no_status"
        if "stream" in low and "tool" in low and "no_stream" not in quirks:
            return "no_stream"
        return None

    # ---- completion

    def complete(self, sess: dict, system: str, hist: list[dict], tools: list[dict], io: core.TurnIO) -> core.TurnResult:
        model = sess["model"]
        quirks = self.quirks.setdefault(model, set())
        attempts = 0
        while True:
            io.emitted = False  # retry only if this attempt has not streamed anything yet
            try:
                runtime = self.clients()[1]
                kwargs = self._build(model, system, hist, tools, quirks)
                if "no_stream" in quirks:
                    return self._converse(runtime, kwargs, io)
                return self._converse_stream(runtime, kwargs, io)
            except core.Cancelled:
                raise
            except (ClientError, BotoCoreError) as exc:
                code, msg = _error_code(exc)
                low = msg.lower()
                if "validation" in code.lower():
                    if any(s in low for s in ("too long", "context length", "context window", "too many input tokens", "input length", "prompt is too long")):
                        raise core.ProviderError(msg, kind="context") from exc
                    if "support tool use" in low and "stream" not in low:
                        raise core.ProviderError(f"`{model}` does not support tool use. Pick another model in the dropdown.") from exc
                    quirk = self._quirk_for(msg, quirks)
                    if quirk and attempts < 6:
                        attempts += 1
                        quirks.add(quirk)
                        core.log(f"{model}: retrying with quirk {quirk} after: {msg}")
                        continue
                if code in RETRYABLE_CODES and not io.emitted and attempts < 4:
                    attempts += 1
                    io.check()
                    time.sleep(min(2 ** attempts, 20))
                    continue
                raise core.ProviderError(_hint(code, msg)) from exc

    @staticmethod
    def _usage(u: dict) -> dict:
        return {
            "input": u.get("inputTokens", 0), "output": u.get("outputTokens", 0),
            "cache_read": u.get("cacheReadInputTokens", 0), "cache_write": u.get("cacheWriteInputTokens", 0),
        }

    @staticmethod
    def _stop(reason: str | None) -> str:
        return {"tool_use": "tool_use", "max_tokens": "max_tokens", "content_filtered": "refusal", "guardrail_intervened": "refusal"}.get(reason or "", "end_turn")

    def _converse_stream(self, runtime, kwargs: dict, io: core.TurnIO) -> core.TurnResult:
        resp = runtime.converse_stream(**kwargs)
        stream = resp.get("stream")
        text: list[str] = []
        tools: dict[int, dict] = {}
        result = core.TurnResult()
        try:
            for event in stream or []:
                io.check()
                if "contentBlockStart" in event:
                    ev = event["contentBlockStart"]
                    tu = (ev.get("start") or {}).get("toolUse")
                    if tu:
                        tools[ev.get("contentBlockIndex", len(tools))] = {"id": tu.get("toolUseId"), "name": tu.get("name", ""), "raw": ""}
                elif "contentBlockDelta" in event:
                    ev = event["contentBlockDelta"]
                    delta = ev.get("delta") or {}
                    if "text" in delta:
                        text.append(delta["text"])
                        io.text(delta["text"])
                    elif "toolUse" in delta:
                        idx = ev.get("contentBlockIndex", 0)
                        tools.setdefault(idx, {"id": None, "name": "", "raw": ""})["raw"] += delta["toolUse"].get("input", "")
                    elif "reasoningContent" in delta:
                        io.thought((delta["reasoningContent"] or {}).get("text", ""))
                elif "messageStop" in event:
                    result.stop = self._stop(event["messageStop"].get("stopReason"))
                elif "metadata" in event:
                    result.usage = self._usage(event["metadata"].get("usage") or {})
        finally:
            if io.cancelled and stream is not None:
                try:
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass
        result.text = "".join(text)
        for idx in sorted(tools):
            t = tools[idx]
            args, err = core.parse_tool_args(t["raw"])
            result.tool_calls.append(core.ToolCall(t["id"] or f"tooluse_{uuid.uuid4().hex[:20]}", t["name"], args, err))
        return result

    def _converse(self, runtime, kwargs: dict, io: core.TurnIO) -> core.TurnResult:
        resp = runtime.converse(**kwargs)
        io.check()
        result = core.TurnResult(stop=self._stop(resp.get("stopReason")), usage=self._usage(resp.get("usage") or {}))
        text: list[str] = []
        for b in ((resp.get("output") or {}).get("message") or {}).get("content") or []:
            if "text" in b:
                text.append(b["text"])
                io.text(b["text"])
            elif "reasoningContent" in b:
                io.thought(((b["reasoningContent"] or {}).get("reasoningText") or {}).get("text", ""))
            elif "toolUse" in b:
                tu = b["toolUse"]
                args = tu.get("input")
                ok = isinstance(args, dict)
                result.tool_calls.append(core.ToolCall(
                    tu.get("toolUseId") or f"tooluse_{uuid.uuid4().hex[:20]}", tu.get("name", ""),
                    args if ok else None, None if ok else "tool arguments must be a JSON object; nothing was executed",
                ))
        result.text = "".join(text)
        return result

    # ---- slash commands

    def handle_command(self, agent, sid: str, sess: dict, cmd: str, args: list[str]) -> bool:
        if cmd == "/credits":
            core.notify_chunk(sid, fetch_aws_credits())
            return True
        if cmd == "/model-list":
            probe = "--probe" in [a.lower() for a in args]
            if probe:
                core.notify_chunk(sid, "Probing every model with a 1-token request, this can take a moment...\n")
            models = self.discover_models(force=True, probe=probe)
            mode = "probed" if probe else "availability-filtered"
            msg = (
                f"### Available Bedrock models in `{REGION}` ({mode}, {len(models)} total)\n"
                "```text\n" + "\n".join(f"{m['id']}  # {m['name']}" for m in models) + "\n```\n"
            )
            if self._blocked:
                msg += (
                    f"\n### Filtered out / unavailable ({len(self._blocked)} total)\n"
                    "```text\n" + "\n".join(f"{m['id']}  # {m['name']} [{m['status']}]" for m in self._blocked) + "\n```\n"
                )
            if self._discovery_error:
                msg += f"\n**Discovery problem:** {self._discovery_error}\n"
            core.notify_chunk(sid, msg)
            return True
        if cmd == "/refresh":
            try:
                MODEL_CACHE_PATH.unlink(missing_ok=True)
            except OSError:
                pass
            self.quirks.clear()
            models = self.discover_models(force=True)
            note = f"\n**Discovery problem:** {self._discovery_error}\n" if self._discovery_error else ""
            core.notify_chunk(
                sid,
                f"Refreshed the Bedrock catalog: **{len(models)}** available model(s) in `{REGION}`.\n"
                f"*(Open a new thread to update the model dropdown.)*\n{note}",
            )
            return True
        return False


# --------------------------------------------------------------------------- /credits


def _fmt_money(amount_obj: dict | None) -> str:
    if not amount_obj:
        return "—"
    code = amount_obj.get("currencyCode", "USD")
    raw = str(amount_obj.get("currencyAmount", "0"))
    try:
        return f"{abs(float(raw)):,.2f} {code}"
    except ValueError:
        return f"{raw} {code}"


def fetch_aws_credits() -> str:
    """Query AWS Billing GetCredits using AWS_BILLING_PROFILE / AWS_BILLING_ACCOUNT_ID if set."""
    account_id = BILLING_ACCOUNT_ID or "?"
    try:
        billing_session = boto3.Session(profile_name=BILLING_PROFILE, region_name="us-east-1")
        account_id = BILLING_ACCOUNT_ID or billing_session.client("sts").get_caller_identity()["Account"]
        billing = billing_session.client("billing", region_name="us-east-1")  # Billing is global, hosted in us-east-1
        if not hasattr(billing, "get_credits"):
            return (
                "**Your `boto3` version is too old for `billing.get_credits`.**\n"
                "Upgrade it with `uv pip install -U boto3` (or `pip install -U boto3`) and restart Zed.\n"
            )
        now = datetime.now(timezone.utc)
        resp = billing.get_credits(accountId=account_id, startDate=now - timedelta(days=364), endDate=now)
        credits = resp.get("credits") or []
    except (BotoCoreError, ClientError) as exc:
        code, msg = _error_code(exc)
        return (
            f"**Failed to fetch AWS credits:** {_hint(code, msg)}\n\n"
            "Check `AWS_BILLING_PROFILE` / `AWS_BILLING_ACCOUNT_ID`, IAM `billing:GetCredits`, "
            "and SCP `p-076sjv4n` in `us-east-1`.\n"
        )

    if not credits:
        return f"No AWS credits found for account `{account_id}`.\n"

    lines = [
        f"### AWS credits for account `{account_id}`\n",
        "| Description | Type | Initial | Remaining | Est. remaining | Expires | Status |",
        "|---|---|---|---|---|---|---|",
    ]
    total_rem = total_est = 0.0
    currency = "USD"
    for c in credits:
        desc = (c.get("description") or c.get("creditId") or "Credit").replace("|", "/")
        rem_obj = c.get("remainingAmount")
        est_obj = c.get("estimatedAmount") or rem_obj
        end_dt = c.get("endDate")
        exp = end_dt.strftime("%Y-%m-%d") if isinstance(end_dt, datetime) else str(end_dt or "—")
        status = c.get("creditStatus", "—")
        if rem_obj:
            currency = rem_obj.get("currencyCode", currency)
            try:
                if status == "ENABLED":
                    total_rem += abs(float(rem_obj.get("currencyAmount", 0)))
                    total_est += abs(float((est_obj or rem_obj).get("currencyAmount", 0)))
            except ValueError:
                pass
        lines.append(
            f"| {desc} | {c.get('creditType', '—')} | {_fmt_money(c.get('initialAmount'))} | "
            f"{_fmt_money(rem_obj)} | {_fmt_money(est_obj)} | {exp} | {status} |"
        )
    lines.append(
        f"\n**Total active remaining:** `{total_rem:,.2f} {currency}` "
        f"(**est. after open bills:** `{total_est:,.2f} {currency}`)\n"
    )
    return "\n".join(lines)


def main() -> None:
    core.AcpAgent(BedrockProvider()).serve()


if __name__ == "__main__":
    main()
