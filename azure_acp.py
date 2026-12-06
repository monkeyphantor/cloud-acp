#!/usr/bin/env python3
"""Microsoft Azure / Foundry ACP agent for Zed.

Needs acp_core.py in the same directory, plus `openai` and `azure-identity`.
Signs in with AzureCliCredential (`az login`), which avoids the device-code
flow that Security Defaults often block.

Features: automatic discovery of Azure OpenAI / Foundry accounts and
deployments, auto-provisioning of a Foundry resource, /models, /deploy (by partial name, quota-aware),
/undeploy, /provision, /tenant, /refresh, /logout, cached bearer tokens,
usage tracking, reasoning shown as thoughts in Zed, plus the shared core
features (see acp_core.py).

Environment variables:
  AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_DEPLOYMENTS   skip discovery: fixed endpoint and comma list of deployments
  AZURE_OPENAI_API_KEY                                API key for that endpoint (otherwise Entra ID / listKeys)
  AZURE_TENANT_ID                                     force a tenant
  AZURE_LOCATION / AZURE_RESOURCE_GROUP / AZURE_ACCOUNT_NAME   defaults for /provision
  AZURE_MAX_TOKENS                                    max output tokens per response (default: model default)
  AZURE_ORG_NAME / AZURE_COUNTRY_CODE / AZURE_INDUSTRY   provider data for Claude deployments (see /profile)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import acp_core as core  # noqa: E402  (also extends PATH so `az` is found when Zed starts from the Dock)

from azure.core.exceptions import ClientAuthenticationError  # noqa: E402
from azure.identity import AzureCliCredential, get_bearer_token_provider  # noqa: E402
import openai  # noqa: E402
from openai import OpenAI  # noqa: E402

CACHE_DIR = Path.home() / ".config" / "zed" / "Azure" / "azure_acp_cache"
DISCOVERY_CACHE_PATH = CACHE_DIR / "discovery.json"
TENANT_CACHE_PATH = CACHE_DIR / "tenant.json"
SESSIONS_DIR = CACHE_DIR / "sessions"

ENV_ENDPOINT = (os.environ.get("AZURE_OPENAI_ENDPOINT") or "").strip().rstrip("/")
ENV_API_KEY = (os.environ.get("AZURE_OPENAI_API_KEY") or "").strip()
ENV_DEPLOYMENTS = (os.environ.get("AZURE_OPENAI_DEPLOYMENTS") or "").strip()
ENV_TENANT_ID = (os.environ.get("AZURE_TENANT_ID") or "").strip() or None
DEFAULT_LOCATION = (os.environ.get("AZURE_LOCATION") or "swedencentral").strip()
DEFAULT_RG = (os.environ.get("AZURE_RESOURCE_GROUP") or "zed-azure-acp-rg").strip()
DEFAULT_ACCOUNT_NAME = (os.environ.get("AZURE_ACCOUNT_NAME") or "").strip()
MAX_TOKENS = core.env_int("AZURE_MAX_TOKENS", 0)

ARM_API_VERSION = "2025-06-01"
# Deployments need the newer API: older versions silently drop `modelProviderData`,
# which Anthropic (Claude) deployments require.
DEPLOY_API_VERSION = "2025-10-01-preview"
ARM_SCOPE = "https://management.azure.com/.default"
AI_SCOPE = "https://cognitiveservices.azure.com/.default"
DEPLOYABLE_SKUS = ("GlobalStandard", "DataZoneStandard", "Standard")
KNOWN_SKUS = {s.lower(): s for s in (*DEPLOYABLE_SKUS, "DeveloperTier", "ProvisionedManaged", "GlobalProvisionedManaged", "DataZoneProvisionedManaged")}
NON_CHAT_RE = re.compile(r"embed|rerank|whisper|tts|transcri|audio|realtime|image|flux|ocr|document|parse|sora|live|router|decision", re.I)
PROFILE_PATH = CACHE_DIR / "deploy_profile.json"
DEFAULT_INDUSTRY = (os.environ.get("AZURE_INDUSTRY") or "technology").strip()
PENDING = "pending-login"

_CREDENTIAL: AzureCliCredential | None = None
_CLIENT_CACHE: dict[str, OpenAI] = {}
_AUTH_LOCK = threading.RLock()


# --------------------------------------------------------------------------- auth & caches


def reset_auth() -> None:
    global _CREDENTIAL
    with _AUTH_LOCK:
        _CREDENTIAL = None
        _CLIENT_CACHE.clear()


def build_base_url(endpoint: str) -> str:
    ep = endpoint.strip().rstrip("/")
    return "" if not ep else (f"{ep}/" if ep.endswith("/openai/v1") else f"{ep}/openai/v1/")


def find_az_cli() -> str | None:
    return next((c for c in (shutil.which("az"), "/opt/homebrew/bin/az", "/usr/local/bin/az") if c and Path(c).is_file()), None)


def detect_tenant_from_az_cli() -> str | None:
    if not (az := find_az_cli()):
        return None
    try:
        proc = subprocess.run(
            [az, "account", "list", "--output", "json"],
            capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL,
        )
        if proc.returncode != 0:
            return None
        accounts = json.loads(proc.stdout or "[]")
        enabled = [a for a in accounts if isinstance(a, dict) and a.get("state") == "Enabled" and a.get("tenantId")]
        chosen = next((a for a in enabled if a.get("isDefault")), None) or (enabled[0] if enabled else None)
        return chosen.get("tenantId") if chosen else None
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None


def save_active_tenant(tid: str) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    TENANT_CACHE_PATH.write_text(json.dumps({"tenant_id": tid}, indent=2), encoding="utf-8")


def load_active_tenant() -> str | None:
    if ENV_TENANT_ID:
        return ENV_TENANT_ID
    if TENANT_CACHE_PATH.is_file():
        try:
            if tid := json.loads(TENANT_CACHE_PATH.read_text(encoding="utf-8")).get("tenant_id"):
                return tid
        except (OSError, json.JSONDecodeError, AttributeError):
            pass
    if detected := detect_tenant_from_az_cli():
        save_active_tenant(detected)
        return detected
    return None


def load_discovery_cache() -> dict:
    if ENV_ENDPOINT and ENV_DEPLOYMENTS:
        models = [
            {"id": f"{ENV_ENDPOINT}|{d.strip()}", "name": d.strip(), "endpoint": ENV_ENDPOINT, "deployment": d.strip(), "account_id": ""}
            for d in ENV_DEPLOYMENTS.split(",") if d.strip()
        ]
        return {"accounts": [], "models": models}
    if DISCOVERY_CACHE_PATH.is_file():
        try:
            data = json.loads(DISCOVERY_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {"accounts": data.get("accounts") or [], "models": data.get("models") or []}
            if isinstance(data, list):
                return {"accounts": [], "models": data}
        except (OSError, json.JSONDecodeError):
            pass
    return {"accounts": [], "models": []}


def save_discovery_cache(accounts: list[dict], models: list[dict]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    DISCOVERY_CACHE_PATH.write_text(json.dumps({"accounts": accounts, "models": models}, indent=2), encoding="utf-8")


def get_credential(force_new: bool = False, tenant_override: str | None = None) -> AzureCliCredential:
    global _CREDENTIAL
    with _AUTH_LOCK:
        if _CREDENTIAL is not None and not force_new and not tenant_override:
            return _CREDENTIAL
        tid = tenant_override or load_active_tenant()
        kw: dict = {"additionally_allowed_tenants": ["*"], "process_timeout": 30}
        if tid:
            kw["tenant_id"] = tid
        _CREDENTIAL = AzureCliCredential(**kw)
        _CLIENT_CACHE.clear()
        return _CREDENTIAL


def arm_token(cred: AzureCliCredential, tenant_id: str | None = None) -> str:
    tid = tenant_id or load_active_tenant()
    return (cred.get_token(ARM_SCOPE, tenant_id=tid) if tid else cred.get_token(ARM_SCOPE)).token


# --------------------------------------------------------------------------- ARM


def arm_request(token: str, method: str, path: str, body: dict | None = None) -> dict:
    url = path if path.startswith("https://") else f"https://management.azure.com{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8").strip()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        err = exc.read().decode("utf-8", errors="replace")
        try:
            err = json.loads(err).get("error", {}).get("message") or err
        except (json.JSONDecodeError, AttributeError):
            pass
        raise RuntimeError(f"ARM {method} {exc.code}: {err}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"ARM {method} failed: {exc.reason}") from exc


def list_subscriptions(token: str) -> list[dict]:
    return arm_request(token, "GET", "/subscriptions?api-version=2022-12-01").get("value", [])


def list_tenants(token: str) -> list[dict]:
    return arm_request(token, "GET", "/tenants?api-version=2022-12-01").get("value", [])


def resolve_arm_token_and_subs(cred: AzureCliCredential, sid: str | None = None) -> tuple[str, list[dict]]:
    active_tid = load_active_tenant()
    token = arm_token(cred, active_tid)
    if subs := list_subscriptions(token):
        return token, subs
    try:
        tenants = list_tenants(token)
    except RuntimeError:
        return token, []
    for t in tenants:
        tid = t.get("tenantId")
        if not tid or tid == active_tid:
            continue
        try:
            t_token = arm_token(cred, tid)
            if t_subs := list_subscriptions(t_token):
                save_active_tenant(tid)
                if sid:
                    core.notify_chunk(sid, f"Switched to Azure tenant **`{t.get('displayName') or tid}`** (`{tid}`).\n")
                return t_token, t_subs
        except Exception:  # noqa: BLE001 - try the next tenant
            continue
    return token, []


def provision_foundry_resource(
    cred: AzureCliCredential, sid: str, location: str = DEFAULT_LOCATION,
    rg_name: str = DEFAULT_RG, account_name: str = DEFAULT_ACCOUNT_NAME,
) -> dict | None:
    token, subs = resolve_arm_token_and_subs(cred, sid)
    if not subs:
        core.notify_chunk(sid, "\nNo Azure subscriptions found. Run `az login` in your terminal, then `/refresh`.\n")
        return None
    sub = next((s for s in subs if s.get("state") == "Enabled"), subs[0])
    sub_id, acc_name = sub["subscriptionId"], account_name or f"zed-foundry-{uuid.uuid4().hex[:8]}"
    core.notify_chunk(sid, f"Creating Foundry resource **`{acc_name}`** in `{location}` (resource group `{rg_name}`)...\n")
    try:
        arm_request(token, "POST", f"/subscriptions/{sub_id}/providers/Microsoft.CognitiveServices/register?api-version=2021-04-01")
    except RuntimeError:
        pass
    arm_request(token, "PUT", f"/subscriptions/{sub_id}/resourcegroups/{rg_name}?api-version=2021-04-01", body={"location": location})
    acc_path = f"/subscriptions/{sub_id}/resourceGroups/{rg_name}/providers/Microsoft.CognitiveServices/accounts/{acc_name}?api-version={ARM_API_VERSION}"
    payload = {
        "location": location, "kind": "AIServices", "sku": {"name": "S0"},
        "properties": {"customSubDomainName": acc_name, "publicNetworkAccess": "Enabled"},
    }
    created = arm_request(token, "PUT", acc_path, body=payload)
    state = ""
    for _ in range(60):
        state = (created.get("properties") or {}).get("provisioningState", "")
        if state == "Succeeded":
            break
        if state in ("Failed", "Canceled"):
            raise RuntimeError(f"Foundry provisioning ended in state: {state}")
        time.sleep(3)
        created = arm_request(token, "GET", acc_path)
    if state != "Succeeded":
        raise RuntimeError(f"Foundry provisioning is still `{state or 'pending'}` after 3 minutes. Run `/refresh` in a minute.")
    ep = (created.get("properties") or {}).get("endpoint", "").rstrip("/")
    acc_info = {
        "id": created.get("id", ""), "name": created.get("name", acc_name), "endpoint": ep,
        "location": created.get("location", location), "kind": created.get("kind", "AIServices"),
    }
    core.notify_chunk(sid, f"Created Foundry resource **`{acc_info['name']}`** (`{ep}`).\n")
    return acc_info


def discover_azure_resources(cred: AzureCliCredential, sid: str | None = None) -> tuple[list[dict], list[dict]]:
    token, subs = resolve_arm_token_and_subs(cred, sid)
    accounts_out, models_out = [], []
    for sub in subs:
        sub_id = sub.get("subscriptionId")
        if not sub_id or sub.get("state", "Enabled") != "Enabled":
            continue
        try:
            accounts = arm_request(
                token, "GET",
                f"/subscriptions/{sub_id}/providers/Microsoft.CognitiveServices/accounts?api-version={ARM_API_VERSION}",
            ).get("value", [])
        except RuntimeError:
            continue
        for acc in accounts:
            if acc.get("kind") not in ("OpenAI", "AIServices"):
                continue
            ep = (acc.get("properties") or {}).get("endpoint", "").rstrip("/")
            acc_id, acc_name = acc.get("id", ""), acc.get("name", "azure")
            if not ep or not acc_id:
                continue
            accounts_out.append({"id": acc_id, "name": acc_name, "endpoint": ep, "location": acc.get("location", ""), "kind": acc.get("kind", "")})
            try:
                deps = arm_request(token, "GET", f"{acc_id}/deployments?api-version={ARM_API_VERSION}").get("value", [])
            except RuntimeError:
                deps = []
            for d in deps:
                if dep_name := d.get("name"):
                    models_out.append({
                        "id": f"{ep}|{dep_name}", "name": f"{dep_name} ({acc_name})",
                        "endpoint": ep, "deployment": dep_name, "account_id": acc_id,
                    })
    if accounts_out or models_out:
        save_discovery_cache(accounts_out, models_out)
    return accounts_out, models_out


# --------------------------------------------------------------------------- deploy helpers

_CATALOG_CACHE: dict[str, tuple[float, list[dict]]] = {}
CATALOG_TTL = 600


def arm_get_all(token: str, path: str) -> list[dict]:
    out, next_url = [], path
    while next_url:
        page = arm_request(token, "GET", next_url)
        out.extend(page.get("value", []))
        next_url = page.get("nextLink")
    return out


def list_account_models(cred: AzureCliCredential, account_id: str, fresh: bool = False) -> list[dict]:
    hit = _CATALOG_CACHE.get(account_id)
    if hit and not fresh and time.time() - hit[0] < CATALOG_TTL:
        return hit[1]
    models = arm_get_all(arm_token(cred), f"{account_id}/models?api-version={ARM_API_VERSION}")
    _CATALOG_CACHE[account_id] = (time.time(), models)
    return models


def list_deployments(token: str, account_id: str) -> list[dict]:
    return arm_get_all(token, f"{account_id}/deployments?api-version={ARM_API_VERSION}")


def free_quota(token: str, account: dict) -> dict[str, int]:
    """usageName -> free capacity units in the account's region."""
    sub_id = account["id"].split("/")[2]
    path = (f"/subscriptions/{sub_id}/providers/Microsoft.CognitiveServices/locations/"
            f"{account.get('location') or DEFAULT_LOCATION}/usages?api-version={ARM_API_VERSION}")
    out: dict[str, int] = {}
    for u in arm_get_all(token, path):
        name = (u.get("name") or {}).get("value")
        if name:
            out[name] = int((u.get("limit") or 0) - (u.get("currentValue") or 0))
    return out


def is_chat_model(entry: dict) -> bool:
    caps = entry.get("capabilities") or {}
    return str(caps.get("chatCompletion", "")).lower() == "true" and not NON_CHAT_RE.search(entry.get("name", ""))


def is_retired(entry: dict) -> bool:
    if entry.get("lifecycleStatus") == "Deprecated":
        return True
    retire = (entry.get("deprecation") or {}).get("inference") or ""
    return bool(retire) and retire < time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _version_key(entry: dict) -> tuple:
    status_rank = {"GenerallyAvailable": 3, "Preview": 2, "Legacy": 1}.get(entry.get("lifecycleStatus", ""), 0)
    parts = tuple(int(p) if p.isdigit() else 0 for p in re.split(r"[^0-9]+", str(entry.get("version") or "")) if p)
    return (bool(entry.get("isDefaultVersion")), status_rank, parts)


def resolve_model(query: str, catalog: list[dict]) -> tuple[dict | None, list[str]]:
    """Map what the user typed to one catalog entry. Returns (entry, candidate_names_if_ambiguous)."""
    usable = [m for m in catalog if m.get("name") and m.get("skus") and not is_retired(m)]
    q, qn = query.strip().lower(), _norm(query)
    tokens = [_norm(t) for t in re.split(r"[\s_]+", query) if _norm(t)]
    names = sorted({m["name"] for m in usable})
    chat = {m["name"] for m in usable if is_chat_model(m)}
    tiers = (
        [n for n in names if n.lower() == q],
        [n for n in names if _norm(n) == qn],
        [n for n in names if _norm(n).startswith(qn)],
        [n for n in names if all(t in _norm(n) for t in tokens)],
    )
    for hits in tiers:
        if not hits:
            continue
        # prefer chat models when the query is fuzzy (e.g. "gpt-5" should not pick an audio model)
        hits = [n for n in hits if n in chat] or hits
        if len(hits) > 1:
            # the shortest name wins when it is a prefix of every other hit ("gpt-4.1" vs "gpt-4.1-mini")
            shortest = min(hits, key=len)
            if all(_norm(h).startswith(_norm(shortest)) for h in hits):
                hits = [shortest]
            elif len({re.sub(r"\d", "", _norm(h)) for h in hits}) == 1:
                # same family, different generations ("haiku" -> claude-haiku-4-5 / -5-5): take the newest
                hits = [max(hits, key=lambda h: [int(x) for x in re.findall(r"\d+", h)])]
            else:
                return None, hits
        name = hits[0]
        versions = [m for m in usable if m["name"] == name]
        return max(versions, key=_version_key), []
    return None, []


def plan_sku(entry: dict, quota: dict[str, int], req_sku: str | None, req_cap: int | None) -> list[tuple[str, int]] | str:
    """SKUs worth trying, best first, each with a capacity that fits its free quota; or an error string."""
    # skip SKU entries metered against fine-tuning quota: they don't deploy base models
    offered = [s for s in entry.get("skus") or [] if "finetune" not in (s.get("usageName") or "").lower()]
    if not offered:
        return f"`{entry['name']}` is only offered for fine-tuning on this account, not as a ready-to-use deployment."
    if req_sku:
        skus = [s for s in offered if s.get("name", "").lower() == req_sku.lower()]
        if not skus:
            avail = ", ".join(s.get("name", "") for s in offered)
            return f"SKU `{req_sku}` is not offered for `{entry['name']}` (offered: {avail})."
    else:
        skus = sorted((s for s in offered if s.get("name") in DEPLOYABLE_SKUS), key=lambda s: DEPLOYABLE_SKUS.index(s["name"]))
    plans, tried = [], []
    for s in skus:
        cap_cfg = s.get("capacity") or {}
        default = int(cap_cfg.get("default") or cap_cfg.get("minimum") or 10)
        free = quota.get(s.get("usageName", ""))
        if free is None:  # quota counter names don't always match the catalog; let ARM decide
            free = default
        tried.append(f"{s['name']}: {max(free, 0)} free")
        if free <= 0:
            continue
        cap = min(req_cap or default, free, int(cap_cfg.get("maximum") or 10**9))
        plans.append((s["name"], max(int(cap_cfg.get("minimum") or 1), cap)))
    return plans or (f"No quota for `{entry['name']}` in this region ({'; '.join(tried) or 'no standard SKU'}). "
                     "Request quota in the Foundry portal (Management → Quota) or pick another model.")


def explain_arm_error(msg: str) -> tuple[str, bool]:
    """Return (friendly message, worth trying another SKU)."""
    low = msg.lower()
    if "paidpurchasewithfreesubscription" in low or "can't be purchased using a free subscription" in low:
        return ("this is a Marketplace model, and Marketplace plans can't be bought on a free Azure subscription. "
                "Upgrade the subscription to pay-as-you-go, or use a model sold directly by Azure "
                "(OpenAI, gpt-oss, DeepSeek, Kimi, Phi, Llama-3.3, …)."), False
    if "quota" in low or ("sku" in low and "not supported" in low):
        return msg, True
    return msg, False


def load_provider_profile() -> dict:
    prof: dict = {}
    if PROFILE_PATH.is_file():
        try:
            prof = json.loads(PROFILE_PATH.read_text(encoding="utf-8")) or {}
        except (OSError, json.JSONDecodeError):
            prof = {}
    for key, env in (("organizationName", "AZURE_ORG_NAME"), ("countryCode", "AZURE_COUNTRY_CODE"), ("industry", "AZURE_INDUSTRY")):
        if os.environ.get(env):
            prof[key] = os.environ[env].strip()
    return prof


def provider_data(token: str) -> dict:
    """modelProviderData required by Anthropic deployments; missing fields are filled from the tenant."""
    prof = load_provider_profile()
    if not (prof.get("organizationName") and prof.get("countryCode")):
        tid = load_active_tenant()
        try:
            tenant = next((t for t in list_tenants(token) if t.get("tenantId") == tid), None) or {}
        except RuntimeError:
            tenant = {}
        prof.setdefault("countryCode", tenant.get("countryCode") or "US")
        prof.setdefault("organizationName", tenant.get("displayName") or "Individual")
    prof.setdefault("industry", DEFAULT_INDUSTRY)
    return {k: prof[k] for k in ("industry", "organizationName", "countryCode")}


def wait_for_deployment(token: str, dep_path: str, sid: str, timeout: int = 300) -> str:
    deadline, state = time.time() + timeout, ""
    while time.time() < deadline:
        state = (arm_request(token, "GET", dep_path).get("properties") or {}).get("provisioningState", "")
        if state in ("Succeeded", "Failed", "Canceled"):
            return state
        time.sleep(4)
    return state or "Unknown"


def deploy_one(cred: AzureCliCredential, acc: dict, sid: str, query: str, opts: dict,
               existing: list[dict], quota: dict[str, int]) -> str | None:
    """Deploy (or reuse) one model. Returns the deployment name on success."""
    entry, candidates = resolve_model(query, list_account_models(cred, acc["id"]))
    if not entry:
        if candidates:
            core.notify_chunk(sid, f"`{query}` is ambiguous: {', '.join(f'`{c}`' for c in candidates[:12])}. Be more specific.\n")
        else:
            core.notify_chunk(sid, f"No model matching `{query}` on `{acc['name']}`. Try `/models {query[:5]}`.\n")
        return None
    model_name, fmt = entry["name"], entry.get("format", "OpenAI")
    dep_name = opts.get("name") or re.sub(r"[^a-z0-9._-]", "-", model_name.lower())[:64]
    same = next((d for d in existing if (d.get("properties") or {}).get("model", {}).get("name", "").lower() == model_name.lower()), None)
    if same and not opts.get("name") and not opts.get("sku") and not opts.get("capacity"):
        core.notify_chunk(sid, f"`{model_name}` is already deployed as **`{same['name']}`**.\n")
        return same["name"]
    plan = plan_sku(entry, quota, opts.get("sku"), opts.get("capacity"))
    if isinstance(plan, str):
        core.notify_chunk(sid, f"**{model_name}:** {plan}\n")
        return None
    token = arm_token(cred)
    props: dict = {"model": {"format": fmt, "name": model_name, **({"version": entry["version"]} if entry.get("version") else {})}}
    if fmt == "Anthropic":
        props["modelProviderData"] = provider_data(token)
    dep_path = f"{acc['id']}/deployments/{dep_name}?api-version={DEPLOY_API_VERSION}"
    core.notify_chunk(sid, f"Deploying **`{model_name}`** v{entry.get('version', '?')} as `{dep_name}`…\n")
    for i, (sku_name, capacity) in enumerate(plan):
        try:
            arm_request(token, "PUT", dep_path, body={"sku": {"name": sku_name, "capacity": capacity}, "properties": props})
            break
        except RuntimeError as exc:
            msg, retry = explain_arm_error(str(exc))
            if retry and i + 1 < len(plan):
                continue
            core.notify_chunk(sid, f"**{model_name} failed:** {msg}\n")
            return None
    state = wait_for_deployment(token, dep_path, sid)
    if state != "Succeeded":
        core.notify_chunk(sid, f"**{model_name}:** deployment is `{state}`. Check again with `/refresh`.\n")
        return dep_name if state not in ("Failed", "Canceled") else None
    quota_key = next((s.get("usageName") for s in entry.get("skus") or [] if s.get("name") == sku_name), None)
    if quota_key in quota:
        quota[quota_key] -= capacity
    core.notify_chunk(sid, f"Deployed **`{dep_name}`** ({sku_name}, capacity {capacity}).\n")
    return dep_name


def parse_deploy_args(args: list[str]) -> tuple[list[str], dict]:
    """`/deploy <model> [<model> ...] [sku] [capacity] [name=<deployment>]`, in any order."""
    models, opts = [], {}
    it = iter(args)
    for a in it:
        low = a.lower()
        if low in ("--name", "-n"):
            opts["name"] = next(it, "")
        elif low.startswith(("name=", "--name=")):
            opts["name"] = a.split("=", 1)[1]
        elif low.startswith(("sku=", "--sku=")):
            opts["sku"] = a.split("=", 1)[1]
        elif low.startswith(("capacity=", "cap=", "--capacity=")):
            opts["capacity"] = int(a.split("=", 1)[1]) if a.split("=", 1)[1].isdigit() else None
        elif low in KNOWN_SKUS:
            opts["sku"] = KNOWN_SKUS[low]
        elif a.isdigit():
            opts["capacity"] = int(a)
        else:
            models.extend(m for m in a.split(",") if m)
    return models, opts


def get_primary_account(sid: str) -> dict | None:
    if accounts := load_discovery_cache()["accounts"]:
        return accounts[0]
    cred = get_credential()
    accounts, _ = discover_azure_resources(cred, sid)
    if accounts:
        return accounts[0]
    if created := provision_foundry_resource(cred, sid):
        save_discovery_cache([created], [])
        return created
    return None


def get_openai_client(endpoint: str) -> OpenAI:
    with _AUTH_LOCK:
        if endpoint in _CLIENT_CACHE:
            return _CLIENT_CACHE[endpoint]
        base_url = build_base_url(endpoint)
        common = {"base_url": base_url, "max_retries": 5, "timeout": 300.0}
        if ENV_API_KEY and (not ENV_ENDPOINT or endpoint == ENV_ENDPOINT):
            client = OpenAI(api_key=ENV_API_KEY, **common)
        else:
            cred, api_key = get_credential(), None
            acc = next((a for a in load_discovery_cache()["accounts"] if a.get("endpoint") == endpoint), None)
            if acc and acc.get("id"):
                try:
                    keys = arm_request(arm_token(cred), "POST", f"{acc['id']}/listKeys?api-version={ARM_API_VERSION}")
                    api_key = keys.get("key1") or keys.get("key2")
                except Exception:  # noqa: BLE001 - keys may be disabled; fall back to Entra ID
                    api_key = None
            if api_key:
                client = OpenAI(api_key=api_key, **common)
            else:
                # The credential already carries the tenant; this provider caches tokens until they expire
                # (the old per-request lambda ran `az account get-access-token` on every call).
                client = OpenAI(api_key=get_bearer_token_provider(cred, AI_SCOPE), **common)
        _CLIENT_CACHE[endpoint] = client
        return client


# --------------------------------------------------------------------------- provider


class AzureProvider:
    label = "Azure"
    name = "azure"
    version = "2.0.0"
    sessions_dir = SESSIONS_DIR
    commands = [
        {"name": "models", "description": "List deployable chat models with quota status", "input": {"hint": "[all] [filter]"}},
        {"name": "deploy", "description": "Deploy one or more models by name and switch to it", "input": {"hint": "<model> [more models…]"}},
        {"name": "profile", "description": "Show or set org/country/industry used for Claude deployments", "input": {"hint": "[org=… country=… industry=…]"}},
        {"name": "undeploy", "description": "Delete a model deployment", "input": {"hint": "<deployment_name>"}},
        {"name": "provision", "description": "Create a new Foundry resource", "input": {"hint": "[location] [name]"}},
        {"name": "tenant", "description": "List or switch Azure tenant", "input": {"hint": "[tenant_id]"}},
        {"name": "refresh", "description": "Re-scan Azure accounts and deployments"},
        {"name": "logout", "description": "Clear cached Azure tenant and discovery data"},
    ]
    help_lines = [
        "- `/models [all] [filter]`: chat models on the primary account, with quota status",
        "- `/deploy <model> [more…] [sku] [capacity] [name=x]`: deploy by (partial) name; SKU, capacity and version are picked automatically",
        "- `/profile [org=… country=… industry=…]`: details Azure requires for Claude deployments",
        "- `/undeploy <name>`: delete a deployment",
        "- `/provision [location] [name]`: create a Foundry resource",
        "- `/tenant [tenant_id]`: list or switch tenant",
        "- `/refresh`: re-scan accounts and deployments",
        "- `/logout`: clear cached tenant and discovery data",
    ]

    def __init__(self) -> None:
        self.quirks: dict[str, set[str]] = {}

    # ---- models

    def list_models(self) -> list[dict]:
        models = load_discovery_cache()["models"]
        return [{"id": m["id"], "name": m["name"]} for m in models] or [
            {"id": PENDING, "name": "Connect with Azure CLI (send a message)"}
        ]

    def default_model(self, models: list[dict]) -> str:
        return models[0]["id"]

    def describe(self, sess: dict) -> str:
        model = sess.get("model", "")
        endpoint = model.split("|", 1)[0] if "|" in model else "not connected"
        quirks = sorted(self.quirks.get(model, set()))
        extra = f" · auto-fallbacks: {', '.join(quirks)}" if quirks else ""
        return f"Azure OpenAI / Foundry · endpoint `{endpoint}` · tenant `{load_active_tenant() or 'default'}`{extra}"

    def ensure_ready(self, agent, sid: str, sess: dict, force_refresh: bool = False) -> tuple[str, str] | None:
        if not force_refresh and "|" in (sess.get("model") or ""):
            endpoint, deployment = sess["model"].split("|", 1)
            return endpoint, deployment
        try:
            cred = get_credential(force_new=force_refresh)
            core.notify_chunk(sid, "Discovering Azure OpenAI / Foundry resources via Azure CLI...\n")
            accounts, models = discover_azure_resources(cred, sid)
            if not accounts and (created := provision_foundry_resource(cred, sid)):
                accounts = [created]
                save_discovery_cache(accounts, models)
        except Exception as exc:  # noqa: BLE001
            core.notify_chunk(sid, f"\n**Azure CLI auth/setup failed:** {exc}\nRun `az login` in your terminal, then `/refresh`.\n")
            return None
        if not models:
            if accounts:
                core.notify_chunk(
                    sid,
                    f"\nAccount **`{accounts[0]['name']}`** ({accounts[0].get('location', '')}) has no deployments yet. "
                    "Run `/models` to see what you can deploy, then `/deploy <name>`.\n",
                )
            return None
        current = sess.get("model") or ""
        chosen = next((m for m in models if m["id"] == current), models[0])
        sess["model"] = chosen["id"]
        agent.store.save(sid)
        core.notify_chunk(
            sid,
            f"Connected! Found {len(models)} deployment(s). Using **`{chosen['name']}`**.\n"
            "*(Open a new thread to refresh the model dropdown.)*\n\n",
        )
        return chosen["endpoint"], chosen["deployment"]

    def prepare(self, agent, sid: str, sess: dict) -> bool:
        return self.ensure_ready(agent, sid, sess) is not None

    @staticmethod
    def legacy_import(messages: list) -> list:
        """Convert a v1 session (raw OpenAI chat messages) into the neutral format."""
        out: list[dict] = []
        for m in messages:
            role, content = m.get("role"), m.get("content")
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
            content = content or ""
            if role == "user":
                out.append({"role": "user", "text": content})
            elif role == "assistant":
                calls = []
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    args, _ = core.parse_tool_args(fn.get("arguments"))
                    calls.append({"id": tc.get("id") or "", "name": fn.get("name", ""), "args": args or {}})
                out.append({"role": "assistant", "text": content, "tool_calls": calls})
            elif role == "tool":
                out.append({"role": "tool", "id": m.get("tool_call_id", ""), "name": "", "output": content, "is_error": False})
        return out

    # ---- completion

    @staticmethod
    def _messages(system: str, hist: list[dict]) -> list[dict]:
        msgs: list[dict] = [{"role": "system", "content": system}]
        for m in hist:
            role = m.get("role")
            if role == "user":
                msgs.append({"role": "user", "content": m.get("text") or "(empty)"})
            elif role == "assistant":
                calls = m.get("tool_calls") or []
                text = m.get("text") or ""
                if not text.strip() and not calls:
                    continue
                d: dict = {"role": "assistant", "content": text if text.strip() else None}
                if calls:
                    d["tool_calls"] = [
                        {"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": json.dumps(tc.get("args") or {})}}
                        for tc in calls
                    ]
                msgs.append(d)
            elif role == "tool":
                msgs.append({"role": "tool", "tool_call_id": m["id"], "content": core.tool_result_text(m)})
        return msgs

    @staticmethod
    def _tools(tools: list[dict]) -> list[dict]:
        return [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}} for t in tools]

    def complete(self, sess: dict, system: str, hist: list[dict], tools: list[dict], io: core.TurnIO) -> core.TurnResult:
        model = sess.get("model") or ""
        if "|" not in model:
            raise core.ProviderError("No deployment selected. Pick one in the model dropdown or run `/refresh`.")
        endpoint, deployment = model.split("|", 1)
        quirks = self.quirks.setdefault(model, set())
        attempts = 0
        while True:
            kwargs: dict = {
                "model": deployment,
                "messages": self._messages(system, hist),
                "tools": self._tools(tools),
                "stream": True,
            }
            if "no_stream_options" not in quirks:
                kwargs["stream_options"] = {"include_usage": True}
            if MAX_TOKENS and "no_max_completion_tokens" not in quirks:
                kwargs["max_completion_tokens"] = MAX_TOKENS
            try:
                stream = get_openai_client(endpoint).chat.completions.create(**kwargs)
                return self._consume(stream, io)
            except core.Cancelled:
                raise
            except openai.BadRequestError as exc:
                msg = str(exc)
                low = msg.lower()
                code = str(getattr(exc, "code", "") or "")
                if code == "context_length_exceeded" or "context length" in low or "context_length" in low or "too many tokens" in low:
                    raise core.ProviderError(msg, kind="context") from exc
                for param, quirk in (("stream_options", "no_stream_options"), ("max_completion_tokens", "no_max_completion_tokens")):
                    if param in low and quirk not in quirks and attempts < 4:
                        quirks.add(quirk)
                        attempts += 1
                        break
                else:
                    raise core.ProviderError(f"{msg}") from exc
                continue
            except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
                reset_auth()
                raise core.ProviderError(f"{exc}\n\nRun `az login` in a terminal (or `/tenant` to switch tenant), then try again.") from exc
            except openai.NotFoundError as exc:
                raise core.ProviderError(f"{exc}\n\nThe deployment `{deployment}` was not found. Run `/refresh` and pick another one.") from exc
            except ClientAuthenticationError as exc:
                reset_auth()
                raise core.ProviderError(f"Azure CLI sign-in failed: {exc}\n\nRun `az login` in a terminal, then try again.") from exc
            except openai.OpenAIError as exc:
                raise core.ProviderError(f"`{type(exc).__name__}`: {exc}") from exc

    def _consume(self, stream, io: core.TurnIO) -> core.TurnResult:
        text: list[str] = []
        calls: dict[int, dict] = {}
        result = core.TurnResult()
        finish = None
        try:
            for chunk in stream:
                io.check()
                usage = getattr(chunk, "usage", None)
                if usage:
                    details = getattr(usage, "prompt_tokens_details", None)
                    result.usage = {
                        "input": getattr(usage, "prompt_tokens", 0) or 0,
                        "output": getattr(usage, "completion_tokens", 0) or 0,
                        "cache_read": (getattr(details, "cached_tokens", 0) or 0) if details else 0,
                    }
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.finish_reason:
                    finish = choice.finish_reason
                delta = choice.delta
                if delta is None:
                    continue
                reasoning = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
                if isinstance(reasoning, str):
                    io.thought(reasoning)
                if delta.content:
                    text.append(delta.content)
                    io.text(delta.content)
                for tc in delta.tool_calls or []:
                    idx = tc.index if tc.index is not None else len(calls)
                    entry = calls.setdefault(idx, {"id": "", "name": "", "raw": ""})
                    if tc.id:
                        entry["id"] = tc.id
                    fn = tc.function
                    if fn is not None:
                        if fn.name and fn.name != entry["name"]:
                            entry["name"] = fn.name if not entry["name"] else entry["name"] + fn.name
                        if fn.arguments:
                            entry["raw"] += fn.arguments
        finally:
            if io.cancelled:
                try:
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass
        result.text = "".join(text)
        result.stop = {"length": "max_tokens", "content_filter": "refusal", "tool_calls": "tool_use"}.get(finish or "", "end_turn")
        for idx in sorted(calls):
            c = calls[idx]
            args, err = core.parse_tool_args(c["raw"])
            # Every call gets an id here, and the same id is stored in history and on the tool result.
            result.tool_calls.append(core.ToolCall(c["id"] or f"call_{uuid.uuid4().hex[:24]}", c["name"], args, err))
        return result

    # ---- slash commands

    def handle_command(self, agent, sid: str, sess: dict, cmd: str, args: list[str]) -> bool:
        if cmd == "/logout":
            reset_auth()
            for p in (DISCOVERY_CACHE_PATH, TENANT_CACHE_PATH):
                p.unlink(missing_ok=True)
            sess["model"] = PENDING
            agent.store.save(sid)
            core.notify_chunk(sid, "Cleared cached tenant and discovery data. (Run `az logout` in your terminal to sign out of Azure CLI.)\n")
            return True

        if cmd == "/tenant":
            if args:
                tid = args[0].strip()
                save_active_tenant(tid)
                reset_auth()
                DISCOVERY_CACHE_PATH.unlink(missing_ok=True)
                sess["model"] = PENDING
                agent.store.save(sid)
                core.notify_chunk(sid, f"Switched active tenant to **`{tid}`**.\n")
                self.ensure_ready(agent, sid, sess, force_refresh=True)
                return True
            try:
                tenants = list_tenants(arm_token(get_credential()))
                cur = load_active_tenant()
                lines = ["### Accessible Azure tenants\n"] + [
                    f"- **`{t.get('tenantId', '')}`**: {t.get('displayName') or '(unnamed)'}{' *(active)*' if t.get('tenantId') == cur else ''}"
                    for t in tenants
                ]
                core.notify_chunk(sid, "\n".join(lines) + "\n\nSwitch with: `/tenant <tenant_id>`\n")
            except Exception as exc:  # noqa: BLE001
                core.notify_chunk(sid, f"**Failed to list tenants:** {exc}\n")
            return True

        if cmd == "/refresh":
            self.quirks.clear()
            self.ensure_ready(agent, sid, sess, force_refresh=True)
            return True

        if cmd == "/provision":
            try:
                cred = get_credential()
                location = args[0] if args else DEFAULT_LOCATION
                if provision_foundry_resource(cred, sid, location=location, account_name=args[1] if len(args) > 1 else ""):
                    discover_azure_resources(cred, sid)
                    core.notify_chunk(sid, "Run `/models` to see what you can deploy, then `/deploy <name>`.\n")
            except Exception as exc:  # noqa: BLE001
                core.notify_chunk(sid, f"**Provision failed:** {exc}\n")
            return True

        if cmd == "/models":
            show_all = bool(args) and args[0].lower() == "all"
            filt = " ".join(args[1:] if show_all else args).lower()
            try:
                cred, acc = get_credential(), get_primary_account(sid)
                if not acc:
                    return True
                token = arm_token(cred)
                quota = free_quota(token, acc)
                deployed = {(d.get("properties") or {}).get("model", {}).get("name", "").lower() for d in list_deployments(token, acc["id"])}
                best: dict[str, dict] = {}
                for m in list_account_models(cred, acc["id"]):
                    name = m.get("name", "")
                    if not name or is_retired(m) or not (show_all or is_chat_model(m)):
                        continue
                    if filt and not all(t in _norm(name) for t in map(_norm, filt.split())):
                        continue
                    if name not in best or _version_key(m) > _version_key(best[name]):
                        best[name] = m
                if not best:
                    core.notify_chunk(sid, f"No models matched `{filt}` on `{acc['name']}`.\n")
                    return True

                def free_units(m: dict) -> int:
                    vals = [quota.get(s.get("usageName", ""), 0) for s in m.get("skus") or []
                            if s.get("name") in DEPLOYABLE_SKUS and "finetune" not in (s.get("usageName") or "").lower()]
                    return max(vals or [0])

                names = sorted(best, key=lambda n: (n.lower() not in deployed, free_units(best[n]) <= 0, n.lower()))
                lines = [f"### Models on `{acc['name']}` ({acc.get('location', '')}) · ✅ quota available · ⛔ no quota · 📦 deployed\n"]
                for n in names[:80]:
                    m = best[n]
                    mark = "📦" if n.lower() in deployed else ("✅" if free_units(m) > 0 else "⛔")
                    preview = " · preview" if m.get("lifecycleStatus") == "Preview" else ""
                    lines.append(f"- {mark} **`{n}`** · {m.get('format', '')}{preview}")
                if len(names) > 80:
                    lines.append(f"- … and {len(names) - 80} more; add a filter, e.g. `/models gpt`")
                core.notify_chunk(sid, "\n".join(lines) + "\n\nDeploy with `/deploy <name>` (partial names work, several at once too).\n")
            except Exception as exc:  # noqa: BLE001
                core.notify_chunk(sid, f"**Failed to list models:** {exc}\n")
            return True

        if cmd == "/deploy":
            models, opts = parse_deploy_args(args)
            if not models:
                core.notify_chunk(
                    sid,
                    "Usage: `/deploy <model> [more models…] [sku] [capacity] [name=<deployment>]`\n"
                    "Examples: `/deploy gpt-4.1-nano` · `/deploy phi-4-mini llama-4-scout` · `/deploy codestral 10`\n",
                )
                return True
            if opts.get("name") and len(models) > 1:
                core.notify_chunk(sid, "`name=` only works when deploying a single model.\n")
                return True
            try:
                cred, acc = get_credential(), get_primary_account(sid)
                if not acc:
                    return True
                token = arm_token(cred)
                existing, quota = list_deployments(token, acc["id"]), free_quota(token, acc)
                done = [d for q in models if (d := deploy_one(cred, acc, sid, q, opts, existing, quota))]
                if not done:
                    return True
                discover_azure_resources(cred, sid)
                sess["model"] = f"{acc['endpoint']}|{done[0]}"
                agent.store.save(sid)
                agent.store.set_last_model(sess["model"])
                agent.refresh_models(sid, sess["model"])
                core.notify_chunk(sid, f"\nThis thread now uses **`{done[0]}`**. Other deployments are in the model dropdown.\n")
            except Exception as exc:  # noqa: BLE001
                core.notify_chunk(sid, f"**Deploy failed:** {exc}\n")
            return True

        if cmd == "/profile":
            prof = load_provider_profile()
            if args:
                for a in args:
                    key, _, val = a.partition("=")
                    key = {"org": "organizationName", "organization": "organizationName", "country": "countryCode"}.get(key.lower(), key)
                    if key in ("organizationName", "countryCode", "industry") and val:
                        prof[key] = val.upper() if key == "countryCode" else val
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                PROFILE_PATH.write_text(json.dumps(prof, indent=2), encoding="utf-8")
            shown = ", ".join(f"{k}=`{v}`" for k, v in prof.items()) or "not set (filled from your tenant on first Claude deploy)"
            core.notify_chunk(sid, f"Anthropic deployment profile: {shown}\nSet with `/profile org=\"Acme\" country=AT industry=technology`.\n")
            return True

        if cmd == "/undeploy":
            if not args:
                core.notify_chunk(sid, "Usage: `/undeploy <deployment_name>`\n")
                return True
            try:
                cred, acc = get_credential(), get_primary_account(sid)
                if not acc:
                    return True
                arm_request(arm_token(cred), "DELETE", f"{acc['id']}/deployments/{args[0]}?api-version={ARM_API_VERSION}")
                discover_azure_resources(cred, sid)
                if sess.get("model", "").endswith(f"|{args[0]}"):
                    sess["model"] = PENDING
                    agent.store.save(sid)
                core.notify_chunk(sid, f"Deleted deployment **`{args[0]}`** from `{acc['name']}`.\n")
            except Exception as exc:  # noqa: BLE001
                core.notify_chunk(sid, f"**Undeploy failed:** {exc}\n")
            return True

        return False


def main() -> None:
    core.AcpAgent(AzureProvider()).serve()


if __name__ == "__main__":
    main()
