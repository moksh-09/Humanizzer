"""Offline functional & credential-safety tests for V5 optional OpenAI-compatible providers (Groq, xAI).

Uses httpx.MockTransport exclusively (zero live network traffic, synthetic canary keys only).
"""

from __future__ import annotations

import json
import os
import sqlite3
import zipfile
from pathlib import Path

import docx
import httpx
import pytest

from humaniser.config import HumaniserConfig
from humaniser.llm import (
    DiskResponseCache,
    GeminiProvider,
    GroqProvider,
    OpenAICompatibleProvider,
    QuotaExhaustedError,
    QuotaTracker,
    XAIProvider,
    create_llm_provider,
    detect_alternative_provider_from_env,
)
from humaniser.llm.provider import _clean_llm_output, _load_dotenv_if_present, _sanitize_error_text
from humaniser.pipeline import HumaniserPipeline
from humaniser.review.approval import apply_approval_manifest


CANARY_GROQ = "gsk_CANARY_UNIT_TEST_SECRET_9876543210"
CANARY_XAI = "xai-CANARY_UNIT_TEST_SECRET_1234567890"
CANARY_GEMINI = "AIzaSyCANARY_UNIT_TEST_SECRET_ABCDEF123456"


def test_v5_defaults_preserved_and_no_secret_fields_in_config() -> None:
    cfg = HumaniserConfig()
    assert cfg.engine == "v3"
    assert cfg.llm_backend == "gemini"
    assert cfg.gemini_model == "gemini-3.5-flash-lite"
    assert cfg.style_profile_path is None
    assert cfg.require_human_approval is True
    assert cfg.groq_base_url.startswith("https://")
    assert cfg.xai_base_url.startswith("https://")

    dumped = json.dumps(cfg.model_dump())
    for forbidden in ("api_key", "secret", "token", "bearer"):
        assert forbidden not in dumped.lower(), f"Config schema must not store secrets ({forbidden})"


def test_v5_factory_dispatch_and_per_provider_quota_cache_isolation(tmp_path: Path) -> None:
    cfg_g = HumaniserConfig(llm_backend="groq", cache_dir=str(tmp_path), rpd_limit=10)
    cfg_x = HumaniserConfig(llm_backend="xai", cache_dir=str(tmp_path), rpd_limit=10)
    cfg_m = HumaniserConfig(llm_backend="gemini", cache_dir=str(tmp_path), rpd_limit=10)

    p_g = create_llm_provider(cfg_g)
    p_x = create_llm_provider(cfg_x)
    p_m = create_llm_provider(cfg_m)

    assert isinstance(p_g, GroqProvider)
    assert isinstance(p_x, XAIProvider)
    assert isinstance(p_m, GeminiProvider)

    assert p_g.quota is not None and p_x.quota is not None and p_m.quota is not None
    assert p_g.quota._state_path.name == "quota_state_groq.json"
    assert p_x.quota._state_path.name == "quota_state_xai.json"
    assert p_m.quota._state_path.name == "quota_state_gemini.json"

    # Exhausting Groq's daily quota must NOT exhaust xAI or Gemini
    p_g.quota.acquire()
    assert p_g.quota.daily_remaining == 9
    assert p_x.quota.daily_remaining == 10
    assert p_m.quota.daily_remaining == 10

    # Cache keys include self.name so identical prompts never collide across providers
    cache = DiskResponseCache(tmp_path, enabled=True)

    def _make_transport(reply: str) -> httpx.MockTransport:
        def handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": reply}}]},
            )
        return httpx.MockTransport(handler)

    groq = GroqProvider(
        model="openai/gpt-oss-120b",
        api_key=CANARY_GROQ,
        cache=cache,
        transport=_make_transport("Groq isolated reply."),
    )
    xai = XAIProvider(
        model="grok-4.7",
        api_key=CANARY_XAI,
        cache=cache,
        transport=_make_transport("xAI isolated reply."),
    )
    out_g = groq.generate("sys", "same prompt", temperature=0.2)
    out_x = xai.generate("sys", "same prompt", temperature=0.2)
    assert out_g == "Groq isolated reply."
    assert out_x == "xAI isolated reply."


def test_v5_missing_key_and_https_enforcement_fail_cleanly_without_network() -> None:
    called = False

    def fail_if_called(req: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    transport = httpx.MockTransport(fail_if_called)

    groq_missing = GroqProvider(api_key="", transport=transport)
    res_missing = groq_missing.preflight_check()
    assert not res_missing.ok
    assert not res_missing.model_verified
    assert not res_missing.quota_verified
    assert "GROQ_API_KEY" in res_missing.message
    assert not called

    xai_insecure = XAIProvider(
        api_key=CANARY_XAI,
        base_url="http://api.x.ai/v1",
        transport=transport,
    )
    assert not xai_insecure.available
    res_http = xai_insecure.preflight_check()
    assert not res_http.ok
    assert "HTTPS" in res_http.message
    assert CANARY_XAI not in res_http.message
    assert not called


def test_v5_preflight_success_401_404_missing_model_and_429() -> None:
    seen_auth_headers: list[str] = []
    seen_urls: list[str] = []

    def ok_handler(req: httpx.Request) -> httpx.Response:
        seen_auth_headers.append(req.headers.get("authorization", ""))
        seen_urls.append(str(req.url))
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "openai/gpt-oss-120b"}, {"id": "openai/gpt-oss-20b"}]})
        return httpx.Response(
            200,
            headers={
                "x-ratelimit-remaining-requests": "99",
                "x-ratelimit-remaining-tokens": "199500",
            },
            json={"choices": [{"message": {"content": "OK"}}]},
        )

    groq_ok = GroqProvider(
        model="openai/gpt-oss-120b",
        api_key=CANARY_GROQ,
        transport=httpx.MockTransport(ok_handler),
    )
    res_ok = groq_ok.preflight_check()
    assert res_ok.ok and res_ok.model_verified and res_ok.quota_verified
    assert res_ok.details["rate_limit_headers"]["x-ratelimit-remaining-requests"] == "99"
    assert all(h == f"Bearer {CANARY_GROQ}" for h in seen_auth_headers)
    assert all(CANARY_GROQ not in u for u in seen_urls)
    assert "authorization" not in {k.lower() for k in groq_ok._client.headers.keys()}

    # Missing model in /models
    groq_bad_model = GroqProvider(
        model="nonexistent-model-xyz",
        api_key=CANARY_GROQ,
        transport=httpx.MockTransport(ok_handler),
    )
    res_bad = groq_bad_model.preflight_check()
    assert not res_bad.ok and not res_bad.model_verified
    assert "openai/gpt-oss-120b" in res_bad.details.get("available_models_sample", [])

    # 401 auth failure echoing secret in upstream error body -> must be scrubbed
    def auth_fail_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"message": f"Invalid key Bearer {CANARY_XAI} (api_key={CANARY_XAI})"}},
        )

    xai_401 = XAIProvider(api_key=CANARY_XAI, transport=httpx.MockTransport(auth_fail_handler))
    res_401 = xai_401.preflight_check()
    assert not res_401.ok and not res_401.model_verified
    assert CANARY_XAI not in res_401.message
    assert "[REDACTED]" in res_401.message

    # 429 on live probe -> model_verified=True, quota_verified=False
    def quota_fail_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "grok-4.7"}]})
        return httpx.Response(
            429,
            headers={"retry-after": "12", "x-ratelimit-remaining-requests": "0"},
            json={"error": {"message": f"Rate limit exceeded for token {CANARY_XAI}"}},
        )

    xai_429 = XAIProvider(api_key=CANARY_XAI, transport=httpx.MockTransport(quota_fail_handler))
    res_429 = xai_429.preflight_check()
    assert not res_429.ok
    assert res_429.model_verified is True
    assert res_429.quota_verified is False
    assert CANARY_XAI not in res_429.message
    assert CANARY_XAI not in json.dumps(res_429.details)


def test_v5_think_stripping_400_param_fallback_429_backoff_and_single_quota_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. <think> block stripping on prose & JSON
    assert _clean_llm_output("<think>Internal CoT</think>\nFinal clean sentence.") == "Final clean sentence."
    assert _clean_llm_output('<think>Plan</think>```json\n{"ok": true}\n```', json_mode=True) == '{"ok": true}'

    # 2. 400 fallback for unsupported response_format & max_tokens -> max_completion_tokens
    seen_payloads: list[dict] = []

    def fallback_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_payloads.append(body)
        if len(seen_payloads) == 1:
            return httpx.Response(
                400,
                json={"error": {"message": "response_format json_object unsupported; use max_completion_tokens"}},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "<think>reasoning</think>{\"status\": \"ok\"}"}}]},
        )

    cache = DiskResponseCache(tmp_path, enabled=True)
    quota = QuotaTracker(tmp_path, rpm_limit=30, rpd_limit=50, provider_key="groq_test")
    groq = GroqProvider(
        model="openai/gpt-oss-120b",
        api_key=CANARY_GROQ,
        cache=cache,
        quota=quota,
        transport=httpx.MockTransport(fallback_handler),
    )
    out = groq.generate("sys", "user", json_mode=True)
    assert out == '{"status": "ok"}'
    assert len(seen_payloads) == 2
    assert "response_format" not in seen_payloads[1]
    assert "max_completion_tokens" in seen_payloads[1]
    assert quota.calls_made_session == 1

    # Second identical call must hit cache (0 extra network calls, 0 extra quota slots)
    out2 = groq.generate("sys", "user", json_mode=True)
    assert out2 == '{"status": "ok"}'
    assert len(seen_payloads) == 2
    assert quota.calls_made_session == 1
    assert quota.cache_hits_session == 1

    # 3. 429 retry respects Retry-After, acquires quota ONCE per logical call, and raises sanitized QuotaExhaustedError
    sleep_calls: list[float] = []
    monkeypatch.setattr("humaniser.llm.provider.time.sleep", lambda s: sleep_calls.append(s))

    attempts = 0

    def always_429(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            429,
            headers={"retry-after": "2.5"},
            json={"error": {"message": f"Quota hit for {CANARY_GROQ}"}},
        )

    quota_429 = QuotaTracker(tmp_path, rpm_limit=30, rpd_limit=50, provider_key="groq_429")
    groq_429 = GroqProvider(
        model="openai/gpt-oss-120b",
        api_key=CANARY_GROQ,
        quota=quota_429,
        max_backoff_retries=2,
        transport=httpx.MockTransport(always_429),
    )
    with pytest.raises(QuotaExhaustedError) as exc_info:
        groq_429.generate("sys", "trigger 429")
    assert attempts == 3
    assert sleep_calls == [2.5, 2.5]
    assert quota_429.calls_made_session == 1  # single logical slot even across retries
    assert CANARY_GROQ not in str(exc_info.value)


def test_v5_credential_hygiene_dotenv_repr_and_end_to_end_v4_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. _sanitize_error_text scrubs all known secret patterns
    raw_err = (
        f"Authorization: Bearer {CANARY_GROQ}; key={CANARY_GEMINI}; "
        f"xai={CANARY_XAI}; raw={CANARY_GROQ}"
    )
    sanitized = _sanitize_error_text(raw_err, (CANARY_GROQ, CANARY_XAI, CANARY_GEMINI))
    for secret in (CANARY_GROQ, CANARY_XAI, CANARY_GEMINI):
        assert secret not in sanitized

    # 2. __repr__ never reveals secrets
    groq_repr = repr(GroqProvider(api_key=CANARY_GROQ))
    xai_repr = repr(XAIProvider(api_key=CANARY_XAI))
    gem_repr = repr(GeminiProvider(api_key=CANARY_GEMINI))
    assert CANARY_GROQ not in groq_repr
    assert CANARY_XAI not in xai_repr
    assert CANARY_GEMINI not in gem_repr

    # 3. _load_dotenv_if_present strips `export ` & inline comments and never overwrites existing os.environ
    env_file = tmp_path / ".env"
    env_file.write_text(
        f'export GROQ_API_KEY="{CANARY_GROQ}" # inline comment\n'
        f"XAI_API_KEY={CANARY_XAI} # trailing comment\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("XAI_API_KEY", "xai-EXISTING_ENV_WINS_0000000")
    _load_dotenv_if_present()
    assert os.environ.get("GROQ_API_KEY") == CANARY_GROQ
    assert os.environ.get("XAI_API_KEY") == "xai-EXISTING_ENV_WINS_0000000"

    env_summary = detect_alternative_provider_from_env()
    assert env_summary["groq"]["present"] is True
    assert env_summary["groq"]["expected_prefix_match"] is True
    assert CANARY_GROQ not in json.dumps(env_summary)
    assert "EXISTING_ENV_WINS" not in json.dumps(env_summary)

    # 4. End-to-end V4 pipeline with mocked GroqProvider: factual checks, DOCX safety, ZERO secret leakage in artifacts
    src_docx = tmp_path / "sample.docx"
    doc = docx.Document()
    doc.add_heading("1. Methodology", level=1)
    doc.add_paragraph(
        "It is important to note that the parser module is utilized by the pipeline in order to extract "
        "exact invoice totals from 150 PDF records with 98.5% accuracy (Smith et al., 2024)."
    )
    doc.save(src_docx)

    def v4_groq_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "openai/gpt-oss-120b"}]})
        body = json.loads(req.content.decode("utf-8"))
        user_msg = body["messages"][-1]["content"]
        if "Reply with OK" in user_msg:
            return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})
        # Return clean editorial revision preserving protected placeholders / factual meaning
        import re

        placeholders = re.findall(r"\[\[P\d{3}\]\]", user_msg)
        # Preserve exact placeholder tokens verbatim if present
        if len(placeholders) >= 3:
            revised = (
                f"The parser module extracts exact invoice totals from {placeholders[0]} PDF records "
                f"at {placeholders[1]} accuracy {placeholders[2]}."
            )
        else:
            revised = (
                "The parser module extracts exact invoice totals from 150 PDF records "
                "at 98.5% accuracy (Smith et al., 2024)."
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": revised}}]})

    cfg = HumaniserConfig(
        engine="v4",
        edit_mode="comprehensive",
        llm_backend="groq",
        groq_model="openai/gpt-oss-120b",
        cache_dir=str(tmp_path / "cache"),
        use_nli=False,
        use_embeddings=False,
        require_human_approval=True,
        num_candidates=1,
        max_rounds=1,
        max_document_api_calls=10,
    )
    provider = GroqProvider(
        model="openai/gpt-oss-120b",
        api_key=CANARY_GROQ,
        cache=DiskResponseCache(cfg.cache_dir, enabled=True),
        quota=QuotaTracker(cfg.cache_dir, rpm_limit=30, rpd_limit=50, provider_key="groq"),
        transport=httpx.MockTransport(v4_groq_handler),
    )
    pipeline = HumaniserPipeline(cfg, llm=provider)
    result = pipeline.process_document(src_docx, output_path=tmp_path / "out.docx", generate_report=True)

    assert result.manifest_json is not None and result.manifest_json.exists()
    assert result.report_html is not None and result.report_html.exists()
    assert result.output_docx is None  # human approval gate remains enforced

    # Apply approval and check exported DOCX
    manifest = json.loads(result.manifest_json.read_text(encoding="utf-8"))
    decisions = {
        b["block_id"]: {"approval_status": "approved"}
        for b in manifest["blocks"]
        if b["factual_validation"].get("passed") and b["original_text"] != b["proposed_text"]
    }
    dec_path = tmp_path / "decisions.json"
    dec_path.write_text(json.dumps({"decisions": decisions}), encoding="utf-8")
    exported_docx, stats = apply_approval_manifest(result.manifest_json, output_path=tmp_path / "approved.docx", decisions_path=dec_path)
    assert exported_docx.exists()
    assert stats["integrity_errors"] == []

    # Verify ZERO occurrences of canary secret across every persisted artifact
    artifacts_text = [
        result.manifest_json.read_text(encoding="utf-8"),
        result.report_html.read_text(encoding="utf-8"),
        (Path(cfg.cache_dir) / "quota_state_groq.json").read_text(encoding="utf-8"),
    ]
    with sqlite3.connect(Path(cfg.cache_dir) / "llm_cache.sqlite3") as conn:
        artifacts_text.extend(str(row) for row in conn.execute("SELECT * FROM responses").fetchall())
    with zipfile.ZipFile(exported_docx) as zf:
        artifacts_text.append(zf.read("word/document.xml").decode("utf-8", errors="ignore"))

    for blob in artifacts_text:
        assert CANARY_GROQ not in blob, "Canary API key leaked into persisted artifact!"


def test_v5_url_credential_rejection_list_models_redaction_and_sequential_400_fallback(
    tmp_path: Path,
) -> None:
    # 1. Reject userinfo (@) or query params (?) in base_url before any network call
    bad_userinfo = XAIProvider(api_key=CANARY_XAI, base_url="https://user:pass@api.x.ai/v1")
    bad_query = XAIProvider(api_key=CANARY_XAI, base_url=f"https://api.x.ai/v1?key={CANARY_XAI}")
    assert not bad_userinfo.available and not bad_query.available
    assert "pass" not in repr(bad_userinfo)
    assert CANARY_XAI not in repr(bad_query)
    assert not bad_userinfo.preflight_check().ok
    assert not bad_query.preflight_check().ok

    # 2. Bare key= scrubbed even for non-AIza synthetic secrets
    assert "MYSECRET123456" not in _sanitize_error_text("GET /v1?key=MYSECRET123456 failed")

    # 3. list_models() sanitizes HTTP errors without leaking raw secrets
    def err_models(req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": f"Bad token {CANARY_GROQ}"}})

    groq_err = GroqProvider(api_key=CANARY_GROQ, transport=httpx.MockTransport(err_models))
    with pytest.raises(RuntimeError) as exc_info:
        groq_err.list_models()
    assert CANARY_GROQ not in str(exc_info.value)

    # 4. Sequential 400 fallback: first server rejects response_format, second rejects max_tokens
    seen_bodies: list[dict] = []

    def two_step_400(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_bodies.append(body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": {"message": "response_format json_object unsupported"}})
        if "max_tokens" in body:
            return httpx.Response(400, json={"error": {"message": "Use max_completion_tokens instead"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"recovered": true}'}}]})

    groq_seq = GroqProvider(
        api_key=CANARY_GROQ,
        cache=DiskResponseCache(tmp_path, enabled=False),
        transport=httpx.MockTransport(two_step_400),
    )
    out = groq_seq.generate("sys", "usr", json_mode=True)
    assert out == '{"recovered": true}'
    assert len(seen_bodies) == 3
    assert "response_format" not in seen_bodies[1] and "max_tokens" in seen_bodies[1]
    assert "max_tokens" not in seen_bodies[2] and "max_completion_tokens" in seen_bodies[2]


def test_v5_benchmark_run_arm_and_quota_halt_short_circuit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util
    from humaniser.structure.models import ContextPack

    spec = importlib.util.spec_from_file_location(
        "run_v5_benchmark",
        Path(__file__).resolve().parents[1] / "data" / "v5_audit" / "run_v5_benchmark.py",
    )
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    monkeypatch.setattr("humaniser.llm.provider.time.sleep", lambda _s: None)

    mini_dataset = {
        "items": [
            {
                "item_id": "V5-01",
                "doc_file": "doc1.docx",
                "block_id": "p_0001",
                "category": "control",
                "provenance": "human",
                "original_text": (
                    "It is important to note that the monitoring system is utilized in order to measure "
                    "water levels every 10 seconds with 98% accuracy. The microcontroller logs readings "
                    "locally and sends periodic status summaries to the operator dashboard."
                ),
            },
            {
                "item_id": "V5-02",
                "doc_file": "doc1.docx",
                "block_id": "p_0002",
                "category": "grammar_and_precision_defect",
                "provenance": "human",
                "original_text": (
                    "In [3] the authors proposed a the nonlinear network for predicting irradiance with 80% "
                    "training data and 20% testing data. The hidden layer utilized 20 neurons and achieved "
                    "consistent accuracy across all four seasonal evaluation intervals."
                ),
            },
        ]
    }
    ctx_packs = {
        "doc1.docx": {
            "p_0001": ContextPack(block_id="p_0001", section_title="Intro", section_purpose="Introduce system."),
            "p_0002": ContextPack(block_id="p_0002", section_title="Review", section_purpose="Review prior work."),
        }
    }
    cfg = HumaniserConfig(
        engine="v4",
        edit_mode="comprehensive",
        llm_backend="groq",
        num_candidates=1,
        max_rounds=0,
        max_backoff_retries=0,
        use_nli=False,
        use_embeddings=False,
        enable_disk_cache=False,
        cache_dir=str(tmp_path),
    )

    # Case 1: Normal arm execution verifies fv.failures works cleanly and counts preflight probe
    def ok_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "openai/gpt-oss-120b"}]})
        body = json.loads(req.content.decode("utf-8"))
        msg = body["messages"][-1]["content"]
        if "Reply with OK" in msg:
            return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "The system measures water level every 10 seconds with 98% accuracy."}}]},
        )

    prov_ok = GroqProvider(api_key=CANARY_GROQ, transport=httpx.MockTransport(ok_handler))
    res_ok = bench._run_arm("arm_b", "Arm B", cfg, mini_dataset, ctx_packs, 20, llm_override=prov_ok)
    assert res_ok["preflight_ok"] is True
    assert res_ok["preflight_probe_calls"] == 1
    assert len(res_ok["items"]) == 2
    assert "factual_failures" in res_ok["items"][0]

    # Case 2: QuotaExhaustedError on item 1 MUST halt immediately (0 HTTP calls on item 2!)
    post_calls = 0

    def quota_after_probe(req: httpx.Request) -> httpx.Response:
        nonlocal post_calls
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "openai/gpt-oss-120b"}]})
        post_calls += 1
        if post_calls == 1:
            return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})
        return httpx.Response(429, json={"error": {"message": f"Rate limit hit for {CANARY_GROQ}"}})

    prov_429 = GroqProvider(
        api_key=CANARY_GROQ,
        max_backoff_retries=0,
        transport=httpx.MockTransport(quota_after_probe),
    )
    res_429 = bench._run_arm("arm_b", "Arm B", cfg, mini_dataset, ctx_packs, 20, llm_override=prov_429)
    assert res_429["quota_halted"] is True
    assert post_calls == 2  # 1 probe + 1 failed call on item 1; ZERO calls on item 2!
    assert res_429["items"][1]["api_calls_used"] == 0
    assert CANARY_GROQ not in json.dumps(res_429)

    # Case 3: Exhausted global budget (0) short-circuits BEFORE preflight
    zero_called = False

    def fail_if_net(req: httpx.Request) -> httpx.Response:
        nonlocal zero_called
        zero_called = True
        return httpx.Response(200, json={})

    prov_zero = GroqProvider(api_key=CANARY_GROQ, transport=httpx.MockTransport(fail_if_net))
    res_zero = bench._run_arm("arm_b", "Arm B", cfg, mini_dataset, ctx_packs, 0, llm_override=prov_zero)
    assert not res_zero["preflight_ok"] and res_zero["quota_halted"] is True
    assert not zero_called

