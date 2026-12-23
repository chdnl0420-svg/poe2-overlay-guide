import builtins
import http.client
import json
import ssl
import sys
import types
from unittest.mock import MagicMock

import pytest


FAKE_MODEL = "gemini-3.8-flash-lite-tts"
FAKE_KEY = "AIzaMockFreeTierKey_0123456789-abc.def~ghi"
FAKE_TOKEN = "ya29.MockReadOnlyVerifyToken_0123456789-._~+/="
FAKE_PROJECT_NUMBER = "123456789012"
FAKE_PROJECT_ID = "poe2-free-tts-proj"
FAKE_KEY_ID = "550e8400-e29b-41d4-a716-446655440000"


class FakeHTTPResponse:
    def __init__(self, status=200, body=b"{}", headers=None):
        self.status = status
        self._body = body if isinstance(body, bytes) else body.encode("utf-8")
        self._headers = dict(headers or {})
        self._offset = 0

    def getheader(self, name, default=None):
        target = name.lower()
        for key, value in self._headers.items():
            if key.lower() == target:
                return value
        return default

    def getheaders(self):
        return list(self._headers.items())

    def read(self, amt=None):
        if amt is None:
            chunk = self._body[self._offset:]
            self._offset = len(self._body)
            return chunk
        chunk = self._body[self._offset:self._offset + amt]
        self._offset += len(chunk)
        return chunk


class RecordingHTTPSConnectionFactory:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []
        self.closed_count = 0

    def __call__(self, host, port=None, timeout=None, context=None, **kwargs):
        factory = self
        call_record = {
            "host": host,
            "port": port,
            "timeout": timeout,
            "context": context,
            "kwargs": kwargs,
            "method": None,
            "path": None,
            "body": None,
            "headers": None,
        }
        factory.calls.append(call_record)

        class _Conn:
            def request(self, method, path, body=None, headers=None):
                call_record["method"] = method
                call_record["path"] = path
                call_record["body"] = body
                call_record["headers"] = dict(headers or {})
                if not factory._responses:
                    raise AssertionError("Unexpected HTTPS request")
                next_item = factory._responses[0]
                if isinstance(next_item, BaseException):
                    factory._responses.pop(0)
                    raise next_item

            def getresponse(self):
                if not factory._responses:
                    raise AssertionError("Unexpected getresponse")
                item = factory._responses.pop(0)
                if isinstance(item, BaseException):
                    raise item
                return item

            def close(self):
                factory.closed_count += 1

        return _Conn()


def _json_response(payload, status=200, headers=None):
    return FakeHTTPResponse(
        status=status,
        body=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )


def _valid_responses(
    *,
    parent=f"projects/{FAKE_PROJECT_NUMBER}",
    key_name=f"projects/{FAKE_PROJECT_NUMBER}/locations/global/keys/{FAKE_KEY_ID}",
    project_name=f"projects/{FAKE_PROJECT_NUMBER}",
    project_id=FAKE_PROJECT_ID,
    project_state="ACTIVE",
    billing_info=None,
):
    if billing_info is None:
        billing_info = {
            "name": f"projects/{project_id}/billingInfo",
            "projectId": project_id,
            "billingEnabled": False,
        }
    return [
        _json_response({"parent": parent, "name": key_name}),
        _json_response(
            {
                "name": project_name,
                "projectId": project_id,
                "state": project_state,
            }
        ),
        _json_response(billing_info),
    ]


@pytest.fixture(autouse=True)
def _isolate_env_and_block_network(monkeypatch):
    for var in (
        "POE2_GEMINI_TTS_API_KEY",
        "POE2_GEMINI_VERIFY_ACCESS_TOKEN",
        "POE2_GEMINI_VERIFY_ADC_FILE",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "HTTPS_PROXY",
        "HTTP_PROXY",
    ):
        monkeypatch.delenv(var, raising=False)

    def _forbidden_network(*args, **kwargs):
        raise AssertionError("External network access is forbidden in unit tests")

    monkeypatch.setattr(http.client, "HTTPSConnection", _forbidden_network)
    monkeypatch.setattr(http.client, "HTTPConnection", _forbidden_network)


def _set_valid_env(monkeypatch, key=FAKE_KEY, token=FAKE_TOKEN):
    monkeypatch.setenv("POE2_GEMINI_TTS_API_KEY", key)
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", token)


def test_verified_free_tts_key_valid_short_parent_and_absent_billing_account(
    monkeypatch, capsys, caplog
):
    import gemini_free_tier

    _set_valid_env(monkeypatch)
    factory = RecordingHTTPSConnectionFactory(_valid_responses())
    monkeypatch.setattr(http.client, "HTTPSConnection", factory)

    result = gemini_free_tier.verified_free_tts_key(FAKE_MODEL)

    assert result == FAKE_KEY
    assert len(factory.calls) == 3
    assert factory.closed_count == 3

    hosts = [c["host"] for c in factory.calls]
    assert hosts == [
        "apikeys.googleapis.com",
        "cloudresourcemanager.googleapis.com",
        "cloudbilling.googleapis.com",
    ]
    for call in factory.calls:
        assert call["port"] == 443
        assert call["method"] == "GET"
        assert isinstance(call["timeout"], (int, float))
        assert 0 < call["timeout"] <= 10
        assert isinstance(call["context"], ssl.SSLContext)
        assert call["context"].check_hostname is True
        assert call["context"].verify_mode == ssl.CERT_REQUIRED
        assert call["headers"]["Authorization"] == f"Bearer {FAKE_TOKEN}"

    assert factory.calls[0]["path"] == (
        "/v2/keys:lookupKey?keyString="
        "AIzaMockFreeTierKey_0123456789-abc.def~ghi"
    )
    assert factory.calls[1]["path"] == f"/v3/projects/{FAKE_PROJECT_NUMBER}"
    assert factory.calls[2]["path"] == f"/v1/projects/{FAKE_PROJECT_ID}/billingInfo"

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert caplog.records == []


def test_verified_free_tts_key_valid_global_parent_and_empty_billing_account(monkeypatch):
    import gemini_free_tier

    _set_valid_env(monkeypatch)
    factory = RecordingHTTPSConnectionFactory(
        _valid_responses(
            parent=f"projects/{FAKE_PROJECT_NUMBER}/locations/global",
            billing_info={
                "name": f"projects/{FAKE_PROJECT_ID}/billingInfo",
                "projectId": FAKE_PROJECT_ID,
                "billingEnabled": False,
                "billingAccountName": "",
            },
        )
    )
    monkeypatch.setattr(http.client, "HTTPSConnection", factory)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) == FAKE_KEY


def test_url_encodes_key_string_with_safe_empty(monkeypatch):
    import gemini_free_tier

    key_with_dots = "AIzaMock.Key~Test-1_2"
    _set_valid_env(monkeypatch, key=key_with_dots)
    factory = RecordingHTTPSConnectionFactory(_valid_responses())
    monkeypatch.setattr(http.client, "HTTPSConnection", factory)
    monkeypatch.setattr(
        gemini_free_tier.urllib.parse,
        "quote",
        lambda s, safe="": f"ENCODED[{safe}]" + s.replace(".", "%2E"),
    )

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) == key_with_dots
    assert factory.calls[0]["path"] == (
        "/v2/keys:lookupKey?keyString=ENCODED[]AIzaMock%2EKey~Test-1_2"
    )


@pytest.mark.parametrize(
    "bad_model",
    [
        "",
        "gemini-2.5-flash",
        "gemini-3.8-flash-lite",
        "models/gemini-3.8-flash-lite-tts",
        "GEMINI-3.8-FLASH-LITE-TTS",
        " gemini-3.8-flash-lite-tts ",
        None,
        123,
    ],
    ids=[
        "empty",
        "other-flash",
        "missing-tts-suffix",
        "prefixed-models",
        "uppercase",
        "padded-whitespace",
        "none",
        "int",
    ],
)
def test_rejects_disallowed_models_without_network(monkeypatch, bad_model):
    import gemini_free_tier

    _set_valid_env(monkeypatch)
    assert gemini_free_tier.verified_free_tts_key(bad_model) is None


def test_never_falls_back_to_other_api_key_env_vars(monkeypatch):
    import gemini_free_tier

    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_KEY)
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", FAKE_TOKEN)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


def test_missing_token_fails_closed_without_network(monkeypatch):
    import gemini_free_tier

    monkeypatch.setenv("POE2_GEMINI_TTS_API_KEY", FAKE_KEY)
    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        "   ",
        "key with space",
        "key\r\nX-Injected: 1",
        "key&extra=1",
        "key#frag",
        "key/path",
        "key%20encoded",
        "key\x00null",
        "a" * 513,
    ],
    ids=[
        "empty",
        "whitespace",
        "inner-space",
        "crlf",
        "query-amp",
        "fragment",
        "slash",
        "percent",
        "null-byte",
        "overlong",
    ],
)
def test_sanitizes_and_rejects_malformed_api_key(monkeypatch, bad_key):
    import gemini_free_tier

    monkeypatch.setattr(
        gemini_free_tier.os,
        "environ",
        {
            "POE2_GEMINI_TTS_API_KEY": bad_key,
            "POE2_GEMINI_VERIFY_ACCESS_TOKEN": FAKE_TOKEN,
        },
    )
    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


@pytest.mark.parametrize(
    "bad_token",
    [
        "",
        "   ",
        "Bearer mock-token-value",
        "tok\r\nX-Evil: 1",
        "tok\nnext",
        "tok with space",
        "tok\x00null",
        "t" * 4097,
    ],
    ids=[
        "empty",
        "whitespace",
        "bearer-prefixed",
        "crlf",
        "lf",
        "space",
        "null-byte",
        "overlong",
    ],
)
def test_sanitizes_and_rejects_malformed_access_token(monkeypatch, bad_token):
    import gemini_free_tier

    monkeypatch.setattr(
        gemini_free_tier.os,
        "environ",
        {
            "POE2_GEMINI_TTS_API_KEY": FAKE_KEY,
            "POE2_GEMINI_VERIFY_ACCESS_TOKEN": bad_token,
        },
    )
    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


def test_no_stale_positive_cache_revalidates_on_paid_transition(monkeypatch):
    import gemini_free_tier

    _set_valid_env(monkeypatch)
    responses = _valid_responses() + _valid_responses(
        billing_info={
            "name": f"projects/{FAKE_PROJECT_ID}/billingInfo",
            "projectId": FAKE_PROJECT_ID,
            "billingEnabled": True,
            "billingAccountName": "billingAccounts/012345-6789AB-CDEF01",
        }
    )
    factory = RecordingHTTPSConnectionFactory(responses)
    monkeypatch.setattr(http.client, "HTTPSConnection", factory)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) == FAKE_KEY
    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None
    assert len(factory.calls) == 6


@pytest.mark.parametrize(
    "lookup_payload",
    [
        {
            "parent": "projects/111111",
            "name": f"projects/222222/locations/global/keys/{FAKE_KEY_ID}",
        },
        {
            "parent": "projects/111111/locations/global",
            "name": f"projects/222222/locations/global/keys/{FAKE_KEY_ID}",
        },
        {
            "parent": "projects/0",
            "name": f"projects/0/locations/global/keys/{FAKE_KEY_ID}",
        },
        {
            "parent": f"projects/{FAKE_PROJECT_NUMBER}/locations/us-central1",
            "name": f"projects/{FAKE_PROJECT_NUMBER}/locations/global/keys/{FAKE_KEY_ID}",
        },
        {
            "parent": f"projects/{FAKE_PROJECT_NUMBER}",
            "name": f"projects/{FAKE_PROJECT_NUMBER}/locations/global/keys/",
        },
        {
            "parent": f"projects/{FAKE_PROJECT_NUMBER}",
            "name": f"projects/{FAKE_PROJECT_NUMBER}/locations/global/keys/..",
        },
        {
            "parent": f"projects/{FAKE_PROJECT_NUMBER}",
            "name": f"projects/{FAKE_PROJECT_NUMBER}/locations/global/keys/{FAKE_KEY_ID}",
            "deleteTime": "2026-01-01T00:00:00Z",
        },
        {
            "parent": f"projects/{FAKE_PROJECT_NUMBER}",
            "name": f"projects/{FAKE_PROJECT_NUMBER}/locations/global/keys/{FAKE_KEY_ID}",
            "deleted": True,
        },
        {
            "parent": f"projects/{FAKE_PROJECT_NUMBER}",
            "name": f"projects/{FAKE_PROJECT_NUMBER}/locations/global/keys/{FAKE_KEY_ID}",
            "state": "DELETED",
        },
        {},
    ],
    ids=[
        "cross-project-short-parent",
        "cross-project-global-parent",
        "zero-project-number",
        "non-global-location",
        "empty-key-id",
        "dotdot-key-id",
        "delete-time-set",
        "deleted-true",
        "state-deleted",
        "empty-object",
    ],
)
def test_rejects_cross_project_or_invalid_lookup_key_response(monkeypatch, lookup_payload):
    import gemini_free_tier

    _set_valid_env(monkeypatch)
    factory = RecordingHTTPSConnectionFactory([_json_response(lookup_payload)])
    monkeypatch.setattr(http.client, "HTTPSConnection", factory)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None
    assert len(factory.calls) == 1


@pytest.mark.parametrize(
    "crm_payload",
    [
        {
            "name": "projects/999999999999",
            "projectId": FAKE_PROJECT_ID,
            "state": "ACTIVE",
        },
        {
            "name": f"projects/{FAKE_PROJECT_NUMBER}",
            "projectId": FAKE_PROJECT_ID,
            "state": "DELETE_REQUESTED",
        },
        {
            "name": f"projects/{FAKE_PROJECT_NUMBER}",
            "projectId": FAKE_PROJECT_ID,
        },
        {
            "name": f"projects/{FAKE_PROJECT_NUMBER}",
            "projectId": "../other-project",
            "state": "ACTIVE",
        },
        {
            "name": f"projects/{FAKE_PROJECT_NUMBER}",
            "projectId": "",
            "state": "ACTIVE",
        },
        {
            "name": f"projects/{FAKE_PROJECT_NUMBER}",
            "projectId": FAKE_PROJECT_ID,
            "state": "ACTIVE",
            "deleteTime": "2026-01-01T00:00:00Z",
        },
    ],
    ids=[
        "mismatched-project-number",
        "delete-requested",
        "missing-state",
        "traversal-project-id",
        "empty-project-id",
        "delete-time-set",
    ],
)
def test_rejects_cross_project_or_inactive_crm_response(monkeypatch, crm_payload):
    import gemini_free_tier

    _set_valid_env(monkeypatch)
    factory = RecordingHTTPSConnectionFactory(
        [
            _json_response(
                {
                    "parent": f"projects/{FAKE_PROJECT_NUMBER}",
                    "name": f"projects/{FAKE_PROJECT_NUMBER}/locations/global/keys/{FAKE_KEY_ID}",
                }
            ),
            _json_response(crm_payload),
        ]
    )
    monkeypatch.setattr(http.client, "HTTPSConnection", factory)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None
    assert len(factory.calls) == 2


@pytest.mark.parametrize(
    "billing_payload",
    [
        {
            "name": f"projects/{FAKE_PROJECT_ID}/billingInfo",
            "projectId": FAKE_PROJECT_ID,
            "billingEnabled": True,
        },
        {
            "name": f"projects/{FAKE_PROJECT_ID}/billingInfo",
            "projectId": FAKE_PROJECT_ID,
            "billingEnabled": False,
            "billingAccountName": "billingAccounts/012345-6789AB-CDEF01",
        },
        {
            "name": f"projects/{FAKE_PROJECT_ID}/billingInfo",
            "projectId": FAKE_PROJECT_ID,
            "billingEnabled": False,
            "billingAccountName": " ",
        },
        {
            "name": f"projects/{FAKE_PROJECT_ID}/billingInfo",
            "projectId": FAKE_PROJECT_ID,
            "billingEnabled": False,
            "billingAccountName": None,
        },
        {
            "name": f"projects/{FAKE_PROJECT_ID}/billingInfo",
            "projectId": FAKE_PROJECT_ID,
        },
        {
            "name": f"projects/{FAKE_PROJECT_ID}/billingInfo",
            "projectId": FAKE_PROJECT_ID,
            "billingEnabled": 0,
        },
        {
            "name": f"projects/{FAKE_PROJECT_ID}/billingInfo",
            "projectId": FAKE_PROJECT_ID,
            "billingEnabled": "false",
        },
        {
            "name": f"projects/{FAKE_PROJECT_ID}/billingInfo",
            "projectId": FAKE_PROJECT_ID,
            "billingEnabled": None,
        },
        {
            "name": "projects/other-free-proj/billingInfo",
            "projectId": FAKE_PROJECT_ID,
            "billingEnabled": False,
        },
        {
            "name": f"projects/{FAKE_PROJECT_ID}/billingInfo",
            "projectId": "other-free-proj",
            "billingEnabled": False,
        },
        {
            "name": f"projects/{FAKE_PROJECT_ID}/billingInfo",
            "billingEnabled": False,
        },
    ],
    ids=[
        "billing-enabled-true",
        "closed-linked-account",
        "whitespace-account",
        "null-account",
        "missing-billing-enabled",
        "int-zero-not-bool",
        "string-false-not-bool",
        "none-not-bool",
        "mismatched-name",
        "mismatched-project-id",
        "missing-project-id",
    ],
)
def test_rejects_paid_closed_missing_or_mismatched_billing_info(monkeypatch, billing_payload):
    import gemini_free_tier

    _set_valid_env(monkeypatch)
    factory = RecordingHTTPSConnectionFactory(_valid_responses(billing_info=billing_payload))
    monkeypatch.setattr(http.client, "HTTPSConnection", factory)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None
    assert len(factory.calls) == 3


@pytest.mark.parametrize("status", [301, 302, 307, 308, 401, 403, 404, 429, 500, 503])
def test_fails_closed_without_retry_or_redirect_on_non_200(monkeypatch, status):
    import gemini_free_tier

    _set_valid_env(monkeypatch)
    headers = {"Location": "https://evil.example/steal"} if 300 <= status < 400 else {}
    factory = RecordingHTTPSConnectionFactory(
        [FakeHTTPResponse(status=status, body=b"{}", headers=headers)]
    )
    monkeypatch.setattr(http.client, "HTTPSConnection", factory)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None
    assert len(factory.calls) == 1
    assert factory.closed_count == 1


@pytest.mark.parametrize(
    "exc_kind",
    ["timeout", "ssl", "oserror-with-secrets"],
)
def test_fails_closed_without_retry_or_secret_leak_on_transport_error(
    monkeypatch, capsys, caplog, exc_kind
):
    import gemini_free_tier

    if exc_kind == "timeout":
        exc = TimeoutError("timed out")
    elif exc_kind == "ssl":
        exc = ssl.SSLError("certificate verify failed")
    else:
        exc = OSError(f"network error {FAKE_KEY} {FAKE_TOKEN}")

    _set_valid_env(monkeypatch)
    factory = RecordingHTTPSConnectionFactory([exc])
    monkeypatch.setattr(http.client, "HTTPSConnection", factory)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None
    assert len(factory.calls) == 1
    assert factory.closed_count == 1

    captured = capsys.readouterr()
    assert FAKE_KEY not in captured.out
    assert FAKE_KEY not in captured.err
    assert FAKE_TOKEN not in captured.out
    assert FAKE_TOKEN not in captured.err
    assert captured.out == ""
    assert captured.err == ""
    assert caplog.records == []


@pytest.mark.parametrize(
    "raw_body,headers",
    [
        (b"not-json", {}),
        (b"[]", {}),
        (b'{"billingEnabled": NaN}', {}),
        (b'{"billingEnabled": true, "billingEnabled": false}', {}),
        (b"\xff\xfe", {}),
        (b"{" + b" " * 70000 + b"}", {}),
        (b"{}", {"Content-Length": "999999"}),
        (b"{}", {"Content-Length": "invalid"}),
    ],
    ids=[
        "invalid-json",
        "json-array",
        "nan-constant",
        "duplicate-keys",
        "invalid-utf8",
        "oversized-body",
        "oversized-content-length",
        "invalid-content-length",
    ],
)
def test_rejects_malformed_ambiguous_or_oversized_json(monkeypatch, raw_body, headers):
    import gemini_free_tier

    _set_valid_env(monkeypatch)
    responses = _valid_responses()[:2] + [
        FakeHTTPResponse(status=200, body=raw_body, headers=headers)
    ]
    factory = RecordingHTTPSConnectionFactory(responses)
    monkeypatch.setattr(http.client, "HTTPSConnection", factory)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


def test_ignores_proxy_env_and_uses_fixed_https_host(monkeypatch):
    import gemini_free_tier

    _set_valid_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8888")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:8888")
    factory = RecordingHTTPSConnectionFactory(_valid_responses())
    monkeypatch.setattr(http.client, "HTTPSConnection", factory)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) == FAKE_KEY
    assert [c["host"] for c in factory.calls] == [
        "apikeys.googleapis.com",
        "cloudresourcemanager.googleapis.com",
        "cloudbilling.googleapis.com",
    ]


def test_optional_adc_does_not_probe_default_or_google_application_credentials(monkeypatch):
    import gemini_free_tier

    monkeypatch.setenv("POE2_GEMINI_TTS_API_KEY", FAKE_KEY)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "C:/nonexistent/other-account.json")

    fake_google_auth = types.ModuleType("google.auth")
    fake_google_auth.default = MagicMock(side_effect=AssertionError("Must not probe ADC"))
    monkeypatch.setitem(sys.modules, "google.auth", fake_google_auth)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None
    fake_google_auth.default.assert_not_called()


def test_optional_explicit_adc_authorized_user_refreshes_via_strict_oauth_host(
    monkeypatch, tmp_path
):
    import gemini_free_tier

    adc_file = tmp_path / "adc.json"
    adc_file.write_text(
        json.dumps(
            {
                "type": "authorized_user",
                "client_id": "mock-client",
                "client_secret": "mock-secret",
                "refresh_token": "mock-refresh",
                "token_uri": "https://oauth2.googleapis.com/token",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("POE2_GEMINI_TTS_API_KEY", FAKE_KEY)
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ADC_FILE", str(adc_file))

    class _FakeCreds:
        def __init__(self):
            self.token = None

        def refresh(self, request):
            resp = request(
                url="https://oauth2.googleapis.com/token",
                method="POST",
                body=b"grant_type=refresh_token",
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            assert resp.status == 200
            self.token = json.loads(resp.data.decode("utf-8"))["access_token"]

    fake_google = types.ModuleType("google")
    fake_oauth2 = types.ModuleType("google.oauth2")
    fake_oauth2_creds = types.ModuleType("google.oauth2.credentials")
    fake_oauth2_creds.Credentials = types.SimpleNamespace(
        from_authorized_user_info=lambda info, scopes=None: _FakeCreds()
    )
    fake_google.oauth2 = fake_oauth2
    fake_oauth2.credentials = fake_oauth2_creds
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.oauth2", fake_oauth2)
    monkeypatch.setitem(sys.modules, "google.oauth2.credentials", fake_oauth2_creds)

    factory = RecordingHTTPSConnectionFactory(
        [_json_response({"access_token": FAKE_TOKEN})] + _valid_responses()
    )
    monkeypatch.setattr(http.client, "HTTPSConnection", factory)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) == FAKE_KEY
    assert [c["host"] for c in factory.calls] == [
        "oauth2.googleapis.com",
        "apikeys.googleapis.com",
        "cloudresourcemanager.googleapis.com",
        "cloudbilling.googleapis.com",
    ]


def test_optional_explicit_adc_service_account_and_missing_dep_fails_closed(
    monkeypatch, tmp_path
):
    import gemini_free_tier

    adc_file = tmp_path / "sa.json"
    adc_file.write_text(
        json.dumps(
            {
                "type": "service_account",
                "client_email": "mock@example.iam.gserviceaccount.com",
                "private_key": "mock-key",
                "token_uri": "https://oauth2.googleapis.com/token",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("POE2_GEMINI_TTS_API_KEY", FAKE_KEY)
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ADC_FILE", str(adc_file))

    real_import = builtins.__import__

    def _missing_google_import(name, *args, **kwargs):
        if name == "google" or name.startswith("google."):
            raise ImportError("google-auth not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _missing_google_import)
    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


@pytest.mark.parametrize(
    "adc_payload",
    [
        {
            "type": "external_account",
            "token_url": "https://evil.example/token",
        },
        {
            "type": "authorized_user",
            "client_id": "mock-client",
            "client_secret": "mock-secret",
            "refresh_token": "mock-refresh",
            "token_uri": "https://evil.example/token",
        },
        {
            "type": "service_account",
            "token_uri": "https://oauth2.googleapis.com/token",
            "universe_domain": "evil.example",
        },
    ],
    ids=[
        "external-account",
        "untrusted-token-uri",
        "untrusted-universe-domain",
    ],
)
def test_optional_explicit_adc_rejects_unsafe_config(monkeypatch, tmp_path, adc_payload):
    import gemini_free_tier

    adc_file = tmp_path / "unsafe_adc.json"
    adc_file.write_text(json.dumps(adc_payload), encoding="utf-8")
    monkeypatch.setenv("POE2_GEMINI_TTS_API_KEY", FAKE_KEY)
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ADC_FILE", str(adc_file))

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


def test_malformed_explicit_token_does_not_fallback_to_adc(monkeypatch, tmp_path):
    import gemini_free_tier

    adc_file = tmp_path / "adc.json"
    adc_file.write_text(
        json.dumps(
            {
                "type": "authorized_user",
                "client_id": "mock-client",
                "client_secret": "mock-secret",
                "refresh_token": "mock-refresh",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("POE2_GEMINI_TTS_API_KEY", FAKE_KEY)
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", "bad token\r\n")
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ADC_FILE", str(adc_file))

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


def test_optional_explicit_adc_rejects_redirect_on_token_refresh(monkeypatch, tmp_path):
    import gemini_free_tier

    adc_file = tmp_path / "adc.json"
    adc_file.write_text(
        json.dumps(
            {
                "type": "authorized_user",
                "client_id": "mock-client",
                "client_secret": "mock-secret",
                "refresh_token": "mock-refresh",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("POE2_GEMINI_TTS_API_KEY", FAKE_KEY)
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ADC_FILE", str(adc_file))

    class _FakeCreds:
        token = None

        def refresh(self, request):
            request(
                url="https://oauth2.googleapis.com/token",
                method="POST",
                body=b"grant_type=refresh_token",
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )

    fake_google = types.ModuleType("google")
    fake_oauth2 = types.ModuleType("google.oauth2")
    fake_oauth2_creds = types.ModuleType("google.oauth2.credentials")
    fake_oauth2_creds.Credentials = types.SimpleNamespace(
        from_authorized_user_info=lambda info, scopes=None: _FakeCreds()
    )
    fake_google.oauth2 = fake_oauth2
    fake_oauth2.credentials = fake_oauth2_creds
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.oauth2", fake_oauth2)
    monkeypatch.setitem(sys.modules, "google.oauth2.credentials", fake_oauth2_creds)

    factory = RecordingHTTPSConnectionFactory(
        [FakeHTTPResponse(status=302, body=b"", headers={"Location": "https://evil.example"})]
    )
    monkeypatch.setattr(http.client, "HTTPSConnection", factory)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None
    assert len(factory.calls) == 1
