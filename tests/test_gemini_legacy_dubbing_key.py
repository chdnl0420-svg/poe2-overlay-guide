import builtins
import http.client
import json
import os
import stat
import sys
import types
from pathlib import Path

import pytest


FAKE_MODEL = "gemini-3.8-flash-lite-tts"
FAKE_LEGACY_KEY = "AIzaMockLegacyDubbingKey_0123456789-abc.def~ghi"
FAKE_ENV_KEY = "AIzaMockEnvTtsKey_9876543210-xyz.uvw~rst"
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


def _valid_responses(*, billing_info=None):
    if billing_info is None:
        billing_info = {
            "name": f"projects/{FAKE_PROJECT_ID}/billingInfo",
            "projectId": FAKE_PROJECT_ID,
            "billingEnabled": False,
        }
    return [
        _json_response(
            {
                "parent": f"projects/{FAKE_PROJECT_NUMBER}",
                "name": f"projects/{FAKE_PROJECT_NUMBER}/locations/global/keys/{FAKE_KEY_ID}",
            }
        ),
        _json_response(
            {
                "name": f"projects/{FAKE_PROJECT_NUMBER}",
                "projectId": FAKE_PROJECT_ID,
                "state": "ACTIVE",
            }
        ),
        _json_response(billing_info),
    ]


def _write_legacy_state(appdata_dir: Path, content) -> Path:
    poe2_dir = appdata_dir / "Poe2Guide"
    poe2_dir.mkdir(parents=True, exist_ok=True)
    state_path = poe2_dir / "user_state.json"
    if isinstance(content, bytes):
        state_path.write_bytes(content)
    else:
        state_path.write_text(json.dumps(content), encoding="utf-8")
    return state_path


def _fake_stat_from(
    real_st,
    *,
    st_mode=None,
    st_ino=None,
    st_dev=None,
    st_nlink=None,
    st_size=None,
    st_file_attributes=None,
):
    return types.SimpleNamespace(
        st_mode=real_st.st_mode if st_mode is None else st_mode,
        st_ino=real_st.st_ino if st_ino is None else st_ino,
        st_dev=real_st.st_dev if st_dev is None else st_dev,
        st_nlink=real_st.st_nlink if st_nlink is None else st_nlink,
        st_size=real_st.st_size if st_size is None else st_size,
        st_file_attributes=(
            getattr(real_st, "st_file_attributes", 0)
            if st_file_attributes is None
            else st_file_attributes
        ),
    )


@pytest.fixture(autouse=True)
def _isolate_appdata_env_and_block_network(tmp_path, monkeypatch):
    isolated_appdata = tmp_path / "isolated_appdata"
    isolated_appdata.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("APPDATA", str(isolated_appdata))

    for var in (
        "POE2_GEMINI_TTS_API_KEY",
        "POE2_GEMINI_VERIFY_ACCESS_TOKEN",
        "POE2_GEMINI_VERIFY_ADC_FILE",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "LOCALAPPDATA",
    ):
        monkeypatch.delenv(var, raising=False)

    def _forbidden_network(*args, **kwargs):
        raise AssertionError("External network access is forbidden in unit tests")

    monkeypatch.setattr(http.client, "HTTPSConnection", _forbidden_network)
    monkeypatch.setattr(http.client, "HTTPConnection", _forbidden_network)
    return isolated_appdata


def test_uses_legacy_dubbing_key_when_env_unset_and_verified_free(
    monkeypatch, capsys, caplog, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    _write_legacy_state(
        _isolate_appdata_env_and_block_network,
        {
            "dubbing_enabled": True,
            "dubbing_api_key": FAKE_LEGACY_KEY,
            "typesafe_api_key": "unrelated-other-service-key",
            "log_path": "C:/mock/KakaoClient.txt",
        },
    )
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", FAKE_TOKEN)
    factory = RecordingHTTPSConnectionFactory(_valid_responses())
    monkeypatch.setattr(http.client, "HTTPSConnection", factory)

    result = gemini_free_tier.verified_free_tts_key(FAKE_MODEL)

    assert result == FAKE_LEGACY_KEY
    assert len(factory.calls) == 3
    assert [c["host"] for c in factory.calls] == [
        "apikeys.googleapis.com",
        "cloudresourcemanager.googleapis.com",
        "cloudbilling.googleapis.com",
    ]
    assert factory.calls[0]["path"] == (
        f"/v2/keys:lookupKey?keyString={FAKE_LEGACY_KEY}"
    )

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert caplog.records == []


def test_legacy_dubbing_key_rejected_when_project_has_paid_billing(
    monkeypatch, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    _write_legacy_state(
        _isolate_appdata_env_and_block_network,
        {"dubbing_api_key": FAKE_LEGACY_KEY},
    )
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", FAKE_TOKEN)
    factory = RecordingHTTPSConnectionFactory(
        _valid_responses(
            billing_info={
                "name": f"projects/{FAKE_PROJECT_ID}/billingInfo",
                "projectId": FAKE_PROJECT_ID,
                "billingEnabled": True,
                "billingAccountName": "billingAccounts/012345-6789AB-CDEF01",
            }
        )
    )
    monkeypatch.setattr(http.client, "HTTPSConnection", factory)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None
    assert len(factory.calls) == 3


def test_legacy_dubbing_key_works_with_explicit_adc_file(
    monkeypatch, tmp_path, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    _write_legacy_state(
        _isolate_appdata_env_and_block_network,
        {"dubbing_api_key": FAKE_LEGACY_KEY},
    )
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

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) == FAKE_LEGACY_KEY
    assert [c["host"] for c in factory.calls] == [
        "oauth2.googleapis.com",
        "apikeys.googleapis.com",
        "cloudresourcemanager.googleapis.com",
        "cloudbilling.googleapis.com",
    ]


def test_no_stale_positive_cache_for_legacy_key_on_paid_transition(
    monkeypatch, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    _write_legacy_state(
        _isolate_appdata_env_and_block_network,
        {"dubbing_api_key": FAKE_LEGACY_KEY},
    )
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", FAKE_TOKEN)
    responses = _valid_responses() + _valid_responses(
        billing_info={
            "name": f"projects/{FAKE_PROJECT_ID}/billingInfo",
            "projectId": FAKE_PROJECT_ID,
            "billingEnabled": True,
        }
    )
    factory = RecordingHTTPSConnectionFactory(responses)
    monkeypatch.setattr(http.client, "HTTPSConnection", factory)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) == FAKE_LEGACY_KEY
    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None
    assert len(factory.calls) == 6


def test_explicit_env_key_takes_precedence_without_accessing_legacy_file(
    monkeypatch, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    state_path = _write_legacy_state(
        _isolate_appdata_env_and_block_network,
        {"dubbing_api_key": FAKE_LEGACY_KEY},
    )
    monkeypatch.setenv("POE2_GEMINI_TTS_API_KEY", FAKE_ENV_KEY)
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", FAKE_TOKEN)

    real_lstat = os.lstat
    real_open = os.open

    def _guard_lstat(path, *args, **kwargs):
        if Path(path) == state_path:
            raise AssertionError("Legacy file must not be accessed when env key is set")
        return real_lstat(path, *args, **kwargs)

    def _guard_open(path, *args, **kwargs):
        if Path(path) == state_path:
            raise AssertionError("Legacy file must not be opened when env key is set")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", _guard_lstat)
    monkeypatch.setattr(os, "open", _guard_open)

    factory = RecordingHTTPSConnectionFactory(_valid_responses())
    monkeypatch.setattr(http.client, "HTTPSConnection", factory)

    result = gemini_free_tier.verified_free_tts_key(FAKE_MODEL)

    assert result == FAKE_ENV_KEY
    assert factory.calls[0]["path"] == f"/v2/keys:lookupKey?keyString={FAKE_ENV_KEY}"


@pytest.mark.parametrize(
    "bad_env_key",
    [
        "",
        "   ",
        "bad key",
        "bad\r\nX-Evil: 1",
        "key&extra=1",
    ],
)
def test_explicit_malformed_or_empty_env_key_never_falls_back_to_legacy_file(
    monkeypatch, bad_env_key, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    state_path = _write_legacy_state(
        _isolate_appdata_env_and_block_network,
        {"dubbing_api_key": FAKE_LEGACY_KEY},
    )
    monkeypatch.setenv("POE2_GEMINI_TTS_API_KEY", bad_env_key)
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", FAKE_TOKEN)

    real_lstat = os.lstat
    real_open = os.open

    def _guard_lstat(path, *args, **kwargs):
        if Path(path) == state_path:
            raise AssertionError("Legacy file must not be accessed when env key is specified")
        return real_lstat(path, *args, **kwargs)

    def _guard_open(path, *args, **kwargs):
        if Path(path) == state_path:
            raise AssertionError("Legacy file must not be opened when env key is specified")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", _guard_lstat)
    monkeypatch.setattr(os, "open", _guard_open)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


@pytest.mark.parametrize(
    "bad_model",
    [
        "",
        "gemini-2.5-flash",
        "gemini-3.8-flash-lite",
        "models/gemini-3.8-flash-lite-tts",
        None,
        123,
    ],
)
def test_invalid_model_returns_none_before_accessing_any_file(
    monkeypatch, tmp_path, bad_model, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    _write_legacy_state(
        _isolate_appdata_env_and_block_network,
        {"dubbing_api_key": FAKE_LEGACY_KEY},
    )
    adc_file = tmp_path / "adc.json"
    adc_file.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ADC_FILE", str(adc_file))

    def _forbidden_fs(*args, **kwargs):
        raise AssertionError("No filesystem access allowed for invalid model")

    monkeypatch.setattr(os, "lstat", _forbidden_fs)
    monkeypatch.setattr(os, "stat", _forbidden_fs)
    monkeypatch.setattr(os, "open", _forbidden_fs)
    monkeypatch.setattr(builtins, "open", _forbidden_fs)

    assert gemini_free_tier.verified_free_tts_key(bad_model) is None


def test_no_authorization_returns_none_before_accessing_any_file(
    monkeypatch, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    _write_legacy_state(
        _isolate_appdata_env_and_block_network,
        {"dubbing_api_key": FAKE_LEGACY_KEY},
    )

    def _forbidden_fs(*args, **kwargs):
        raise AssertionError("No filesystem access allowed without authorization")

    monkeypatch.setattr(os, "lstat", _forbidden_fs)
    monkeypatch.setattr(os, "stat", _forbidden_fs)
    monkeypatch.setattr(os, "open", _forbidden_fs)
    monkeypatch.setattr(builtins, "open", _forbidden_fs)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


@pytest.mark.parametrize(
    "bad_token",
    [
        "   ",
        f"Bearer {FAKE_TOKEN}",
        "tok\r\nX-Evil: 1",
        "tok with space",
    ],
)
def test_malformed_token_returns_none_before_accessing_any_file(
    monkeypatch, bad_token, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    _write_legacy_state(
        _isolate_appdata_env_and_block_network,
        {"dubbing_api_key": FAKE_LEGACY_KEY},
    )
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", bad_token)

    def _forbidden_fs(*args, **kwargs):
        raise AssertionError("No filesystem access allowed with malformed token")

    monkeypatch.setattr(os, "lstat", _forbidden_fs)
    monkeypatch.setattr(os, "stat", _forbidden_fs)
    monkeypatch.setattr(os, "open", _forbidden_fs)
    monkeypatch.setattr(builtins, "open", _forbidden_fs)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


def test_invalid_adc_returns_none_before_accessing_legacy_file(
    monkeypatch, tmp_path, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    state_path = _write_legacy_state(
        _isolate_appdata_env_and_block_network,
        {"dubbing_api_key": FAKE_LEGACY_KEY},
    )
    bad_adc = tmp_path / "unsafe_adc.json"
    bad_adc.write_text(
        json.dumps({"type": "external_account", "token_url": "https://evil.example/token"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ADC_FILE", str(bad_adc))

    real_lstat = os.lstat
    real_open = os.open

    def _guard_lstat(path, *args, **kwargs):
        if Path(path) == state_path:
            raise AssertionError("Legacy file must not be accessed when ADC is invalid")
        return real_lstat(path, *args, **kwargs)

    def _guard_open(path, *args, **kwargs):
        if Path(path) == state_path:
            raise AssertionError("Legacy file must not be opened when ADC is invalid")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", _guard_lstat)
    monkeypatch.setattr(os, "open", _guard_open)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


def test_missing_legacy_key_with_valid_adc_avoids_oauth_network(
    monkeypatch, tmp_path, _isolate_appdata_env_and_block_network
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
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ADC_FILE", str(adc_file))

    class _FailIfRefreshedCreds:
        token = None

        def refresh(self, request):
            raise AssertionError("Must not refresh OAuth token when no API key is found")

    fake_google = types.ModuleType("google")
    fake_oauth2 = types.ModuleType("google.oauth2")
    fake_oauth2_creds = types.ModuleType("google.oauth2.credentials")
    fake_oauth2_creds.Credentials = types.SimpleNamespace(
        from_authorized_user_info=lambda info, scopes=None: _FailIfRefreshedCreds()
    )
    fake_google.oauth2 = fake_oauth2
    fake_oauth2.credentials = fake_oauth2_creds
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.oauth2", fake_oauth2)
    monkeypatch.setitem(sys.modules, "google.oauth2.credentials", fake_oauth2_creds)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


def test_never_uses_gemini_api_key_or_other_folders(
    monkeypatch, tmp_path, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", FAKE_TOKEN)
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_LEGACY_KEY)
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_LEGACY_KEY)

    local_appdata = tmp_path / "local_appdata"
    (local_appdata / "Poe2Guide").mkdir(parents=True, exist_ok=True)
    (local_appdata / "Poe2Guide" / "user_state.json").write_text(
        json.dumps({"dubbing_api_key": FAKE_LEGACY_KEY}),
        encoding="utf-8",
    )
    monkeypatch.setenv("LOCALAPPDATA", str(local_appdata))

    (_isolate_appdata_env_and_block_network / "user_state.json").write_text(
        json.dumps({"dubbing_api_key": FAKE_LEGACY_KEY}),
        encoding="utf-8",
    )
    poe2_dir = _isolate_appdata_env_and_block_network / "Poe2Guide"
    poe2_dir.mkdir(parents=True, exist_ok=True)
    (poe2_dir / "settings.json").write_text(
        json.dumps({"dubbing_api_key": FAKE_LEGACY_KEY, "geminiApiKey": FAKE_LEGACY_KEY}),
        encoding="utf-8",
    )

    fake_cwd = tmp_path / "cwd_fallback"
    fake_cwd.mkdir(parents=True, exist_ok=True)
    (fake_cwd / "user_state.json").write_text(
        json.dumps({"dubbing_api_key": FAKE_LEGACY_KEY}),
        encoding="utf-8",
    )
    monkeypatch.chdir(fake_cwd)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


def test_never_reads_non_dubbing_fields_from_user_state_json(
    monkeypatch, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    _write_legacy_state(
        _isolate_appdata_env_and_block_network,
        {
            "gemini_api_key": FAKE_LEGACY_KEY,
            "GEMINI_API_KEY": FAKE_LEGACY_KEY,
            "geminiApiKey": FAKE_LEGACY_KEY,
            "api_key": FAKE_LEGACY_KEY,
            "typesafe_api_key": FAKE_LEGACY_KEY,
            "tts_api_key": FAKE_LEGACY_KEY,
            "DUBBING_API_KEY": FAKE_LEGACY_KEY,
        },
    )
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", FAKE_TOKEN)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


@pytest.mark.parametrize(
    "bad_appdata",
    [
        None,
        "",
        "   ",
        "relative/appdata",
        "Poe2Guide",
        "\\\\server\\share\\roaming",
        "//server/share/roaming",
        "C:\\Users\\mock\\..\\escape",
    ],
)
def test_rejects_missing_or_unsafe_appdata_without_fallback(
    monkeypatch, bad_appdata
):
    import gemini_free_tier

    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", FAKE_TOKEN)
    if bad_appdata is None:
        monkeypatch.delenv("APPDATA", raising=False)
    else:
        monkeypatch.setenv("APPDATA", bad_appdata)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


def test_rejects_oversized_legacy_state_file(
    monkeypatch, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    prefix = f'{{"dubbing_api_key":"{FAKE_LEGACY_KEY}","pad":"'.encode("utf-8")
    suffix = b'"}'
    pad_len = 65537 - len(prefix) - len(suffix)
    _write_legacy_state(
        _isolate_appdata_env_and_block_network,
        prefix + (b"x" * pad_len) + suffix,
    )
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", FAKE_TOKEN)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


def test_rejects_symlink_legacy_state_file(
    monkeypatch, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    state_path = _write_legacy_state(
        _isolate_appdata_env_and_block_network,
        {"dubbing_api_key": FAKE_LEGACY_KEY},
    )
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", FAKE_TOKEN)

    real_lstat = os.lstat

    def _symlink_lstat(path, *args, **kwargs):
        st = real_lstat(path, *args, **kwargs)
        if Path(path) == state_path:
            return _fake_stat_from(st, st_mode=stat.S_IFLNK | 0o777)
        return st

    def _forbidden_open(path, *args, **kwargs):
        if Path(path) == state_path:
            raise AssertionError("Must not open symlinked legacy state file")
        return os.open(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", _symlink_lstat)
    monkeypatch.setattr(os, "open", _forbidden_open)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


@pytest.mark.parametrize("target_kind", ["file", "poe2_dir", "appdata_dir"])
def test_rejects_reparse_point_or_junction_along_legacy_path(
    monkeypatch, target_kind, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    state_path = _write_legacy_state(
        _isolate_appdata_env_and_block_network,
        {"dubbing_api_key": FAKE_LEGACY_KEY},
    )
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", FAKE_TOKEN)

    target_map = {
        "file": state_path,
        "poe2_dir": state_path.parent,
        "appdata_dir": _isolate_appdata_env_and_block_network,
    }
    target_path = target_map[target_kind]
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    real_lstat = os.lstat

    def _reparse_lstat(path, *args, **kwargs):
        st = real_lstat(path, *args, **kwargs)
        if Path(path) == target_path:
            return _fake_stat_from(
                st,
                st_file_attributes=getattr(st, "st_file_attributes", 0) | reparse_flag,
            )
        return st

    def _forbidden_open(path, *args, **kwargs):
        if Path(path) == state_path:
            raise AssertionError("Must not open legacy file through reparse point")
        return os.open(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", _reparse_lstat)
    monkeypatch.setattr(os, "open", _forbidden_open)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


@pytest.mark.parametrize("stage", ["lstat", "fstat"])
def test_rejects_hardlink_legacy_state_file(
    monkeypatch, stage, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    state_path = _write_legacy_state(
        _isolate_appdata_env_and_block_network,
        {"dubbing_api_key": FAKE_LEGACY_KEY},
    )
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", FAKE_TOKEN)

    real_lstat = os.lstat
    real_fstat = os.fstat

    if stage == "lstat":
        def _hardlink_lstat(path, *args, **kwargs):
            st = real_lstat(path, *args, **kwargs)
            if Path(path) == state_path:
                return _fake_stat_from(st, st_nlink=2)
            return st

        monkeypatch.setattr(os, "lstat", _hardlink_lstat)
    else:
        def _hardlink_fstat(fd):
            st = real_fstat(fd)
            return _fake_stat_from(st, st_nlink=2)

        monkeypatch.setattr(os, "fstat", _hardlink_fstat)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


def test_rejects_directory_or_non_regular_legacy_state_file(
    monkeypatch, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    dir_as_file = _isolate_appdata_env_and_block_network / "Poe2Guide" / "user_state.json"
    dir_as_file.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", FAKE_TOKEN)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None

    dir_as_file.rmdir()
    state_path = _write_legacy_state(
        _isolate_appdata_env_and_block_network,
        {"dubbing_api_key": FAKE_LEGACY_KEY},
    )
    real_lstat = os.lstat

    def _fifo_lstat(path, *args, **kwargs):
        st = real_lstat(path, *args, **kwargs)
        if Path(path) == state_path:
            return _fake_stat_from(st, st_mode=stat.S_IFIFO | 0o600)
        return st

    monkeypatch.setattr(os, "lstat", _fifo_lstat)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


def test_rejects_toctou_inode_swap_between_lstat_and_fstat(
    monkeypatch, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    _write_legacy_state(
        _isolate_appdata_env_and_block_network,
        {"dubbing_api_key": FAKE_LEGACY_KEY},
    )
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", FAKE_TOKEN)

    real_fstat = os.fstat

    def _swapped_fstat(fd):
        st = real_fstat(fd)
        return _fake_stat_from(st, st_ino=st.st_ino + 1)

    monkeypatch.setattr(os, "fstat", _swapped_fstat)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b"",
        b"not-json",
        b"[]",
        b'"just-a-string"',
        b"123",
        b"\xff\xfe",
        f'{{"dubbing_api_key": "{FAKE_LEGACY_KEY}", "x": NaN}}'.encode("utf-8"),
        f'{{"dubbing_api_key": "{FAKE_LEGACY_KEY}", "x": Infinity}}'.encode("utf-8"),
        f'{{"dubbing_api_key": "{FAKE_LEGACY_KEY}"}}\x00'.encode("utf-8"),
        f'{{"dubbing_api_key": "{FAKE_LEGACY_KEY}"}} trailing'.encode("utf-8"),
    ],
)
def test_rejects_malformed_legacy_state_content(
    monkeypatch, raw_bytes, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    _write_legacy_state(_isolate_appdata_env_and_block_network, raw_bytes)
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", FAKE_TOKEN)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


@pytest.mark.parametrize(
    "raw_bytes",
    [
        (
            f'{{"dubbing_api_key": "{FAKE_LEGACY_KEY}", '
            f'"dubbing_api_key": "{FAKE_ENV_KEY}"}}'
        ).encode("utf-8"),
        (
            f'{{"dubbing_api_key": "{FAKE_LEGACY_KEY}", '
            f'"dubbing_api_key": "{FAKE_LEGACY_KEY}"}}'
        ).encode("utf-8"),
        (
            f'{{"dubbing_api_key": "{FAKE_LEGACY_KEY}", '
            f'"DUBBING_API_KEY": "{FAKE_ENV_KEY}"}}'
        ).encode("utf-8"),
        (
            f'{{"dubbing_api_key": "{FAKE_LEGACY_KEY}", '
            f'"Dubbing_Api_Key": "{FAKE_LEGACY_KEY}"}}'
        ).encode("utf-8"),
        (
            f'{{"dubbing_api_key": "{FAKE_LEGACY_KEY}", '
            f'" dubbing_api_key ": "{FAKE_ENV_KEY}"}}'
        ).encode("utf-8"),
        (
            f'{{"dubbing_api_key": "{FAKE_LEGACY_KEY}", '
            f'"dubbingApiKey": "{FAKE_ENV_KEY}"}}'
        ).encode("utf-8"),
        (
            f'{{"dubbing_api_key": "{FAKE_LEGACY_KEY}", '
            f'"dubbing-api-key": "{FAKE_ENV_KEY}"}}'
        ).encode("utf-8"),
        (
            f'{{"dubbing_api_key": "{FAKE_LEGACY_KEY}", '
            '"nested": {"dup": 1, "dup": 2}}'
        ).encode("utf-8"),
    ],
)
def test_rejects_conflicting_duplicate_or_case_variant_keys(
    monkeypatch, raw_bytes, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    _write_legacy_state(_isolate_appdata_env_and_block_network, raw_bytes)
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", FAKE_TOKEN)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


@pytest.mark.parametrize(
    "bad_value",
    [
        "",
        "   ",
        f" {FAKE_LEGACY_KEY}",
        f"{FAKE_LEGACY_KEY} ",
        "key with space",
        "key\r\nX-Injected: 1",
        "key&extra=1",
        "key#frag",
        "key/path",
        "key%20encoded",
        "key\x00null",
        "a" * 513,
        None,
        123,
        True,
        [FAKE_LEGACY_KEY],
        {"key": FAKE_LEGACY_KEY},
    ],
)
def test_rejects_invalid_or_non_string_dubbing_api_key_values(
    monkeypatch, bad_value, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    _write_legacy_state(
        _isolate_appdata_env_and_block_network,
        {"dubbing_api_key": bad_value},
    )
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", FAKE_TOKEN)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None


def test_never_discloses_legacy_key_on_transport_error(
    monkeypatch, capsys, caplog, _isolate_appdata_env_and_block_network
):
    import gemini_free_tier

    _write_legacy_state(
        _isolate_appdata_env_and_block_network,
        {"dubbing_api_key": FAKE_LEGACY_KEY},
    )
    monkeypatch.setenv("POE2_GEMINI_VERIFY_ACCESS_TOKEN", FAKE_TOKEN)
    factory = RecordingHTTPSConnectionFactory(
        [OSError(f"boom {FAKE_LEGACY_KEY} {FAKE_TOKEN}")]
    )
    monkeypatch.setattr(http.client, "HTTPSConnection", factory)

    assert gemini_free_tier.verified_free_tts_key(FAKE_MODEL) is None
    assert len(factory.calls) == 1

    captured = capsys.readouterr()
    assert FAKE_LEGACY_KEY not in captured.out
    assert FAKE_LEGACY_KEY not in captured.err
    assert FAKE_TOKEN not in captured.out
    assert FAKE_TOKEN not in captured.err
    assert captured.out == ""
    assert captured.err == ""
    assert caplog.records == []
