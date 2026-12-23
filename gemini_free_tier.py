import http.client
import json
import os
from pathlib import Path
import re
import ssl
import stat
import urllib.parse


ALLOWED_FREE_TTS_MODEL = "gemini-3.8-flash-lite-tts"
TTS_API_KEY_ENV = "POE2_GEMINI_TTS_API_KEY"
VERIFY_ACCESS_TOKEN_ENV = "POE2_GEMINI_VERIFY_ACCESS_TOKEN"
VERIFY_ADC_FILE_ENV = "POE2_GEMINI_VERIFY_ADC_FILE"

_APIKEYS_HOST = "apikeys.googleapis.com"
_CRM_HOST = "cloudresourcemanager.googleapis.com"
_BILLING_HOST = "cloudbilling.googleapis.com"
_OAUTH_HOST = "oauth2.googleapis.com"
_ALLOWED_METADATA_HOSTS = frozenset({
    _APIKEYS_HOST,
    _CRM_HOST,
    _BILLING_HOST,
})
_OFFICIAL_TOKEN_URI = "https://oauth2.googleapis.com/token"
_OFFICIAL_UNIVERSE_DOMAIN = "googleapis.com"
_READ_ONLY_SCOPE = "https://www.googleapis.com/auth/cloud-platform.read-only"

_HTTP_TIMEOUT_SECONDS = 5.0
_MAX_RESPONSE_BYTES = 65536
_MAX_TOKEN_LEN = 4096
_LEGACY_APPDATA_ENV = "APPDATA"
_LEGACY_STATE_DIR_NAME = "Poe2Guide"
_LEGACY_STATE_FILE_NAME = "user_state.json"
_LEGACY_DUBBING_KEY_FIELD = "dubbing_api_key"
_MAX_LEGACY_STATE_BYTES = _MAX_RESPONSE_BYTES
_WIN_REPARSE_POINT_FLAG = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)

_API_KEY_RE = re.compile(r"^[A-Za-z0-9._~-]{1,512}$")
_ACCESS_TOKEN_RE = re.compile(r"^[A-Za-z0-9._~+/-]+=*$")
_PARENT_RE = re.compile(r"^projects/([1-9][0-9]{0,19})(?:/locations/global)?$")
_KEY_NAME_RE = re.compile(
    r"^projects/([1-9][0-9]{0,19})/locations/global/keys/([A-Za-z0-9][A-Za-z0-9_-]{0,127})$"
)
_PROJECT_ID_RE = re.compile(r"^[a-z][a-z0-9-]{0,61}[a-z0-9]$")
_CONTENT_LENGTH_RE = re.compile(r"^[0-9]{1,10}$")
_HEADER_NAME_RE = re.compile(r"^[A-Za-z0-9-]+$")
_HEADER_VALUE_RE = re.compile(r"^[\x20-\x7E]{0,4096}$")


class _OpaqueVerificationError(Exception):
    pass


class _StrictHTTPResponse:
    def __init__(self, status: int, headers: dict, data: bytes):
        self.status = status
        self.headers = headers
        self.data = data


def _is_valid_api_key(value: object) -> bool:
    return type(value) is str and _API_KEY_RE.fullmatch(value) is not None


def _is_valid_access_token(value: object) -> bool:
    return (
        type(value) is str
        and 1 <= len(value) <= _MAX_TOKEN_LEN
        and _ACCESS_TOKEN_RE.fullmatch(value) is not None
    )


def _build_tls_context() -> ssl.SSLContext:
    context = ssl.create_default_context()
    context.check_hostname = True
    context.verify_mode = ssl.CERT_REQUIRED
    if hasattr(ssl, "TLSVersion"):
        context.minimum_version = ssl.TLSVersion.TLSv1_2
    return context


def _reject_json_constant(_value: str) -> None:
    raise _OpaqueVerificationError()


def _unique_object_pairs(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise _OpaqueVerificationError()
        result[key] = value
    return result


def _parse_unambiguous_json_object(raw: bytes) -> dict | None:
    if not isinstance(raw, (bytes, bytearray)) or len(raw) > _MAX_RESPONSE_BYTES:
        return None
    try:
        text = bytes(raw).decode("utf-8")
        parsed = json.loads(
            text,
            object_pairs_hook=_unique_object_pairs,
            parse_constant=_reject_json_constant,
        )
    except Exception:
        return None
    if type(parsed) is not dict:
        return None
    return parsed


def _read_bounded_body(response: http.client.HTTPResponse) -> bytes | None:
    content_length = response.getheader("Content-Length")
    if content_length is not None:
        cleaned = content_length.strip()
        if _CONTENT_LENGTH_RE.fullmatch(cleaned) is None:
            return None
        if int(cleaned) > _MAX_RESPONSE_BYTES:
            return None
    data = response.read(_MAX_RESPONSE_BYTES + 1)
    if not isinstance(data, (bytes, bytearray)) or len(data) > _MAX_RESPONSE_BYTES:
        return None
    return bytes(data)


def _https_get_json(host: str, path: str, access_token: str) -> dict | None:
    if host not in _ALLOWED_METADATA_HOSTS:
        return None
    if type(path) is not str or not path.startswith("/"):
        return None
    if "\r" in path or "\n" in path or "\x00" in path:
        return None
    conn = http.client.HTTPSConnection(
        host,
        443,
        timeout=_HTTP_TIMEOUT_SECONDS,
        context=_build_tls_context(),
    )
    try:
        conn.request(
            "GET",
            path,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Accept": "application/json",
                "Connection": "close",
            },
        )
        response = conn.getresponse()
        if response.status != 200:
            return None
        raw = _read_bounded_body(response)
        if raw is None:
            return None
        return _parse_unambiguous_json_object(raw)
    except Exception:
        return None
    finally:
        try:
            conn.close()
        except Exception:
            pass


class _StrictOAuthRefreshRequest:
    def __call__(
        self,
        url: str,
        method: str = "GET",
        body: bytes | str | None = None,
        headers: dict | None = None,
        timeout: float | None = None,
        **kwargs,
    ) -> _StrictHTTPResponse:
        if method != "POST" or type(url) is not str:
            raise _OpaqueVerificationError()
        parsed = urllib.parse.urlsplit(url)
        if (
            parsed.scheme != "https"
            or parsed.hostname != _OAUTH_HOST
            or parsed.port not in (None, 443)
            or parsed.path != "/token"
            or parsed.query != ""
            or parsed.fragment != ""
            or parsed.username is not None
            or parsed.password is not None
        ):
            raise _OpaqueVerificationError()
        sanitized_headers = {"Connection": "close"}
        if headers is not None:
            for key, value in headers.items():
                if type(key) is not str or type(value) is not str:
                    raise _OpaqueVerificationError()
                if (
                    _HEADER_NAME_RE.fullmatch(key) is None
                    or _HEADER_VALUE_RE.fullmatch(value) is None
                ):
                    raise _OpaqueVerificationError()
                if key.lower() != "connection":
                    sanitized_headers[key] = value
        conn = http.client.HTTPSConnection(
            _OAUTH_HOST,
            443,
            timeout=_HTTP_TIMEOUT_SECONDS,
            context=_build_tls_context(),
        )
        try:
            conn.request("POST", "/token", body=body, headers=sanitized_headers)
            response = conn.getresponse()
            if response.status != 200:
                raise _OpaqueVerificationError()
            raw = _read_bounded_body(response)
            if raw is None:
                raise _OpaqueVerificationError()
            resp_headers = {
                str(k).lower(): str(v) for k, v in response.getheaders()
            }
            return _StrictHTTPResponse(
                status=response.status,
                headers=resp_headers,
                data=raw,
            )
        except _OpaqueVerificationError:
            raise
        except Exception:
            raise _OpaqueVerificationError() from None
        finally:
            try:
                conn.close()
            except Exception:
                pass


def _load_explicit_adc_credentials(adc_path: str) -> object | None:
    if (
        type(adc_path) is not str
        or not (1 <= len(adc_path) <= 4096)
        or "\x00" in adc_path
        or not os.path.isfile(adc_path)
        or os.path.islink(adc_path)
    ):
        return None
    try:
        with open(adc_path, "rb") as handle:
            raw = handle.read(_MAX_RESPONSE_BYTES + 1)
    except Exception:
        return None
    info = _parse_unambiguous_json_object(raw)
    if info is None:
        return None
    cred_type = info.get("type")
    token_uri = info.get("token_uri", _OFFICIAL_TOKEN_URI)
    universe_domain = info.get("universe_domain", _OFFICIAL_UNIVERSE_DOMAIN)
    if token_uri != _OFFICIAL_TOKEN_URI or universe_domain != _OFFICIAL_UNIVERSE_DOMAIN:
        return None
    try:
        if cred_type == "service_account":
            from google.oauth2 import service_account

            return service_account.Credentials.from_service_account_info(
                info,
                scopes=(_READ_ONLY_SCOPE,),
            )
        if cred_type == "authorized_user":
            from google.oauth2 import credentials as oauth2_credentials

            return oauth2_credentials.Credentials.from_authorized_user_info(
                info,
                scopes=(_READ_ONLY_SCOPE,),
            )
        return None
    except Exception:
        return None


def _refresh_adc_credentials(creds: object) -> str | None:
    try:
        creds.refresh(_StrictOAuthRefreshRequest())
    except Exception:
        return None
    token = getattr(creds, "token", None)
    if not _is_valid_access_token(token):
        return None
    return token


def _load_token_from_explicit_adc_file(adc_path: str) -> str | None:
    creds = _load_explicit_adc_credentials(adc_path)
    if creds is None:
        return None
    return _refresh_adc_credentials(creds)


def _prepare_verification_auth() -> tuple[str | None, object | None] | None:
    raw_token = os.environ.get(VERIFY_ACCESS_TOKEN_ENV)
    if raw_token is not None and raw_token != "":
        if not _is_valid_access_token(raw_token):
            return None
        return (raw_token, None)
    adc_path = os.environ.get(VERIFY_ADC_FILE_ENV)
    if adc_path is None or adc_path == "":
        return None
    creds = _load_explicit_adc_credentials(adc_path)
    if creds is None:
        return None
    return (None, creds)


def _is_unsafe_link_or_reparse(path: Path, st: os.stat_result) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    if getattr(st, "st_file_attributes", 0) & _WIN_REPARSE_POINT_FLAG:
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is not None and isjunction(path):
        return True
    return False


def _load_legacy_dubbing_api_key() -> str | None:
    raw_appdata = os.environ.get(_LEGACY_APPDATA_ENV)
    if (
        type(raw_appdata) is not str
        or not (1 <= len(raw_appdata) <= 4096)
        or raw_appdata != raw_appdata.strip()
        or "\x00" in raw_appdata
        or "\r" in raw_appdata
        or "\n" in raw_appdata
        or raw_appdata.startswith("\\\\")
        or raw_appdata.startswith("//")
    ):
        return None
    appdata_path = Path(raw_appdata)
    if not appdata_path.is_absolute() or ".." in appdata_path.parts:
        return None
    if any(":" in part for part in appdata_path.parts[1:]):
        return None
    try:
        appdata_st = os.lstat(appdata_path)
        if (
            _is_unsafe_link_or_reparse(appdata_path, appdata_st)
            or not stat.S_ISDIR(appdata_st.st_mode)
        ):
            return None
        poe2_dir = appdata_path / _LEGACY_STATE_DIR_NAME
        dir_st = os.lstat(poe2_dir)
        if (
            _is_unsafe_link_or_reparse(poe2_dir, dir_st)
            or not stat.S_ISDIR(dir_st.st_mode)
        ):
            return None
        state_path = poe2_dir / _LEGACY_STATE_FILE_NAME
        file_st = os.lstat(state_path)
        if (
            _is_unsafe_link_or_reparse(state_path, file_st)
            or not stat.S_ISREG(file_st.st_mode)
            or file_st.st_nlink != 1
            or file_st.st_size <= 0
            or file_st.st_size > _MAX_LEGACY_STATE_BYTES
        ):
            return None
        open_flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_BINARY", 0)
        )
        fd = os.open(state_path, open_flags)
        try:
            fd_st = os.fstat(fd)
            if (
                not stat.S_ISREG(fd_st.st_mode)
                or fd_st.st_nlink != 1
                or fd_st.st_size <= 0
                or fd_st.st_size > _MAX_LEGACY_STATE_BYTES
                or fd_st.st_ino != file_st.st_ino
                or fd_st.st_dev != file_st.st_dev
                or (getattr(fd_st, "st_file_attributes", 0) & _WIN_REPARSE_POINT_FLAG)
            ):
                return None
            chunks = []
            total = 0
            while total <= _MAX_LEGACY_STATE_BYTES:
                chunk = os.read(fd, _MAX_LEGACY_STATE_BYTES + 1 - total)
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
            if total == 0 or total > _MAX_LEGACY_STATE_BYTES:
                return None
            raw = b"".join(chunks)
        finally:
            os.close(fd)
    except Exception:
        return None
    if b"\x00" in raw:
        return None
    state = _parse_unambiguous_json_object(raw)
    if state is None:
        return None
    for key in state:
        if (
            key != _LEGACY_DUBBING_KEY_FIELD
            and "".join(ch for ch in key.lower() if ch.isalnum()) == "dubbingapikey"
        ):
            return None
    if _LEGACY_DUBBING_KEY_FIELD not in state:
        return None
    legacy_key = state[_LEGACY_DUBBING_KEY_FIELD]
    if not _is_valid_api_key(legacy_key):
        return None
    return legacy_key


def _resolve_tts_api_key() -> str | None:
    env_key = os.environ.get(TTS_API_KEY_ENV)
    if env_key is not None:
        return env_key if _is_valid_api_key(env_key) else None
    return _load_legacy_dubbing_api_key()


def _resolve_access_token() -> str | None:
    prepared = _prepare_verification_auth()
    if prepared is None:
        return None
    token, creds = prepared
    if token is not None:
        return token
    return _refresh_adc_credentials(creds)


def _extract_verified_project_number(lookup_payload: dict) -> str | None:
    if lookup_payload.get("deleteTime") not in (None, ""):
        return None
    if lookup_payload.get("delete_time") not in (None, ""):
        return None
    if "deleted" in lookup_payload and lookup_payload["deleted"] is not False:
        return None
    if "state" in lookup_payload and lookup_payload["state"] != "ACTIVE":
        return None
    parent = lookup_payload.get("parent")
    name = lookup_payload.get("name")
    if type(parent) is not str or type(name) is not str:
        return None
    parent_match = _PARENT_RE.fullmatch(parent)
    name_match = _KEY_NAME_RE.fullmatch(name)
    if parent_match is None or name_match is None:
        return None
    parent_project_number = parent_match.group(1)
    name_project_number = name_match.group(1)
    if parent_project_number != name_project_number:
        return None
    return parent_project_number


def _extract_verified_project_id(
    crm_payload: dict,
    expected_project_number: str,
) -> str | None:
    if crm_payload.get("name") != f"projects/{expected_project_number}":
        return None
    if crm_payload.get("state") != "ACTIVE":
        return None
    if "lifecycleState" in crm_payload and crm_payload["lifecycleState"] != "ACTIVE":
        return None
    if crm_payload.get("deleteTime") not in (None, ""):
        return None
    if crm_payload.get("delete_time") not in (None, ""):
        return None
    project_id = crm_payload.get("projectId")
    if type(project_id) is not str or _PROJECT_ID_RE.fullmatch(project_id) is None:
        return None
    return project_id


def _is_confirmed_free_billing(
    billing_payload: dict,
    expected_project_id: str,
) -> bool:
    if billing_payload.get("name") != f"projects/{expected_project_id}/billingInfo":
        return False
    if billing_payload.get("projectId") != expected_project_id:
        return False
    if (
        "billingEnabled" not in billing_payload
        or billing_payload["billingEnabled"] is not False
    ):
        return False
    if "billingAccountName" in billing_payload:
        account_name = billing_payload["billingAccountName"]
        if type(account_name) is not str or account_name != "":
            return False
    return True


def verified_free_tts_key(model: str) -> str | None:
    try:
        if type(model) is not str or model != ALLOWED_FREE_TTS_MODEL:
            return None
        prepared_auth = _prepare_verification_auth()
        if prepared_auth is None:
            return None
        api_key = _resolve_tts_api_key()
        if api_key is None:
            return None
        access_token, adc_creds = prepared_auth
        if access_token is None:
            access_token = _refresh_adc_credentials(adc_creds)
            if access_token is None:
                return None
        encoded_key = urllib.parse.quote(api_key, safe="")
        lookup_payload = _https_get_json(
            _APIKEYS_HOST,
            f"/v2/keys:lookupKey?keyString={encoded_key}",
            access_token,
        )
        if lookup_payload is None:
            return None
        project_number = _extract_verified_project_number(lookup_payload)
        if project_number is None:
            return None
        crm_payload = _https_get_json(
            _CRM_HOST,
            f"/v3/projects/{project_number}",
            access_token,
        )
        if crm_payload is None:
            return None
        project_id = _extract_verified_project_id(crm_payload, project_number)
        if project_id is None:
            return None
        billing_payload = _https_get_json(
            _BILLING_HOST,
            f"/v1/projects/{project_id}/billingInfo",
            access_token,
        )
        if billing_payload is None:
            return None
        if not _is_confirmed_free_billing(billing_payload, project_id):
            return None
        return api_key
    except Exception:
        return None
