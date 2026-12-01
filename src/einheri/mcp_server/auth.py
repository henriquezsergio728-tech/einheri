from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from dataclasses import dataclass
from typing import Any

import anyio
import jwt
from jwt import PyJWKClient, PyJWKClientError
from mcp.server.auth.provider import AccessToken

from einheri.config import Settings


class McpServerAuthConfigError(ValueError):
    pass


@dataclass(frozen=True)
class McpClientIdentity:
    issuer: str
    subject_hash: str | None
    client_id: str | None
    scopes: list[str]

    def audit_metadata(self) -> dict[str, Any]:
        return {
            "issuer": self.issuer,
            "subject_hash": self.subject_hash,
            "client_id": self.client_id,
            "scopes": self.scopes,
        }


class JwtHs256TokenVerifier:
    def __init__(
        self,
        *,
        issuer: str,
        resource: str,
        secret: str,
    ) -> None:
        self.issuer = issuer.rstrip("/")
        self.resource = resource.rstrip("/")
        self.secret = secret.encode("utf-8")

    async def verify_token(self, token: str) -> AccessToken | None:
        claims = self._verify_claims(token)
        if claims is None:
            return None
        scopes = _scopes(claims.get("scope", claims.get("scp", [])))
        return AccessToken(
            token="[redacted]",
            client_id=str(claims.get("client_id") or claims.get("azp") or claims.get("sub") or ""),
            scopes=scopes,
            expires_at=int(claims["exp"]) if "exp" in claims else None,
            resource=self.resource,
            subject=str(claims["sub"]) if claims.get("sub") is not None else None,
            claims={
                "iss": claims.get("iss"),
                "sub_hash": _hash_subject(claims.get("sub")),
                "client_id": claims.get("client_id") or claims.get("azp"),
                "scope": scopes,
            },
        )

    def _verify_claims(self, token: str) -> dict[str, Any] | None:
        try:
            header_raw, payload_raw, signature_raw = token.split(".")
            header = json.loads(_b64decode(header_raw))
            payload = json.loads(_b64decode(payload_raw))
            signature = _b64decode(signature_raw)
        except (ValueError, json.JSONDecodeError):
            return None
        if header.get("alg") != "HS256":
            return None
        signed = f"{header_raw}.{payload_raw}".encode("ascii")
        expected = hmac.new(self.secret, signed, hashlib.sha256).digest()
        if not hmac.compare_digest(signature, expected):
            return None
        now = int(time.time())
        if payload.get("iss", "").rstrip("/") != self.issuer:
            return None
        if "exp" not in payload or int(payload["exp"]) <= now:
            return None
        if "nbf" in payload and int(payload["nbf"]) > now:
            return None
        if not _audience_matches(payload.get("aud"), self.resource):
            return None
        return payload


class McpJwksTokenVerifier:
    def __init__(
        self,
        *,
        issuer: str,
        resource: str,
        jwks_url: str,
        algorithms: list[str],
        cache_ttl_seconds: int,
        timeout_seconds: float,
    ) -> None:
        self.issuer = issuer.rstrip("/")
        self.resource = resource.rstrip("/")
        self.algorithms = [algorithm.upper() for algorithm in algorithms]
        # PyJWT >= 2.14 skips the unknown-kid refresh for `cooldown_duration` seconds (default
        # 30) after any successful fetch, including the first one, so a rotated key is rejected
        # until the cooldown ends. With 0, an unknown kid gets exactly one refresh attempt per
        # lookup, serialized by PyJWKClient's lock and bounded by `timeout`. A failed refresh
        # still raises PyJWKClientError, so verification fails closed.
        self.jwks_client = PyJWKClient(
            jwks_url,
            cache_jwk_set=True,
            lifespan=cache_ttl_seconds,
            timeout=timeout_seconds,
            cooldown_duration=0,
        )

    async def verify_token(self, token: str) -> AccessToken | None:
        claims = await anyio.to_thread.run_sync(self._verify_claims, token)
        if claims is None:
            return None
        scopes = _scopes(claims.get("scope", claims.get("scp", [])))
        client_id = claims.get("client_id") or claims.get("azp")
        if not isinstance(client_id, str) or not client_id.strip():
            return None
        return AccessToken(
            token="[redacted]",
            client_id=client_id,
            scopes=scopes,
            expires_at=int(claims["exp"]) if "exp" in claims else None,
            resource=self.resource,
            subject=str(claims["sub"]) if claims.get("sub") is not None else None,
            claims={
                "iss": claims.get("iss"),
                "sub_hash": _hash_subject(claims.get("sub")),
                "client_id": client_id,
                "scope": scopes,
            },
        )

    def _verify_claims(self, token: str) -> dict[str, Any] | None:
        try:
            header = jwt.get_unverified_header(token)
            algorithm = str(header.get("alg", "")).upper()
            if algorithm not in self.algorithms:
                return None
            signing_key = self.jwks_client.get_signing_key_from_jwt(token)
            claims = jwt.decode(
                token,
                signing_key.key,
                algorithms=self.algorithms,
                audience=self.resource,
                issuer=self.issuer,
                options={"require": ["exp"]},
            )
        except (PyJWKClientError, jwt.InvalidTokenError, ValueError, TypeError):
            return None
        if not isinstance(claims, dict):
            return None
        return claims


def build_token_verifier(settings: Settings) -> JwtHs256TokenVerifier | McpJwksTokenVerifier | None:
    auth = settings.mcp_server_auth
    if not auth.enabled:
        return None
    if auth.issuer_url is None or auth.resource_url is None:
        raise McpServerAuthConfigError("MCP_SERVER_AUTH_CONFIG_INVALID")
    if auth.verifier_mode == "jwks":
        if auth.jwks_url is None:
            raise McpServerAuthConfigError("MCP_SERVER_JWKS_NOT_CONFIGURED")
        return McpJwksTokenVerifier(
            issuer=str(auth.issuer_url),
            resource=str(auth.resource_url),
            jwks_url=str(auth.jwks_url),
            algorithms=auth.jwks_algorithms,
            cache_ttl_seconds=auth.jwks_cache_ttl_seconds,
            timeout_seconds=auth.jwks_timeout_seconds,
        )
    if auth.verifier_mode != "dev_hs256":
        raise McpServerAuthConfigError("MCP_SERVER_TOKEN_VERIFIER_MODE_UNKNOWN")
    if not auth.jwt_hs256_secret_env:
        raise McpServerAuthConfigError("MCP_SERVER_TOKEN_VERIFIER_NOT_CONFIGURED")
    secret = os.environ.get(auth.jwt_hs256_secret_env)
    if not secret:
        raise McpServerAuthConfigError("MCP_SERVER_TOKEN_VERIFIER_SECRET_MISSING")
    return JwtHs256TokenVerifier(
        issuer=str(auth.issuer_url),
        resource=str(auth.resource_url),
        secret=secret,
    )


def current_client_identity(access_token: AccessToken | None) -> McpClientIdentity | None:
    if access_token is None:
        return None
    claims = access_token.claims or {}
    issuer = str(claims.get("iss") or "")
    return McpClientIdentity(
        issuer=issuer,
        subject_hash=claims.get("sub_hash") or _hash_subject(access_token.subject),
        client_id=access_token.client_id or claims.get("client_id"),
        scopes=sorted(access_token.scopes),
    )


def sign_test_jwt(
    *,
    secret: str,
    issuer: str,
    audience: str,
    subject: str = "test-subject",
    client_id: str = "test-client",
    scopes: list[str] | None = None,
    expires_in: int = 300,
    not_before_offset: int = 0,
) -> str:
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "iss": issuer.rstrip("/"),
        "aud": audience.rstrip("/"),
        "sub": subject,
        "client_id": client_id,
        "scope": " ".join(scopes or []),
        "iat": now,
        "nbf": now + not_before_offset,
        "exp": now + expires_in,
    }
    header_raw = _b64encode(json.dumps(header, sort_keys=True, separators=(",", ":")).encode())
    payload_raw = _b64encode(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())
    signed = f"{header_raw}.{payload_raw}".encode("ascii")
    signature = _b64encode(hmac.new(secret.encode("utf-8"), signed, hashlib.sha256).digest())
    return f"{header_raw}.{payload_raw}.{signature}"


def _audience_matches(value: Any, resource: str) -> bool:
    if isinstance(value, str):
        return value.rstrip("/") == resource
    if isinstance(value, list):
        return any(isinstance(item, str) and item.rstrip("/") == resource for item in value)
    return False


def _scopes(value: Any) -> list[str]:
    if isinstance(value, str):
        return [item for item in value.split() if item]
    if isinstance(value, list):
        return [str(item) for item in value if str(item)]
    return []


def _hash_subject(value: Any) -> str | None:
    if value is None:
        return None
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def _b64decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode((value + padding).encode("ascii"))


def _b64encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")
