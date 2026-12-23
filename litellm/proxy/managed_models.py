"""Opt-in policy for a file-managed gateway that accepts additional DB deployments."""

import math
import os
import re
from collections.abc import Mapping
from typing import Final
from uuid import NAMESPACE_URL, uuid5

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict

from litellm.proxy._types import LitellmUserRoles
from litellm.types.router import Deployment, LiteLLM_Params, ModelInfo

_PUBLIC: Final = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._:-]{0,126}")
_MODEL: Final = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._:-]{0,199}")
_LITERAL: Final = re.compile(r"[a-zA-Z0-9_=.+~-]{8,2048}")
_PRICES: Final = frozenset(
    {
        "input_cost_per_token",
        "output_cost_per_token",
        "input_cost_per_second",
        "cache_read_input_token_cost",
        "cache_creation_input_token_cost",
        "cache_creation_input_token_cost_above_1hr",
    }
)
_LIMITS: Final = frozenset({"rpm", "tpm", "max_tokens", "timeout"})
_DEFAULTS: Final = {"openai": "https://api.openai.com/v1", "anthropic": "https://api.anthropic.com"}


def _bad_request(reason: str) -> HTTPException:
    return HTTPException(status_code=400, detail=reason)


def _identifier(name: str) -> str:
    return str(uuid5(NAMESPACE_URL, "litellm:managed:" + name.casefold()))


def _numbers(params: Mapping[str, object], keys: frozenset[str]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key in keys.intersection(params):
        value = params[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (key in _LIMITS and value == 0):
            raise _bad_request("Expected finite non-negative prices and positive limits.")
        result[key] = value
    return result


class ManagedModels(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    reserved: frozenset[str]
    endpoints: dict[str, tuple[str, ...]]
    profiles: dict[str, dict[str, object]]
    relay: str
    region: str

    def require_admin(self, role: object) -> None:
        if role != LitellmUserRoles.PROXY_ADMIN:
            raise HTTPException(status_code=403, detail="Only a proxy admin may manage database models.")

    def _params(self, values: Mapping[str, object], *, runtime: bool) -> dict[str, object]:
        params = {k: v for k, v in values.items() if v is not None and v != ""}
        model = params.get("model")
        if not isinstance(model, str):
            raise _bad_request("A provider model ID is required.")
        provider = params.get("custom_llm_provider")
        if "/" in model:
            prefix, model = model.split("/", 1)
            if provider and provider != prefix:
                raise _bad_request("The provider and model prefix must match.")
            provider = prefix
        if provider == "bedrock":
            if (
                params.keys() - {"model", "custom_llm_provider", "aws_region_name"}
                or params.get("aws_region_name", self.region) != self.region
            ):
                raise _bad_request("Bedrock uses the managed relay. Supply only an approved profile and its region.")
            profile = model.removeprefix("converse/")
            target = self.profiles.get(profile)
            if target is None:
                raise _bad_request("This Bedrock inference profile is not approved.")
            if not runtime:
                return {"model": "bedrock/" + profile}
            token = os.environ.get("LITELLM_PRIVATE_BEDROCK_TOKEN")
            if not token or not self.relay:
                raise HTTPException(status_code=503, detail="Bedrock relay unavailable.")
            return {**target, "aws_bedrock_runtime_endpoint": self.relay, "api_key": token}
        if not isinstance(provider, str) or provider not in _DEFAULTS or not _MODEL.fullmatch(model):
            raise _bad_request("Choose OpenAI, Anthropic or an approved Bedrock profile and a single model ID.")
        if params.keys() - {"model", "custom_llm_provider", "api_key", "api_base"} - _PRICES - _LIMITS:
            raise _bad_request("Only model, provider, API base, explicit API key, prices and limits are supported.")
        base = params.get("api_base", _DEFAULTS[provider])
        if not isinstance(base, str) or base.removesuffix("/") not in self.endpoints.get(provider, ()):
            raise _bad_request("Use an approved HTTPS API base for this provider.")
        key = params.get("api_key")
        if not isinstance(key, str) or not _LITERAL.fullmatch(key):
            raise _bad_request("Enter a dedicated literal provider API key. Inherited credentials are disabled.")
        return {
            "model": provider + "/" + model,
            "api_base": base.removesuffix("/"),
            "api_key": key,
            **_numbers(params, _PRICES | _LIMITS),
        }

    def deployment(self, item: Deployment, *, runtime: bool) -> Deployment:
        name = item.model_name
        if not _PUBLIC.fullmatch(name):
            raise _bad_request("Choose a single public model name without spaces, paths or wildcards.")
        if name.casefold() in self.reserved:
            raise HTTPException(status_code=409, detail="This model name is reserved by the gateway.")
        if item.model_extra or (not runtime and item.blocked):
            raise _bad_request("Unexpected deployment options.")
        derived = {"db_model", "blocked", "created_by", "updated_by", "created_at", "updated_at"}
        info = item.model_info.model_dump(
            exclude_defaults=True, exclude_none=True, exclude=derived if runtime else None
        )
        if info.keys() - {"id", "mode", "base_model", "access_groups"} - _PRICES or info.get("access_groups"):
            raise _bad_request("Only global models with standard pricing and mode fields can be created.")
        mode = info.get("mode")
        if mode is not None and mode not in (
            "chat",
            "completion",
            "embedding",
            "responses",
            "image_generation",
            "audio_speech",
            "audio_transcription",
            "anthropic_messages",
        ):
            raise _bad_request("Unsupported model mode.")
        base_model = info.get("base_model")
        if base_model is not None and (not isinstance(base_model, str) or not _MODEL.fullmatch(base_model)):
            raise _bad_request("Invalid base model for pricing.")
        values = item.litellm_params.model_dump(exclude_defaults=True, exclude_none=True)
        params = self._params(values, runtime=runtime)
        identifier = _identifier(name)
        if runtime and item.model_info.id != identifier:
            raise _bad_request("Unmanaged database deployment.")
        return Deployment(
            model_name=name,
            litellm_params=LiteLLM_Params.model_validate(params),
            model_info=ModelInfo.model_validate(
                {"id": identifier, "mode": mode, "base_model": base_model, **_numbers(info, _PRICES)}
            ),
        )

    def probe(self, params: Mapping[str, object], info: Mapping[str, object] | None) -> dict[str, object]:
        if info and info.keys() - {"mode", "base_model"}:
            raise _bad_request("Unsupported test metadata.")
        return self._params(params, runtime=True)


def _read_policy() -> ManagedModels | None:
    raw = os.environ.get("LITELLM_MANAGED_MODEL_POLICY")
    if raw is None:
        return None
    if os.environ.get("LITELLM_CONFIG_FILE_ONLY", "").lower() != "true":
        raise RuntimeError("Managed models require file-only gateway settings.")
    return ManagedModels.model_validate_json(raw)


POLICY: Final = _read_policy()
