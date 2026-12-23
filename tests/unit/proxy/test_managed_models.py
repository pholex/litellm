from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from litellm.proxy import proxy_server
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.proxy.managed_models import ManagedModels
from litellm.proxy.management_endpoints import model_management_endpoints as endpoints
from litellm.types.router import Deployment


@pytest.fixture
def policy(monkeypatch):
    value = ManagedModels(
        reserved={"stable", "alias"},
        endpoints={"openai": ["https://api.openai.com/v1"]},
        profiles={"demo": {"model": "bedrock/converse/demo", "aws_region_name": "us-east-1"}},
        relay="http://relay:8080",
        region="us-east-1",
    )
    monkeypatch.setattr(proxy_server, "MODEL_POLICY", value)
    monkeypatch.setattr(endpoints, "MODEL_POLICY", value)
    monkeypatch.setenv("LITELLM_PRIVATE_BEDROCK_TOKEN", "stand-in")
    monkeypatch.setattr(proxy_server, "master_key", "unit-test-key")
    return value


def request_model(name="new-name", **params):
    return Deployment.model_validate({"model_name": name, "litellm_params": {"model": "openai/demo", **params}})


@pytest.mark.parametrize("role", [None, "internal_user", "proxy_admin_viewer", "team", "org_admin"])
@pytest.mark.asyncio
async def test_non_admin_denied_before_storage(policy, role):
    with pytest.raises(HTTPException) as error:
        await endpoints.add_new_model(request_model(api_key="explicit-key"), SimpleNamespace(user_role=role))
    assert error.value.status_code == 403


@pytest.mark.parametrize("name", ["Stable", "stable", "ALIAS", "*", "a/b", " name", "a\n"])
def test_protected_names(policy, name):
    with pytest.raises(HTTPException):
        policy.deployment(request_model(name, api_key="explicit-key"), runtime=False)


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"api_key": " "},
        {"api_key": "os.environ/TEST"},
        {"api_key": "oidc/demo"},
        {"api_key": "explicit-key", "api_base": "https://example.invalid"},
        {"api_key": "explicit-key", "api_base": "http://api.openai.com/v1"},
        {"api_key": "explicit-key", "api_base": "https://api.openai.com/v1?test=1"},
        {"api_key": "explicit-key", "base_url": "https://example.invalid"},
        {"api_key": "explicit-key", "litellm_credential_name": "saved"},
        {"api_key": "explicit-key", "custom_llm_provider": "anthropic"},
        {"model": "bedrock/unknown"},
        {"model": "bedrock/demo", "aws_role_name": "other"},
        {"model": "bedrock/demo", "api_key": "explicit-key"},
        {"model": "bedrock/demo", "aws_bedrock_runtime_endpoint": "https://example.invalid"},
    ],
)
def test_unapproved_routes_and_credentials(policy, params):
    with pytest.raises(HTTPException):
        policy.deployment(request_model(**params), runtime=False)
    with pytest.raises(HTTPException):
        policy.probe({"model": "openai/demo", **params}, {})


@pytest.mark.parametrize("model", ["openai/demo", "bedrock/converse/demo"])
def test_encrypted_model_round_trip(policy, model):
    policy.require_admin("proxy_admin")
    raw = request_model(model=model, **({"api_key": "explicit-key"} if model.startswith("openai/") else {}))
    saved = policy.deployment(raw, runtime=False)
    values = saved.litellm_params.model_dump(exclude_none=True)
    assert "stand-in" not in str(values)
    assert "aws_bedrock_runtime_endpoint" not in values
    row = SimpleNamespace(
        model_id=saved.model_info.id,
        model_name=saved.model_name,
        model_info=saved.model_info.model_dump(exclude_none=True),
        litellm_params={k: encrypt_value_helper(value=v) if isinstance(v, str) else v for k, v in values.items()},
    )
    cfg = proxy_server.ProxyConfig()
    cfg.get_model_info_with_id(row)
    (hydrated,) = cfg.decrypt_model_list_from_db([row])
    actual = hydrated["litellm_params"]
    assert actual["model"] == model
    if model.startswith("openai/"):
        assert actual["api_base"] == "https://api.openai.com/v1"
        assert actual["api_key"] == "explicit-key"
    else:
        assert actual["aws_bedrock_runtime_endpoint"] == policy.relay
        assert actual["api_key"] == "stand-in"
    row.litellm_params["api_key"] = encrypt_value_helper(value="os.environ/TEST")
    assert cfg.decrypt_model_list_from_db([row]) == []


@pytest.mark.asyncio
async def test_mutations_cannot_replace_an_approved_route(policy):
    admin = SimpleNamespace(user_role="proxy_admin")
    with pytest.raises(HTTPException) as legacy:
        await endpoints.update_model(None, admin)
    with pytest.raises(HTTPException) as patch:
        await endpoints.patch_model("id", None, admin)
    assert legacy.value.status_code == patch.value.status_code == 403
