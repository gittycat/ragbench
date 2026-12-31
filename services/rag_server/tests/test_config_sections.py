"""Settings in config.yml must reach the loaded config, and PATCH /settings must keep them valid."""

from pathlib import Path

import pytest
import yaml
from fastapi import HTTPException

from api.routes import settings as settings_route
from infrastructure.config.models_config import ChunkingConfig, ModelsConfig
from schemas.settings import SettingsUpdate

CONFIG_PATH = Path(__file__).parents[3] / "config.yml"


def test_every_section_of_config_yml_is_resolved():
    data = yaml.safe_load(CONFIG_PATH.read_text())
    resolved = ModelsConfig._resolve_model_references(data)
    assert set(data) - {"models", "active"} <= set(resolved)


def test_chunking_and_chat_memory_values_are_loaded(tmp_path):
    data = yaml.safe_load(CONFIG_PATH.read_text())
    data["chunking"] = {"chunk_size": 321, "chunk_overlap": 21}
    data["chat_memory"]["temporary"]["max_sessions"] = 7
    path = tmp_path / "config.yml"
    path.write_text(yaml.safe_dump(data))

    config = ModelsConfig.load(path, validate_secrets=False)

    assert config.chunking == ChunkingConfig(chunk_size=321, chunk_overlap=21)
    assert config.chat_memory.temporary.max_sessions == 7


async def test_overlap_must_be_smaller_than_the_current_chunk_size(monkeypatch):
    class Config:
        chunking = ChunkingConfig(chunk_size=100, chunk_overlap=10)

    writes = []
    monkeypatch.setattr(settings_route, "get_models_config", lambda: Config)
    monkeypatch.setattr(settings_route, "update_config_file", lambda *args: writes.append(args))

    with pytest.raises(HTTPException) as error:
        await settings_route.update_settings(SettingsUpdate(chunk_overlap=100))

    assert error.value.status_code == 400
    assert writes == []
