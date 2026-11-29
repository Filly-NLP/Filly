"""Exercise the opt-in normalizer through the real startup and endpoints."""
import os
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

import app.main as main
from app.services import gec
from app.services.unified_normalizer import UnifiedFilipinoNormalizer


def test_unified_startup_and_exact_gec_handoff(monkeypatch, tmp_path):
    class RecordingGEC:
        device = "cpu"

        def __init__(self):
            self.calls = []

        def correct_iteratively(self, text, *, iterations):
            self.calls.append(text)
            step = SimpleNamespace(iteration=1, input_text=text, output_text=text,
                                   model_invoked=True, input_tokens=(), output_tokens=(),
                                   labels=(), changes=())
            return SimpleNamespace(iterations=1, iteration_outputs=(text,), changes=(),
                                   passes=(step,), metadata={"fixture": True})

    service = RecordingGEC()
    configured_checkpoint = tmp_path / "configured-epoch.pt"
    monkeypatch.setattr(main.settings, "GECTOR_MODEL_PATH", configured_checkpoint)
    observed_options = []

    def get_configured_gec(**kwargs):
        observed_options.append(kwargs)
        return service

    monkeypatch.delenv("FILLY_NORMALIZER_MODE", raising=False)
    monkeypatch.delenv("GECTOR_MODEL_PATH", raising=False)
    monkeypatch.setattr(main, "init_db", lambda: None)
    monkeypatch.setattr(gec, "get_gec_service", get_configured_gec)
    with TestClient(main.app) as client:
        assert isinstance(main.app.state.filly_pipeline.normalizer, UnifiedFilipinoNormalizer)
        raw = "aq. aq!"
        normalization = client.post("/api/v1/normalize", json={"text": raw}).json()
        assert len(normalization["changes"]) == 1
        assert service.calls == []
        response = client.post("/api/v1/analyze", json={"text": raw})
        assert response.status_code == 200
        result = response.json()
        assert result["normalized_text"] == normalization["normalized_text"]
        assert service.calls == [result["normalized_text"]]
        assert result["gec"]["passes"][0]["input_text"] == result["normalized_text"]
    assert [Path(item["checkpoint_path"]) for item in observed_options] == [configured_checkpoint]
    assert observed_options[0]["checkpoint_profile"] == "stage3_epoch2"
    assert "GECTOR_MODEL_PATH" not in os.environ
