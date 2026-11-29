from pathlib import Path

from app.core.config import Settings


def test_unset_profile_defaults_to_stage3_epoch2():
    settings = Settings(_env_file=None)

    assert settings.GECTOR_CHECKPOINT_PROFILE == "stage3_epoch2"
    assert settings.resolved_gec_model_path == (settings.BASE_DIR.parent / "epoch_002.pt").resolve()


def test_checkpoint_profile_defaults_are_repository_local(monkeypatch, tmp_path):
    monkeypatch.delenv("GECTOR_CHECKPOINT_PROFILE", raising=False)
    monkeypatch.delenv("GECTOR_MODEL_PATH", raising=False)

    legacy = Settings(_env_file=None, GECTOR_CHECKPOINT_PROFILE="legacy")
    stage3 = Settings(_env_file=None, GECTOR_CHECKPOINT_PROFILE="stage3_epoch2")

    repository_root = legacy.BASE_DIR.parent
    assert legacy.resolved_gec_model_path == (repository_root / "best.pt").resolve()
    assert stage3.resolved_gec_model_path == (repository_root / "epoch_002.pt").resolve()
    assert "Downloads" not in str(stage3.resolved_gec_model_path)

    custom_path = tmp_path / "weights" / "epoch_002.pt"
    configured = Settings(
        _env_file=None,
        GECTOR_CHECKPOINT_PROFILE="stage3_epoch2",
        GECTOR_MODEL_PATH=custom_path,
    )
    assert configured.resolved_gec_model_path == custom_path.resolve()


def test_checkpoint_path_and_profile_load_from_env_file(tmp_path):
    custom_path = tmp_path / "canonical" / "epoch_002.pt"
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GECTOR_CHECKPOINT_PROFILE=stage3_epoch2\n"
        f"GECTOR_MODEL_PATH={custom_path}\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.GECTOR_CHECKPOINT_PROFILE == "stage3_epoch2"
    assert settings.resolved_gec_model_path == custom_path.resolve()
