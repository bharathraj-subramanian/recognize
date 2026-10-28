"""A memory spike must not silently remove a modality: model loads are retried, a worker step is retried once."""
import pytest

from idv import models
from idv.pipeline import run_case
from idv.workers import face


def test_failed_load_from_low_memory_is_retried(monkeypatch):
    monkeypatch.setattr(models, "_cache", {})
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise OSError("The paging file is too small for this operation to complete. (os error 1455)")
        return "model"
    with pytest.raises(OSError):
        models._load("x", flaky)                  # surfaced to the case, not silently "unavailable"
    assert models._load("x", flaky) == "model"   # not stuck as 'unavailable' after one bad moment
    assert "x" not in models.errors


def test_other_load_failures_stay_cached(monkeypatch):
    monkeypatch.setattr(models, "_cache", {})
    calls = []

    def broken():
        calls.append(1)
        raise ImportError("no such package")
    models._load("y", broken); models._load("y", broken)
    assert len(calls) == 1


def test_worker_gpu_oom_is_retried_once(monkeypatch, tmp_path):
    calls = []

    def embed(_):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("CUDA error: out of memory")
        return [1.0, 0.0]
    monkeypatch.setattr(face, "embed_with_quality", lambda p: (embed(p), 1.0))   # the ID portrait goes through here
    case = run_case(doc_image_path=str(tmp_path / "missing.jpg"), selfie_embedding=[1.0, 0.0])
    assert "doc_portrait" not in case.worker_errors
    assert any(c.check_id == "XMODAL.FACE_MATCH" for c in case.checks)


def test_repeated_gpu_failure_falls_back_to_cpu(monkeypatch, tmp_path):
    monkeypatch.delenv("IDV_DEVICE", raising=False)
    monkeypatch.setattr(models, "errors", {})
    calls = []

    def embed(_):
        calls.append(models.device())
        if models.device() != "cpu":
            raise RuntimeError("CUDA error: CUBLAS_STATUS_EXECUTION_FAILED when calling cublasLtMatmul")
        return [1.0, 0.0]
    monkeypatch.setattr(face, "embed_with_quality", lambda p: (embed(p), 1.0))   # the ID portrait goes through here
    monkeypatch.setattr(models, "device", lambda: models.os.environ.get("IDV_DEVICE") or "cuda")
    case = run_case(doc_image_path=str(tmp_path / "missing.jpg"), selfie_embedding=[1.0, 0.0])
    assert calls == ["cuda", "cuda", "cpu"] and "doc_portrait" not in case.worker_errors
    monkeypatch.delenv("IDV_DEVICE", raising=False)


def test_ram_shortage_retries_but_never_moves_to_the_cpu(monkeypatch, tmp_path):
    monkeypatch.delenv("IDV_DEVICE", raising=False)
    moved = []
    monkeypatch.setattr(models, "use_cpu", lambda: moved.append(1))

    def embed(_):
        raise OSError("The paging file is too small for this operation to complete. (os error 1455)")
    monkeypatch.setattr(face, "embed_with_quality", lambda p: (embed(p), 1.0))   # the ID portrait goes through here
    case = run_case(doc_image_path=str(tmp_path / "missing.jpg"), selfie_embedding=[1.0, 0.0])
    assert moved == [] and "paging file" in case.worker_errors["doc_portrait"]   # reported, process left on the GPU
