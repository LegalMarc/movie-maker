"""Provenance record (src/render/provenance.py): content, never failing, compact."""
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from src.core.manifest import ProjectManifest
from src.render import provenance as P


@pytest.fixture
def project(tmp_path):
    d = tmp_path / "proj"
    (d / "review").mkdir(parents=True)
    (d / "story.yaml").write_text("title: Forty\nvoice:\n  preset: fluent\n")
    (d / "lexicon.yaml").write_text("entries: []\n")
    return ProjectManifest(title="Forty", look="atlantic", root=d), d


def _git_repo(path: Path) -> Path:
    path.mkdir(exist_ok=True)
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t", "PATH": "/usr/bin:/bin:/opt/homebrew/bin"}
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "x"]):
        (path / "f.txt").write_text("1")
        subprocess.run(["git", *args], cwd=path, check=True, env=env, capture_output=True)
    return path


def test_record_has_every_section(project, tmp_path):
    manifest, pdir = project
    repo = _git_repo(tmp_path / "repo")
    rec = P.build_provenance(manifest, repo_root=repo, project_dir=pdir, options={"cue_sheet": True},
                             score={"source": "cue_sheet", "seeds": {"cue1": 7, "cue2": 11}})
    assert rec["schema"] == 1 and rec["created"].endswith("Z")
    assert len(rec["code"]["commit"]) == 40 and rec["code"]["dirty"] is False and rec["code"]["describe"]
    assert rec["files"]["story.yaml"] == hashlib.sha256((pdir / "story.yaml").read_bytes()).hexdigest()[:16]
    assert rec["files"]["lexicon.yaml"] and rec["files"]["decisions.json"] is None
    assert rec["models"]["voice"]["preset"] == "fluent" and rec["models"]["voice"]["signature"] != "default"
    assert rec["score"]["seeds"] == {"cue1": 7, "cue2": 11}
    assert rec["look"]["name"] == "atlantic" and len(rec["look"]["fingerprint"]) >= 8
    assert rec["models"]["whisper"]["model"]
    assert rec["models"]["ace"]["model"] == "acestep-v15-turbo"
    assert rec["python"].count(".") == 2 and rec["options"] == {"cue_sheet": True}
    assert rec["ffmpeg"] and rec["ffmpeg"].startswith(("8", "7", "6", "n", "git"))


def test_dirty_tree_is_flagged(project, tmp_path):
    manifest, pdir = project
    repo = _git_repo(tmp_path / "repo")
    (repo / "f.txt").write_text("changed")
    assert P.build_provenance(manifest, repo_root=repo, project_dir=pdir)["code"]["dirty"] is True


def test_undeterminable_fields_are_null_with_a_reason_and_nothing_raises(project, tmp_path, monkeypatch):
    manifest, _ = project
    monkeypatch.setenv("HOME", str(tmp_path / "emptyhome"))   # no model caches here
    monkeypatch.setattr(P.shutil, "which", lambda _: None)    # and no ffmpeg
    manifest = manifest.model_copy(update={"root": None})   # and no project directory
    rec = P.build_provenance(manifest, repo_root=tmp_path / "not_a_repo", project_dir=None, score=None)
    assert rec["code"] is None and rec["files"] is None and rec["models"]["f5"] is None and rec["ffmpeg"] is None
    assert rec["score"] is None and rec["decisions"] is None
    u = rec["unavailable"]
    for key in ("code", "files", "models.f5", "ffmpeg", "score", "decisions"):
        assert u[key], key
    assert rec["python"] and rec["look"]["name"] == "atlantic"   # what is known is still recorded
    json.dumps(rec)


def test_a_failing_collector_is_recorded_not_raised(project, tmp_path, monkeypatch):
    manifest, pdir = project

    def boom(*a, **k):
        raise RuntimeError("disk on fire")
    monkeypatch.setattr(P, "_look", boom)
    rec = P.build_provenance(manifest, project_dir=pdir)
    assert rec["look"] is None and "disk on fire" in rec["unavailable"]["look"]


def test_f5_checkpoint_is_fingerprinted_from_the_hub_cache(project, tmp_path, monkeypatch):
    manifest, pdir = project
    home = tmp_path / "home"
    blob = "ab" * 32
    snap = home / ".cache/huggingface/hub/models--SWivid--F5-TTS/snapshots/rev/F5TTS_v1_Base"
    snap.mkdir(parents=True)
    (home / ".cache/huggingface/hub/models--SWivid--F5-TTS/blobs").mkdir()
    (home / ".cache/huggingface/hub/models--SWivid--F5-TTS/blobs" / blob).write_bytes(b"w" * 3000)
    (snap / "model_1250000.safetensors").symlink_to(home / ".cache/huggingface/hub/models--SWivid--F5-TTS/blobs" / blob)
    monkeypatch.setenv("HOME", str(home))
    f5 = P.build_provenance(manifest, project_dir=pdir)["models"]["f5"]
    assert f5["file"] == "model_1250000.safetensors" and f5["size"] == 3000 and f5["sha256"] == blob[:16]
    assert f5["sha256_head"] == hashlib.sha256(b"w" * 3000).hexdigest()[:16]


def test_decisions_hash_follows_the_merged_human_decisions(project):
    from src.editorial import decisions as D
    manifest, pdir = project
    assert P.build_provenance(manifest, project_dir=pdir)["decisions"] is None   # none yet, with a reason
    doc = D.empty_doc("p")
    doc["assets"] = {"a.jpg": {"never": True, "ts": {"never": "2026-10-01T10:00:00Z"}}}
    path = pdir / "review" / "decisions.json"
    path.write_text(json.dumps(doc))
    first = P.build_provenance(manifest, project_dir=pdir)
    assert first["files"]["decisions.json"] and len(first["decisions"]) == 16
    doc["assets"]["a.jpg"]["ts"]["never"] = "2026-10-05T10:00:00Z"   # the same decision saved again later
    path.write_text(json.dumps(doc))
    assert P.build_provenance(manifest, project_dir=pdir)["decisions"] == first["decisions"]
    doc["assets"]["a.jpg"].update(never=False, ts={"never": "2026-10-06T10:00:00Z"})
    path.write_text(json.dumps(doc))
    assert P.build_provenance(manifest, project_dir=pdir)["decisions"] != first["decisions"]


def test_compact_json_is_one_line_and_small(project, tmp_path):
    manifest, pdir = project
    rec = P.build_provenance(manifest, repo_root=_git_repo(tmp_path / "repo"), project_dir=pdir,
                             score={"source": "cue_sheet", "seeds": {f"cue{i}": 1000 + i for i in range(14)}},
                             options={"output_filename": "sample_trip_directors_cut_v7.mp4", "cue_sheet": True, "skip_music": False,
                                      "score_wav": None, "media_dir": "/Users/x/data/inputs/media"})
    s = P.to_compact_json(rec)
    assert "\n" not in s and ": " not in s and json.loads(s) == json.loads(json.dumps(rec))
    assert len(s.encode()) < 4096
