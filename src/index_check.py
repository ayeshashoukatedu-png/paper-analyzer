"""Index integrity: manifest with checksums, count checks, staleness stamp (issue C11)."""
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

ARTIFACT_FILES = ("papers.pkl", "tfidf.pkl", "bm25.pkl", "embeddings.npy")
MANIFEST_NAME = "manifest.json"


class IndexProblem(RuntimeError):
    """The search index is missing, inconsistent or corrupted."""


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _lib_versions() -> dict:
    from importlib import metadata
    out = {}
    for name in ("numpy", "scikit-learn", "scipy", "rank-bm25", "sentence-transformers", "pymupdf"):
        try:
            out[name] = metadata.version(name)
        except Exception:
            out[name] = None
    return out


def build_manifest(paths: dict, n_papers: int, embed_model: str, skipped=()) -> dict:
    """paths: {artifact name: Path of the file to hash (may be a temp file)}."""
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_papers": n_papers,
        "embed_model": embed_model,
        "skipped_pdfs": list(skipped),
        "libraries": _lib_versions(),
        "files": {name: {"sha256": sha256_file(p), "bytes": Path(p).stat().st_size}
                  for name, p in paths.items()},
    }


def write_manifest(art_dir, manifest: dict) -> None:
    art_dir = Path(art_dir)
    tmp = art_dir / (MANIFEST_NAME + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2))
    os.replace(tmp, art_dir / MANIFEST_NAME)


def read_manifest(art_dir) -> dict | None:
    p = Path(art_dir) / MANIFEST_NAME
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError) as e:
        raise IndexProblem(f"manifest unreadable: {e}")


def index_stamp(art_dir) -> tuple:
    """Cheap fingerprint (mtime, size) used to invalidate caches after a rebuild."""
    out = []
    for name in ARTIFACT_FILES + (MANIFEST_NAME,):
        p = Path(art_dir) / name
        try:
            st = p.stat()
            out.append((name, st.st_mtime_ns, st.st_size))
        except OSError:
            out.append((name, None, None))
    return tuple(out)


def verify_files(art_dir) -> list[str]:
    """Return a list of human-readable problems (empty list = files look intact)."""
    art_dir = Path(art_dir)
    problems = [f"missing artifact: {n}" for n in ARTIFACT_FILES if not (art_dir / n).exists()]
    if problems:
        return problems
    try:
        manifest = read_manifest(art_dir)
    except IndexProblem as e:
        return [str(e)]
    if manifest is None:      # legacy index built before manifests existed: cannot checksum
        return []
    for name, meta in manifest.get("files", {}).items():
        p = art_dir / name
        if not p.exists():
            problems.append(f"missing artifact: {name}")
        elif sha256_file(p) != meta.get("sha256"):
            problems.append(f"checksum mismatch: {name} (partial write, corruption or edit)")
    return problems


def check_counts(n_papers: int, n_embeddings: int, n_tfidf: int, n_bm25: int,
                 manifest: dict | None = None, embed_model: str | None = None) -> list[str]:
    problems = []
    counts = {"papers": n_papers, "embeddings": n_embeddings, "tfidf rows": n_tfidf, "bm25 docs": n_bm25}
    if len(set(counts.values())) != 1:
        problems.append(f"artifacts disagree on corpus size: {counts}")
    if manifest:
        if manifest.get("n_papers") not in (None, n_papers):
            problems.append(f"manifest says {manifest['n_papers']} papers, index has {n_papers}")
        if embed_model and manifest.get("embed_model") not in (None, embed_model):
            problems.append(f"index built with {manifest['embed_model']}, config uses {embed_model}")
    return problems
