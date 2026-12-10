"""Where the tests find the built index and the documents: the same settings the app uses
(INDEX_DIR / DOCS_DIR), so tests run against the image's index inside Docker too."""
from app.config import load_settings

_s = load_settings()
INDEX_DIR, DOCS_DIR = _s.index_dir, _s.docs_dir
HAS_INDEX = (INDEX_DIR / "chunks.jsonl").exists()
