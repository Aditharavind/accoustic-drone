"""Replay empty-metadata captures from the existing packet files without modifying them."""
from pathlib import Path
import tempfile
from detect_presence import load_session as original
def load_session(p):
    meta=p/'meta.json'
    if not meta.exists() or meta.stat().st_size:
        return original(p)
    with tempfile.TemporaryDirectory() as temp:
        for pkt in p.glob('*.pkt'):
            (Path(temp)/pkt.name).symlink_to(pkt.resolve())
        return original(Path(temp))
