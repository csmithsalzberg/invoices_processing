"""Turn an invoice file of any supported format into a `SourceDocument`.

Structured formats (JSON / XML / CSV) are also parsed into a plain dict so the
extractor can map them deterministically; text and PDF are left for the LLM
(or the offline heuristic parser).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from ..models import SourceDocument

SUPPORTED = {".txt": "txt", ".eml": "txt", ".md": "txt", ".pdf": "pdf", ".json": "json", ".csv": "csv", ".xml": "xml"}


class IngestionError(ValueError):
    pass


def load_document(path: str | Path) -> SourceDocument:
    path = Path(path)
    if not path.is_file():
        raise IngestionError(f"File not found: {path}")
    raw = path.read_bytes()
    if not raw.strip():
        raise IngestionError(f"File is empty: {path}")
    fmt = SUPPORTED.get(path.suffix.lower(), "unknown")
    sha = hashlib.sha256(raw).hexdigest()

    if fmt == "pdf":
        return SourceDocument(path=str(path), format="pdf", text=_pdf_text(path), content_sha256=sha)

    text = raw.decode("utf-8", errors="replace")
    structured = None
    try:
        if fmt == "json":
            structured = json.loads(text)
        elif fmt == "xml":
            structured = _xml_to_dict(ET.fromstring(text))
        elif fmt == "csv":
            structured = _csv_to_dict(text)
    except (json.JSONDecodeError, ET.ParseError, csv.Error) as exc:
        # Malformed structured file: keep the raw text so the LLM can still try.
        structured = {"_parse_error": str(exc)}
    return SourceDocument(path=str(path), format=fmt if fmt != "unknown" else "txt", text=text, structured=structured, content_sha256=sha)


def _pdf_text(path: Path) -> str:
    import pdfplumber  # imported lazily: heavy

    try:
        with pdfplumber.open(path) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages).strip()
    except Exception as exc:  # pdfplumber raises a variety of low-level errors
        raise IngestionError(f"Could not read PDF {path.name}: {exc}") from exc


def _xml_to_dict(el: ET.Element):
    children = list(el)
    if not children:
        return (el.text or "").strip()
    out: dict = {}
    for child in children:
        val = _xml_to_dict(child)
        if child.tag in out:  # repeated tag -> list
            if not isinstance(out[child.tag], list):
                out[child.tag] = [out[child.tag]]
            out[child.tag].append(val)
        else:
            out[child.tag] = val
    return out


def _csv_to_dict(text: str) -> dict:
    """Two CSV shapes appear in the wild:
    - key/value ("field,value" header, repeated item/quantity/unit_price rows)
    - tabular (one row per line item, header fields repeated, totals in trailing rows)
    """
    rows = [r for r in csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]
    if not rows:
        return {}
    header = [h.strip().lower() for h in rows[0]]
    if header[:2] == ["field", "value"]:
        return {"_shape": "key_value", "pairs": [(r[0].strip(), r[1].strip() if len(r) > 1 else "") for r in rows[1:]]}
    return {"_shape": "tabular", "header": header, "rows": [[c.strip() for c in r] for r in rows[1:]]}
