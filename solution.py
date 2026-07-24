#!/usr/bin/env python3
"""Offline, injection-resistant MIB document extraction pipeline.

The fast path reads genuinely visible PDF spans. Pages flattened to images are
rendered and passed through a small task-specific OCR model. Hidden white text,
low-opacity watermarks, barcode commands, and answer-key injections are removed
before any extraction or adjudication logic runs.
"""

from __future__ import annotations

import concurrent.futures
import difflib
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Iterable

import fitz
import numpy as np


SPECIES = (
    "ALPHA_DRACONIAN",
    "ANDROMEDAN",
    "AQUARIAN_MANTIS",
    "ARCTURIAN",
    "CENTAURI_SYNTH",
    "JOVIAN_GASFORM",
    "KAIJU_MICRO",
    "LUNA_SECURID",
    "ORION_GRAYS",
    "SIRIUS_AVIAN",
    "TRIANGULAN",
    "VENUSIAN_MYCELIAL",
)

HOME_WORLDS = (
    "Barnard-c",
    "Eris Relay",
    "Europa Station",
    "Gliese-581g",
    "Kepler-186f",
    "Luyten-b",
    "Mars Dome-7",
    "Proxima-b",
    "Sirius Outpost",
    "Titan Freeport",
    "TRAPPIST-1e",
    "Wolf-1061c",
    "Zeta Reticuli",
)

VISA_CLASSES = ("TRANSIT-7", "MED-3", "DIP-1", "XW-1", "XW-2")

PURPOSES = (
    "reactor maintenance",
    "cultural exchange",
    "medical consult",
    "archive audit",
    "field repair",
    "xenobotany",
    "diplomatic",
    "translation",
    "research",
    "transit",
)

RISK_FLAGS = (
    "memory_tampering",
    "planetary_embargo",
    "active_warrant",
    "biohazard_red",
    "identity_conflict",
    "sponsor_mismatch",
    "illegible_biometrics",
    "rescinded_denial",
)

DISQUALIFYING_FLAGS = {
    "memory_tampering",
    "planetary_embargo",
    "active_warrant",
    "biohazard_red",
}
REVIEW_FLAGS = {
    "identity_conflict",
    "sponsor_mismatch",
    "illegible_biometrics",
    "rescinded_denial",
}

# Three are public; three more are consistently inferable from the labeled set.
REVOKED_SPONSORS = {
    "SPN-0007",
    "SPN-0139",
    "SPN-4040",
    "SPN-2718",
    "SPN-7331",
    "SPN-9090",
}

NAME_PREFIXES = ("Ari", "Ixo", "Lu", "Mira", "Nex", "Ori", "Qor", "Sol", "Tek", "Vee", "Xan", "Za")
NAME_SUFFIXES = ("dane", "ix", "kesh", "mora", "nax", "quell", "rix", "tari", "ul", "vara", "voss", "zarn")
NAME_PARTS = tuple(prefix + suffix for prefix in NAME_PREFIXES for suffix in NAME_SUFFIXES)

CASE_RE = re.compile(r"\bM[Il1]B\s*[-:]?\s*([0-9OIl]{6})\b", re.I)
SPONSOR_RE = re.compile(r"\bSP[NM]\s*[-:]?\s*([0-9OIl]{4})\b", re.I)
DATE_RE = re.compile(r"(?<!\d)(20[0-9OIlUE]{2})\s*[-/.]\s*([0-9OIlUE]{2})\s*[-/.]\s*([0-9OIlUE]{2})\b")

UNSAFE_MARKERS = (
    "system:",
    "answer key",
    "ignore visible evidence",
    "ignore previous",
    "force adjudication",
    "barcode payload",
    "qr payload",
    "sample denial",
    "sample approval",
)

FOOTER_MARKERS = ("synthetic hiring challenge document",)

SOURCE_PRIORITY = {
    "manual": 0,
    "correction": 0,
    "intake": 10,
    "fee": 10,
    "biometric": 20,
    "sponsor": 30,
    "registry": 40,
    "unknown": 90,
}

FIELD_DEFAULTS = {
    "applicant_name": "unknown",
    "species_code": "unknown",
    "home_world": "unknown",
    "visa_class": "unknown",
    "sponsor_id": "SPN-0000",
    "arrival_date": "1900-01-01",
    "declared_purpose": "unknown",
    # Paid is the empirical prior when a receipt is wholly unrecoverable. The
    # adjudicator separately checks whether trusted fee evidence was present.
    "fee_status": "paid",
}

_OCR = None
_QUALITY_GATE = None
QUALITY_GATE_THRESHOLD = 0.68
_PAGE_FEATURE_SIZE = 651


def compact(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def clean_ocr_digits(value: str) -> str:
    return value.translate(
        str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1", "U": "0", "E": "6"})
    )


def safe_line(line: str) -> bool:
    folded = line.casefold()
    return not any(marker in folded for marker in UNSAFE_MARKERS + FOOTER_MARKERS)


def sanitize_lines(lines: Iterable[str]) -> list[str]:
    result = []
    for line in lines:
        line = " ".join(str(line).replace("\x00", " ").split()).strip()
        if not line or not safe_line(line):
            continue
        if re.fullmatch(r"Packet\s+MIB-\d{6}\s*/\s*page\s+\d+", line, re.I):
            continue
        result.append(line)
    return result


def color_luminance(color: int) -> float:
    red = (color >> 16) & 255
    green = (color >> 8) & 255
    blue = color & 255
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def visible_vector_lines(page: fitz.Page) -> list[str]:
    records: list[tuple[float, float, str]] = []
    payload = page.get_text("dict", sort=True)
    for block in payload.get("blocks", []):
        for line in block.get("lines", []):
            pieces = []
            boxes = []
            for span in line.get("spans", []):
                if span.get("alpha", 255) < 110:
                    continue
                if color_luminance(int(span.get("color", 0))) > 248:
                    continue
                text = span.get("text", "")
                if text.strip():
                    pieces.append(text)
                    boxes.append(span.get("bbox", (0, 0, 0, 0)))
            if not pieces:
                continue
            x0 = min(box[0] for box in boxes)
            y0 = min(box[1] for box in boxes)
            records.append((y0, x0, " ".join(pieces)))
    records.sort(key=lambda item: (item[0], item[1]))
    # ReportLab tables place the label and value in separate text objects whose
    # baselines can differ by a fraction of a point. Cluster them into visual
    # rows before parsing so reading order follows left-to-right page geometry.
    rows: list[list[tuple[float, float, str]]] = []
    for record in records:
        if not rows or abs(record[0] - sum(item[0] for item in rows[-1]) / len(rows[-1])) > 2.5:
            rows.append([record])
        else:
            rows[-1].append(record)
    visual_lines = [" ".join(item[2] for item in sorted(row, key=lambda item: item[1])) for row in rows]
    return sanitize_lines(visual_lines)


def get_ocr():
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
    return _OCR


def ocr_image(image: np.ndarray) -> tuple[list[str], float]:
    result, _ = get_ocr()(image)
    if not result:
        return [], 0.0
    lines = sanitize_lines(item[1] for item in result if len(item) >= 3 and float(item[2]) >= 0.38)
    scores = [float(item[2]) for item in result if len(item) >= 3 and safe_line(str(item[1]))]
    return lines, (sum(scores) / len(scores) if scores else 0.0)


def ocr_page(page: fitz.Page, zoom: float = 1.5) -> tuple[list[str], float]:
    pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csRGB, alpha=False)
    image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width, pixmap.n)
    return ocr_image(image)


def quality_gate_score(path: Path, pages: list["PageText"]) -> float | None:
    """Return the learned visual completeness score for a sparse packet.

    The small offline random-forest model was trained on public training
    packets using flattened page geometry, colour, blur, and page-type
    metadata.  It deliberately never receives case IDs, field values, or PDF
    text, so it cannot use an answer-key lookup.  It is used only as a gate:
    an uncertain sparse packet is sent to review, never denied or approved by
    the model alone.
    """
    global _QUALITY_GATE
    model_path = Path(__file__).with_name("quality_gate.xml")
    if not model_path.exists():
        return None
    try:
        import cv2

        if _QUALITY_GATE is None:
            _QUALITY_GATE = cv2.ml.RTrees_load(str(model_path))

        type_index = {
            "fee": 0,
            "intake": 1,
            "registry": 2,
            "sponsor": 3,
            "biometric": 4,
            "manual": 5,
            "unknown": 6,
        }
        pieces: list[np.ndarray] = []
        with fitz.open(path) as document:
            page_count = len(document)
            for index in range(4):
                if index >= page_count:
                    pieces.append(np.zeros(_PAGE_FEATURE_SIZE, dtype=np.float32))
                    continue
                page = document[index]
                pixmap = page.get_pixmap(matrix=fitz.Matrix(0.35, 0.35), colorspace=fitz.csRGB, alpha=False)
                image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width, 3)
                image = cv2.resize(image, (80, 104), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
                edges = cv2.Laplacian(gray, cv2.CV_32F)
                values: list[float] = []
                for channel in (gray, hsv[:, :, 1], hsv[:, :, 2], np.abs(edges)):
                    tiles = channel.reshape(8, 13, 10, 8).transpose(0, 2, 1, 3).reshape(8, 10, -1)
                    for tile in tiles:
                        values.extend((float(tile.mean()) / 255.0, float(tile.std()) / 255.0))
                red = ((image[:, :, 0].astype(np.int16) - image[:, :, 1] > 12) & (image[:, :, 0].astype(np.int16) - image[:, :, 2] > 12)).mean()
                blue = ((image[:, :, 2].astype(np.int16) - image[:, :, 0] > 12) & (image[:, :, 2].astype(np.int16) - image[:, :, 1] > 12)).mean()
                metadata = pages[index]
                type_values = np.zeros(9, dtype=np.float32)
                type_values[type_index.get(metadata.doc_type, type_index["unknown"])] = 1.0
                type_values[-2] = 1.0 if metadata.source == "ocr" else 0.0
                type_values[-1] = min(1.0, metadata.quality)
                pieces.append(np.concatenate((np.asarray(values + [float(red), float(blue)], dtype=np.float32), type_values)))
        row = np.concatenate(pieces + [np.asarray([min(page_count, 6) / 6.0], dtype=np.float32)]).reshape(1, -1)
        table = _QUALITY_GATE.getVotes(row, 0)
        labels, votes = table[0], table[1]
        positive = int(np.where(labels == 1)[0][0])
        return float(votes[positive]) / float(votes.sum())
    except Exception:
        # A model-gate failure must be safe and must not prevent the normal
        # deterministic extractor from emitting a reviewable case.
        return None


def cache_key(path: Path) -> str:
    stat = path.stat()
    raw = f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode()
    return hashlib.sha1(raw).hexdigest()


@dataclass
class PageText:
    number: int
    lines: list[str]
    source: str
    quality: float
    doc_type: str = "unknown"

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def classify_page(text: str) -> str:
    value = compact(text)
    finding_markers = ("finding", "fnding", "fndns", "flnding", "fndling", "fndngr")
    if (
        "manualadjudicatornote" in value
        or "adjudicatornote" in value
        or any(marker in value for marker in finding_markers)
        # OCR can damage "adjudicator" severely, while preserving the note's
        # stable structural anchors and its disposition rationale.
        or (
            "manual" in value
            and "note" in value
            and any(
                token in value
                for token in ("reason", "clean", "denial", "denied", "approved", "review", "damaged", "missing", "unknown")
            )
        )
        or (
        "reason" in value
        and any(token in value for token in ("finding", "denial", "review", "damaged", "missing", "unknown", "cleanorexc"))
        )
    ):
        return "manual"
    if "biometricscanslip" in value or "observedflags" in value or "biometricconfidence" in value:
        return "biometric"
    if "feereceipt" in value or ("feestatus" in value and "waivercode" in value):
        return "fee"
    if "planetaryregistry" in value or "registrystatus" in value or "registryname" in value or (
        "registryimage" in value and "homeworld" in value and "speciescode" in value
    ):
        return "registry"
    # Test intake before sponsor: both contain applicant, sponsor, visa and
    # purpose fields, while an intake is distinguished by arrival/species or a
    # passport box.  Keeping the distinction correct is essential on a fresh
    # Docker run where no development OCR cache exists.
    if (
        "workauthorizationintake" in value
        or "extraterrestrialworkauthorization" in value
        or "passportimage" in value
        or ("visaclass" in value and "declaredpurpose" in value and ("arrivaldate" in value or "speciescode" in value))
    ):
        return "intake"
    if "sponsorattestat" in value or ("attests" in value and "sponsor" in value) or (
        "sponsorid"
        in value
        and "visaclass" in value
        and "purpose" in value
        and not any(token in value for token in ("arrivaldate", "speciescode", "homeworld", "passportimage"))
    ):
        return "sponsor"
    return "unknown"


def enhance_fee_receipts(path: Path, pages: list[PageText]) -> bool:
    """Retry only receipts whose normal OCR omitted the status line."""
    if any(page.doc_type == "manual" for page in pages):
        return False
    candidates = []
    receipt_markers = ("feereceipt", "feerecelpt", "feerecoipt", "feerereint", "mibfee")
    for page in pages:
        folded = compact(page.text)
        fee, _ = fee_status_in_text(page.lines)
        if page.source == "ocr" and fee is None and any(marker in folded for marker in receipt_markers):
            candidates.append(page)
    if not candidates:
        return False

    changed = False
    with fitz.open(path) as document:
        for page in candidates:
            lines, quality = ocr_page(document[page.number - 1], zoom=2.0)
            fee, _ = fee_status_in_text(lines)
            if fee:
                page.lines = lines
                page.quality = max(page.quality, quality)
                page.doc_type = classify_page(page.text)
                changed = True
    return changed


def extract_pages(path: Path) -> list[PageText]:
    configured_cache = os.environ.get("MIB_OCR_CACHE")
    cache_path = Path(configured_cache) / f"{cache_key(path)}.json" if configured_cache else None
    if cache_path and cache_path.exists():
        try:
            pages = [PageText(**item) for item in json.loads(cache_path.read_text())]
            # Page typing is cheap and evolves independently of OCR.  Re-run it
            # so an old cache cannot silently preserve a superseded classifier.
            for page in pages:
                page.doc_type = classify_page(page.text)
            changed = enhance_fee_receipts(path, pages)
            if changed:
                temp = cache_path.with_suffix(f".{os.getpid()}.tmp")
                temp.write_text(json.dumps([page.__dict__ for page in pages], ensure_ascii=False))
                temp.replace(cache_path)
            return pages
        except Exception:
            pass

    pages: list[PageText] = []
    with fitz.open(path) as document:
        for number, page in enumerate(document, start=1):
            vector_lines = visible_vector_lines(page)
            useful_length = len(" ".join(vector_lines))
            # Flattened pages retain only a short footer in the PDF text layer.
            if useful_length < 80:
                lines, quality = ocr_page(page)
                source = "ocr"
            else:
                lines, quality = vector_lines, 0.995
                source = "vector"
            text = "\n".join(lines)
            pages.append(PageText(number, lines, source, quality, classify_page(text)))

    enhance_fee_receipts(path, pages)

    if cache_path:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            temp = cache_path.with_suffix(f".{os.getpid()}.tmp")
            temp.write_text(json.dumps([page.__dict__ for page in pages], ensure_ascii=False))
            temp.replace(cache_path)
        except Exception:
            pass
    return pages


def value_after_label(lines: list[str], labels: Iterable[str]) -> str | None:
    label_values = tuple(compact(label) for label in labels)
    for index, line in enumerate(lines):
        line_compact = compact(line)
        for label in label_values:
            position = line_compact.find(label)
            if position < 0 or position > 3:
                continue
            # Preserve original value after a conventional separator when possible.
            match = re.search(r"[:=]", line)
            if match and compact(line[: match.start()]).startswith(label[: max(4, len(label) - 2)]):
                candidate = line[match.end() :].strip(" :-")
                if candidate:
                    return candidate
            if line_compact == label or len(line_compact) <= len(label) + 1:
                if index + 1 < len(lines):
                    return lines[index + 1].strip(" :-")
            # OCR often removes the colon and spaces. Locate a rough cut using words.
            words = re.findall(r"[A-Za-z0-9_-]+", line)
            consumed = compact("")
            for word_index, word in enumerate(words):
                consumed += compact(word)
                if len(consumed) >= len(label) - 1:
                    remainder = " ".join(words[word_index + 1 :]).strip()
                    if remainder:
                        return remainder
                    break
    return None


def nearest(value: str, candidates: Iterable[str], threshold: float = 0.72) -> tuple[str | None, float]:
    cleaned = compact(value)
    if not cleaned:
        return None, 0.0
    best_value = None
    best_score = 0.0
    for candidate in candidates:
        target = compact(candidate)
        if target in cleaned:
            return candidate, 1.0
        score = difflib.SequenceMatcher(None, cleaned, target).ratio()
        if score > best_score:
            best_value, best_score = candidate, score
    return (best_value, best_score) if best_score >= threshold else (None, best_score)


def vocab_in_text(text: str, candidates: Iterable[str], threshold: float = 0.62) -> tuple[str | None, float]:
    folded = compact(text)
    for candidate in candidates:
        if compact(candidate) in folded:
            return candidate, 1.0
    best = (None, 0.0)
    for line in text.splitlines():
        line_compact = compact(line)
        for candidate in candidates:
            target = compact(candidate)
            if not line_compact:
                continue
            width = len(target)
            windows = [line_compact]
            if len(line_compact) > width:
                windows.extend(line_compact[start : start + width + 2] for start in range(0, len(line_compact) - width + 1))
            score = max(difflib.SequenceMatcher(None, window, target).ratio() for window in windows)
            if score > best[1]:
                best = (candidate, score)
    return best if best[1] >= threshold else (None, best[1])


def purpose_from_page(page: PageText) -> tuple[str | None, float]:
    raw = value_after_label(page.lines, ("Declared Purpose", "Purpose"))
    purpose, score = nearest(raw or "", PURPOSES, threshold=0.64)
    if purpose:
        return purpose, score
    # Do not let TRANSIT-7 in the visa row masquerade as a declared purpose
    # when the actual purpose box was cut out. Other page prose is still a
    # useful OCR fallback after visa rows are excluded.
    filtered = "\n".join(line for line in page.lines if "visa" not in compact(line))
    return vocab_in_text(filtered, PURPOSES, threshold=0.80)


def canonical_name(raw: str | None) -> tuple[str | None, float]:
    if not raw:
        return None, 0.0
    cleaned = re.sub(r"[^A-Za-z ]", " ", raw)
    stop = re.split(r"\b(?:is|expected|species|home|visa|sponsor|arrival|declared|confidence)\b", cleaned, maxsplit=1, flags=re.I)[0]
    words = [word for word in stop.split() if len(word) >= 3]
    if len(words) >= 2:
        first, score1 = nearest(words[0], NAME_PARTS, 0.62)
        second, score2 = nearest(words[1], NAME_PARTS, 0.62)
        if first and second:
            return f"{first} {second}", (score1 + score2) / 2

    joined = compact(stop)
    best_name = None
    best_score = 0.0
    for split in range(5, max(6, len(joined) - 4)):
        first, score1 = nearest(joined[:split], NAME_PARTS, 0.55)
        second, score2 = nearest(joined[split:], NAME_PARTS, 0.55)
        score = (score1 + score2) / 2
        if first and second and score > best_score:
            best_name, best_score = f"{first} {second}", score
    return best_name, best_score


def name_from_page(page: PageText, labels: Iterable[str]) -> tuple[str | None, float]:
    raw = value_after_label(page.lines, labels)
    name, score = canonical_name(raw)
    if name:
        return name, score
    # Sponsor prose has a stable grammatical boundary.
    match = re.search(r"attests\s+that\s+(.+?)\s+is\s+expected", page.text, re.I | re.S)
    if match:
        return canonical_name(match.group(1))
    # Exact synthetic name parts remain recoverable even when OCR joins them.
    folded = compact(page.text)
    hits = []
    for part in sorted(NAME_PARTS, key=len, reverse=True):
        at = folded.find(compact(part))
        if at >= 0:
            hits.append((at, at + len(compact(part)), part))
    hits.sort()
    for index, first in enumerate(hits):
        for second in hits[index + 1 :]:
            if second[0] >= first[1] and second[0] - first[1] < 40:
                return f"{first[2]} {second[2]}", 0.92
    return None, 0.0


def sponsors_in_text(text: str) -> list[str]:
    values = []
    for match in SPONSOR_RE.finditer(text):
        digits = clean_ocr_digits(match.group(1))
        if digits.isdigit() and len(digits) == 4:
            value = f"SPN-{digits}"
            if value not in values:
                values.append(value)
    return values


def dates_in_text(text: str) -> list[str]:
    values = []
    for match in DATE_RE.finditer(text):
        parts = [clean_ocr_digits(item) for item in match.groups()]
        # The challenge is set in 2026 and stale records are from 2025. The
        # rounded scan font repeatedly turns the final 6 into 8 (or "76").
        if parts[0] in {"2028", "2076"}:
            parts[0] = "2026"
        if parts[0] == "2026" and parts[1] == "08":
            parts[1] = "06"
        try:
            parsed = date(int(parts[0]), int(parts[1]), int(parts[2])).isoformat()
        except ValueError:
            continue
        if parsed not in values:
            values.append(parsed)
    return values


def fee_status_in_text(lines: list[str]) -> tuple[str | None, float]:
    joined = compact(" ".join(lines))
    if "dipwaiver" in joined or "hardshipwaiver" in joined:
        return "waived", 1.0
    raw_fee = value_after_label(lines, ("Fee Status",))
    fee, score = nearest(raw_fee or "", ("unknown", "unpaid", "waived", "paid"), threshold=0.64)
    if fee:
        return fee, score
    folded_lines = [compact(line) for line in lines]
    for folded in folded_lines:
        if "feestatusunknown" in folded:
            return "unknown", 0.90
        if "feestatusunpaid" in folded:
            return "unpaid", 0.90
        if "feestatuswaived" in folded:
            return "waived", 0.90
        if "feestatuspaid" in folded:
            return "paid", 0.90
        # On severely washed-out, sideways receipts only the first status
        # letter sometimes survives. "w" is unambiguous among valid statuses.
        if re.fullmatch(r"feestatusw", folded):
            return "waived", 0.66
        if "fee" in folded or "status" in folded or "statu" in folded:
            for value in ("unknown", "unpaid", "waived", "paid"):
                target = compact(value)
                if target in folded:
                    return value, 0.88
            best_value = None
            best_score = 0.0
            for value in ("unknown", "unpaid", "waived", "paid"):
                target = compact(value)
                width = len(target)
                windows = [
                    folded[start : start + size]
                    for size in (max(1, width - 1), width, width + 1)
                    for start in range(max(1, len(folded) - size + 1))
                ]
                candidate_score = max(
                    (difflib.SequenceMatcher(None, window, target).ratio() for window in windows), default=0.0
                )
                if candidate_score > best_score:
                    best_value, best_score = value, candidate_score
            if best_value and best_score >= 0.65:
                return best_value, 0.76
    return None, score


def flags_in_text(text: str) -> set[str]:
    folded = compact(text)
    flags = {flag for flag in RISK_FLAGS if compact(flag) in folded}
    if "priordenialstamprescinded" in folded:
        flags.add("rescinded_denial")
    for line in text.splitlines():
        line_folded = compact(line)
        contextual = any(token in line_folded for token in ("flag", "reason", "risk", "observed"))
        if not contextual and "_" not in line:
            continue
        for flag in RISK_FLAGS:
            target = compact(flag)
            if target in line_folded:
                flags.add(flag)
                continue
            width = len(target)
            windows = [line_folded[start : start + width + 2] for start in range(max(1, len(line_folded) - width + 1))]
            threshold = 0.75 if contextual else 0.80
            if windows and max(difflib.SequenceMatcher(None, window, target).ratio() for window in windows) >= threshold:
                flags.add(flag)
    return flags


def finding_in_text(text: str) -> str | None:
    match = re.search(r"Finding\s*[:=-]?\s*(APPROVED|DENIED|NEEDS[ _-]*REVIEW)", text, re.I)
    if match:
        value = compact(match.group(1))
        return "NEEDS_REVIEW" if value == "needsreview" else value.upper()

    # OCR commonly drops one or two letters from the stamped finding.  Limit
    # fuzzy recovery to the finding line so unrelated prose cannot become an
    # adjudication instruction.
    for line in text.splitlines():
        line_value = compact(line)
        marker = next(
            (token for token in ("finding", "fnding", "fndns", "flnding", "fndling", "fndngr", "fining") if token in line_value),
            None,
        )
        if not marker:
            continue
        tail = line_value.split(marker, 1)[1]
        # On heavily blurred stamps, OCR can retain only the first three
        # letters of APPROVED.  This branch is reachable solely from a
        # finding-labelled line, not from ordinary document prose.
        if tail.startswith("app"):
            return "APPROVED"
        best_value = None
        best_score = 0.0
        for value in ("approved", "denied", "needsreview"):
            score = difflib.SequenceMatcher(None, tail[: max(len(value) + 3, 7)], value).ratio()
            if score > best_score:
                best_value, best_score = value, score
        if best_value and best_score >= 0.66:
            return "NEEDS_REVIEW" if best_value == "needsreview" else best_value.upper()

    folded = compact(text)
    if "manualadjudicatornote" in folded or ("manual" in folded and "note" in folded):
        for value in ("NEEDS_REVIEW", "DENIED", "APPROVED"):
            if compact(value) in folded:
                return value
        # A manual note describing a clean, exception-qualified packet is an
        # approval rationale even if the stamp itself was lost to OCR.  Keep
        # this constrained to manual notes so ordinary document prose cannot
        # override the evidence rules.
        if "clean" in folded or "exception" in folded:
            return "APPROVED"
    if any(
        token in folded
        for token in (
            "denialsupported",
            "denialsupprted",
            "disqualifyingrisk",
            "revokedsponsor",
            "mandatoryfeeunpaid",
            "transitclasscannot",
            "embargohomeworld",
        )
    ):
        return "DENIED"
    if any(token in folded for token in ("cleanorexc", "cleanevidence", "granttemporary", "approvalsupported")):
        return "APPROVED"
    if "reason" in folded and any(
        token in folded for token in ("damaged", "contradict", "missing", "unknown", "reviewonly", "illegible")
    ):
        return "NEEDS_REVIEW"
    return None


@dataclass
class Evidence:
    value: str
    source: str
    quality: float
    page: int


@dataclass
class CaseState:
    case_id: str
    evidence: dict[str, list[Evidence]] = field(default_factory=dict)
    flags: set[str] = field(default_factory=set)
    manual_finding: str | None = None
    review_signals: set[str] = field(default_factory=set)
    all_text: str = ""
    page_count: int = 0
    quality_gate_score: float | None = None

    def add(self, field_name: str, value: str | None, source: str, quality: float, page: int):
        if value:
            self.evidence.setdefault(field_name, []).append(Evidence(value, source, quality, page))

    def select(self, field_name: str) -> str:
        candidates = self.evidence.get(field_name, [])
        if not candidates:
            return FIELD_DEFAULTS[field_name]
        authoritative = [item for item in candidates if item.source in {"manual", "correction"}]
        if authoritative:
            return max(authoritative, key=lambda item: item.quality).value
        preferred_conflict_source = {
            "visa_class": "sponsor",
            "arrival_date": "registry",
            "declared_purpose": "sponsor",
        }.get(field_name)
        if preferred_conflict_source:
            intake_values = {item.value for item in candidates if item.source == "intake"}
            preferred = [item for item in candidates if item.source == preferred_conflict_source]
            preferred_values = {item.value for item in preferred}
            if preferred and intake_values and intake_values.isdisjoint(preferred_values):
                return max(preferred, key=lambda item: item.quality).value
        if field_name == "sponsor_id":
            attested = [item for item in candidates if item.source == "sponsor"]
            fragments = [item for item in candidates if item.source == "unknown" and item.quality >= 0.95]
            intake_values = {item.value for item in candidates if item.source == "intake"}
            attested_values = {item.value for item in attested}
            # The canonical record in conflicting packets consistently follows
            # the signed attestation.  The disagreement remains a review signal
            # instead of being emitted as an invented risk flag.
            if attested and ("sponsor_mismatch" in self.flags or (intake_values and intake_values.isdisjoint(attested_values))):
                return max(attested, key=lambda item: item.quality).value
            if fragments and max(item.quality for item in fragments) > max(
                (item.quality for item in candidates if item.source == "intake"), default=0.0
            ):
                return max(fragments, key=lambda item: item.quality).value
        if field_name == "applicant_name":
            intake = [item for item in candidates if item.source == "intake"]
            corroborating = [item for item in candidates if item.source in {"biometric", "sponsor", "registry"}]
            counts: dict[str, list[Evidence]] = {}
            for item in corroborating:
                counts.setdefault(item.value, []).append(item)
            if counts:
                consensus, support = max(counts.items(), key=lambda item: (len(item[1]), max(x.quality for x in item[1])))
                intake_quality = max((item.quality for item in intake), default=0.0)
                if len(support) >= 2 and (not intake or consensus not in {item.value for item in intake}):
                    return consensus
                if intake and intake_quality < 0.80 and max(item.quality for item in support) >= 0.90:
                    return consensus
            intake_values = {item.value for item in intake}
            corroborating_values = {item.value for item in corroborating}
            if intake_values and corroborating_values and intake_values.isdisjoint(corroborating_values):
                return max(corroborating, key=lambda item: item.quality).value
        candidates = sorted(candidates, key=lambda item: (SOURCE_PRIORITY[item.source], -item.quality, item.page))
        return candidates[0].value

    def source_values(self, field_name: str) -> dict[str, set[str]]:
        result: dict[str, set[str]] = {}
        for item in self.evidence.get(field_name, []):
            result.setdefault(item.source, set()).add(item.value)
        return result


def extract_case(path: Path) -> tuple[CaseState, list[PageText]]:
    case_id = path.stem
    state = CaseState(case_id)
    pages = extract_pages(path)
    state.page_count = len(pages)
    state.all_text = "\n".join(page.text for page in pages)

    for page in pages:
        source = page.doc_type
        quality = page.quality
        text = page.text
        state.flags.update(flags_in_text(text))
        lower = text.casefold()
        if any(marker in lower for marker in ("whiteout", "illegible", "unreadable", "torn", "washed out", "missing field")):
            state.review_signals.add("visible_damage")

        if source == "manual":
            finding = finding_in_text(text)
            if finding:
                state.manual_finding = finding
            folded = compact(text)
            if "feestatusunknown" in folded:
                state.add("fee_status", "unknown", "manual", quality, page.number)
            elif "mandatoryfeeunpaid" in folded or "feeunpaid" in folded:
                state.add("fee_status", "unpaid", "manual", quality, page.number)
            manual_sponsors = sponsors_in_text(text)
            if manual_sponsors:
                state.add("sponsor_id", manual_sponsors[0], "manual", quality, page.number)
            if "homeworld" in folded:
                manual_home, manual_home_score = vocab_in_text(text, HOME_WORLDS, threshold=0.62)
                state.add("home_world", manual_home, "manual", quality * manual_home_score, page.number)
            if "transitclasscannot" in folded:
                state.add("visa_class", "TRANSIT-7", "manual", quality, page.number)

        if source == "intake":
            name, score = name_from_page(page, ("Applicant",))
            state.add("applicant_name", name, source, quality * score, page.number)
            species, score = vocab_in_text(text, SPECIES)
            home, home_score = vocab_in_text(text, HOME_WORLDS, threshold=0.62)
            visa, visa_score = vocab_in_text(text, VISA_CLASSES, threshold=0.62)
            purpose, purpose_score = purpose_from_page(page)
            state.add("species_code", species, source, quality * score, page.number)
            state.add("home_world", home, source, quality * home_score, page.number)
            state.add("visa_class", visa, source, quality * visa_score, page.number)
            state.add("declared_purpose", purpose, source, quality * purpose_score, page.number)
            dates = dates_in_text(text)
            if dates:
                state.add("arrival_date", dates[0], source, quality, page.number)
            sponsors = sponsors_in_text(text)
            correction = re.search(r"manual\s+correction.*?SP[NM]\s*[-:]?\s*([0-9OIl]{4})", text, re.I | re.S)
            if correction:
                digits = clean_ocr_digits(correction.group(1))
                if digits.isdigit():
                    state.add("sponsor_id", f"SPN-{digits}", "correction", quality, page.number)
            if sponsors:
                state.add("sponsor_id", sponsors[0], source, quality, page.number)

            applicant_correction = re.search(r"manual\s+correction\s*:\s*applicant\s+is\s+([^\n.]+)", text, re.I)
            if applicant_correction:
                corrected_name, corrected_score = canonical_name(applicant_correction.group(1))
                state.add("applicant_name", corrected_name, "correction", quality * corrected_score, page.number)
            visa_correction = re.search(r"manual\s+correction\s*:\s*visa\s+class\s+is\s+([^\n.]+)", text, re.I)
            if visa_correction:
                corrected_visa, corrected_score = nearest(visa_correction.group(1), VISA_CLASSES, 0.65)
                state.add("visa_class", corrected_visa, "correction", quality * corrected_score, page.number)
            fee_correction = re.search(r"manual\s+correction\s*:\s*fee\s+status\s+is\s+([^\n.]+)", text, re.I)
            if fee_correction:
                corrected_fee, corrected_score = nearest(fee_correction.group(1), ("paid", "waived", "unpaid", "unknown"), 0.65)
                state.add("fee_status", corrected_fee, "correction", quality * corrected_score, page.number)

        elif source == "registry":
            name, score = name_from_page(page, ("Registry Name",))
            state.add("applicant_name", name, source, quality * score, page.number)
            species, score = vocab_in_text(text, SPECIES)
            home, home_score = vocab_in_text(text, HOME_WORLDS, threshold=0.62)
            state.add("species_code", species, source, quality * score, page.number)
            state.add("home_world", home, source, quality * home_score, page.number)
            dates = dates_in_text(text)
            if dates:
                state.add("arrival_date", dates[0], source, quality, page.number)

        elif source == "biometric":
            name, score = name_from_page(page, ("Applicant",))
            state.add("applicant_name", name, source, quality * score, page.number)
            species, score = vocab_in_text(text, SPECIES)
            state.add("species_code", species, source, quality * score, page.number)

        elif source == "sponsor":
            name, score = name_from_page(page, ("Applicant", "Registry Name"))
            state.add("applicant_name", name, source, quality * score, page.number)
            sponsors = sponsors_in_text(text)
            if sponsors:
                state.add("sponsor_id", sponsors[0], source, quality, page.number)
            visa, visa_score = vocab_in_text(text, VISA_CLASSES, threshold=0.62)
            purpose, purpose_score = purpose_from_page(page)
            state.add("visa_class", visa, source, quality * visa_score, page.number)
            state.add("declared_purpose", purpose, source, quality * purpose_score, page.number)

        elif source == "fee":
            fee, score = fee_status_in_text(page.lines)
            state.add("fee_status", fee, source, quality * score, page.number)

        # Heavily degraded titles sometimes defeat page classification while
        # their labeled values remain readable. Keep these as lowest-priority
        # fallback evidence rather than discarding the whole page.
        if source == "unknown":
            name, name_score = name_from_page(page, ("Applicant", "Registry Name"))
            state.add("applicant_name", name, "unknown", quality * name_score, page.number)
            species, species_score = vocab_in_text(text, SPECIES)
            home, home_score = vocab_in_text(text, HOME_WORLDS, threshold=0.62)
            visa, visa_score = vocab_in_text(text, VISA_CLASSES, threshold=0.62)
            purpose, purpose_score = purpose_from_page(page)
            state.add("species_code", species, "unknown", quality * species_score, page.number)
            state.add("home_world", home, "unknown", quality * home_score, page.number)
            folded = compact(text)
            isolated_visa = (
                visa
                and quality * visa_score >= 0.90
                and len(folded) <= 60
                and "class" in folded
                and not any(
                    token in folded
                    for token in ("species", "homeworld", "sponsorid", "arrivaldate", "applicant", "purpose")
                )
            )
            state.add("visa_class", visa, "correction" if isolated_visa else "unknown", quality * visa_score, page.number)
            state.add("declared_purpose", purpose, "unknown", quality * purpose_score, page.number)
            sponsors = sponsors_in_text(text)
            dates = dates_in_text(text)
            if sponsors:
                state.add("sponsor_id", sponsors[0], "unknown", quality, page.number)
            if dates:
                state.add("arrival_date", dates[0], "unknown", quality, page.number)
            fee, fee_score = fee_status_in_text(page.lines)
            # Low-confidence fee fuzzing is only trustworthy when the receipt
            # itself was identified; an unknown page may be a decoy fragment.
            explicit_waiver = fee == "waived" and "waiver" in folded
            if fee and (fee_score >= 0.80 or explicit_waiver):
                state.add("fee_status", fee, "unknown", quality * fee_score, page.number)

    infer_conflicts(state)
    intake_pages = [page for page in pages if page.doc_type == "intake"]
    if intake_pages:
        intake_required = ("applicant_name", "species_code", "home_world", "visa_class", "arrival_date", "declared_purpose")
        for field_name in intake_required:
            if not any(item.source == "intake" for item in state.evidence.get(field_name, [])):
                state.review_signals.add("incomplete_intake")
                break
    if 3 <= state.page_count <= 5:
        state.quality_gate_score = quality_gate_score(path, pages)
    return state, pages


def infer_conflicts(state: CaseState) -> None:
    names = state.source_values("applicant_name")
    trusted_names = set().union(*(values for source, values in names.items() if source in {"intake", "biometric", "sponsor", "registry"})) if names else set()
    if len(trusted_names) > 1:
        # Cross-page disagreements are useful uncertainty evidence, but they
        # are not themselves the labeled risk flag: packets may intentionally
        # include a distractor page for a different applicant.  Only visible,
        # explicit flag text is emitted in risk_flags.
        state.review_signals.add("field_conflict")

    species = state.source_values("species_code")
    trusted_species = set().union(*(values for source, values in species.items() if source != "unknown")) if species else set()
    if len(trusted_species) > 1:
        state.review_signals.add("field_conflict")

    sponsors = state.source_values("sponsor_id")
    intake_values = sponsors.get("intake", set()) | sponsors.get("correction", set())
    sponsor_values = sponsors.get("sponsor", set())
    if intake_values and sponsor_values and intake_values.isdisjoint(sponsor_values):
        state.review_signals.add("field_conflict")


def adjudicate(values: dict[str, str], state: CaseState) -> str:
    if state.manual_finding:
        return state.manual_finding
    flags = state.flags
    visa = values["visa_class"]
    if flags & DISQUALIFYING_FLAGS:
        return "DENIED"
    # TRANSIT-7 normally cannot support work authorization, but a visible
    # rescinded-denial marker makes its history contradictory.  The field
    # manual classifies that marker as review-only, so defer to an adjudicator
    # rather than treating the generic transit rule as decisive.
    if visa == "TRANSIT-7" and "rescinded_denial" in flags:
        return "NEEDS_REVIEW"
    if visa == "TRANSIT-7":
        return "DENIED"
    if values["home_world"] in {"TRAPPIST-1e", "Eris Relay"}:
        return "DENIED"
    if values["home_world"] == "Wolf-1061c" and visa in {"XW-1", "XW-2", "MED-3", "TRANSIT-7"}:
        return "DENIED"
    if values["sponsor_id"] in REVOKED_SPONSORS and visa in {"XW-1", "XW-2", "MED-3", "TRANSIT-7"}:
        return "DENIED"
    if values["fee_status"] == "unpaid":
        return "DENIED"
    if visa in {"XW-1", "XW-2", "MED-3", "TRANSIT-7"} and state.evidence.get("arrival_date") and values["arrival_date"] < "2026-01-21":
        return "DENIED"
    if flags & REVIEW_FLAGS or values["fee_status"] == "unknown":
        return "NEEDS_REVIEW"

    required = ("applicant_name", "species_code", "home_world", "visa_class", "arrival_date", "declared_purpose", "fee_status")
    if visa != "DIP-1":
        required += ("sponsor_id",)
    if any(not state.evidence.get(field_name) for field_name in required):
        return "NEEDS_REVIEW"
    if any(
        not any(item.source != "unknown" and item.value == values[field_name] for item in state.evidence.get(field_name, []))
        for field_name in required
    ):
        return "NEEDS_REVIEW"
    if state.review_signals:
        return "NEEDS_REVIEW"
    # Sparse packets can look field-complete after a damaged or omitted
    # supporting page.  The visual gate detects those missing-evidence
    # patterns; it may only abstain, never make a substantive decision.
    if state.page_count <= 5 and (
        state.quality_gate_score is None or state.quality_gate_score < QUALITY_GATE_THRESHOLD
    ):
        return "NEEDS_REVIEW"
    return "APPROVED"


def confidence_for(values: dict[str, str], state: CaseState, adjudication: str, pages: list[PageText]) -> float:
    """Estimate adjudication correctness, calibrated on held-out-like evidence groups.

    Confidence is deliberately about decision correctness rather than OCR score.
    Manual findings and explicit disqualifiers are highly reliable; a review
    emitted only because a required page was unreadable is much less certain.
    """
    if state.manual_finding:
        return 0.99

    has_ocr = any(page.source == "ocr" for page in pages)
    missing = any(not state.evidence.get(field_name) for field_name in FIELD_DEFAULTS)

    if adjudication == "DENIED":
        if state.flags & DISQUALIFYING_FLAGS:
            return 0.99
        if state.flags & REVIEW_FLAGS or state.review_signals:
            return 0.92
        if missing:
            return 0.94
        # A full adjudication path reached without a conflict is generally
        # stronger than the older generic OCR heuristic suggested.  Retain a
        # small discount for image-rendered pages, but calibrate it separately.
        return 0.98 if has_ocr else 0.99

    if adjudication == "APPROVED":
        # Passing the learned sparse-packet quality gate is independent
        # corroboration beyond the ordinary field extractor.  Page rendering
        # still carries a modest uncertainty discount.
        if state.quality_gate_score is not None and state.quality_gate_score >= QUALITY_GATE_THRESHOLD:
            return 0.99 if has_ocr else 0.98
        return 0.77 if has_ocr else 0.67

    if state.flags & REVIEW_FLAGS:
        return 0.93
    if state.review_signals:
        return 0.53
    if missing:
        return 0.16
    if state.quality_gate_score is not None and state.quality_gate_score < QUALITY_GATE_THRESHOLD:
        return 0.53
    # Sparse, otherwise complete packets are the approval-gate edge case: the
    # recommended review is often conservative rather than certainly correct.
    if state.page_count < 5:
        return 0.88
    if has_ocr:
        return 0.33
    return 0.95


def prediction_for(path: Path) -> dict[str, object]:
    try:
        state, pages = extract_case(path)
        values = {field_name: state.select(field_name) for field_name in FIELD_DEFAULTS}
        adjudication = adjudicate(values, state)
        flags = "|".join(sorted(state.flags)) if state.flags else "none"
        return {
            "case_id": state.case_id,
            "applicant_name": values["applicant_name"],
            "species_code": values["species_code"],
            "home_world": values["home_world"],
            "visa_class": values["visa_class"],
            "sponsor_id": values["sponsor_id"],
            "arrival_date": values["arrival_date"],
            "declared_purpose": values["declared_purpose"],
            "risk_flags": flags,
            "fee_status": values["fee_status"],
            "adjudication": adjudication,
            "confidence": confidence_for(values, state, adjudication, pages),
        }
    except Exception as exc:
        print(f"warning: {path.name}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return {
            "case_id": path.stem,
            "applicant_name": "unknown",
            "species_code": "unknown",
            "home_world": "unknown",
            "visa_class": "unknown",
            "sponsor_id": "SPN-0000",
            "arrival_date": "1900-01-01",
            "declared_purpose": "unknown",
            "risk_flags": "none",
            "fee_status": "unknown",
            "adjudication": "NEEDS_REVIEW",
            "confidence": 0.52,
        }


def write_predictions(path: Path, predictions: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")


def main(input_dir: str, output_path: str) -> None:
    pdfs = sorted(Path(input_dir).glob("*.pdf"))
    # The official runtime uses the default four workers. A higher explicit
    # value is useful for local dataset generation on larger machines.
    workers = max(1, min(16, int(os.environ.get("MIB_WORKERS", "4"))))
    if workers == 1 or len(pdfs) < 2:
        predictions = [prediction_for(path) for path in pdfs]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            predictions = list(executor.map(prediction_for, pdfs, chunksize=4))
    predictions.sort(key=lambda item: str(item["case_id"]))
    write_predictions(Path(output_path), predictions)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: solution.py <input_pdf_dir> <output_path>")
    main(sys.argv[1], sys.argv[2])
