from __future__ import annotations

import subprocess
import tempfile
import threading
from pathlib import Path


_RAPID_OCR_POOL_LOCK = threading.Lock()
_RAPID_OCR_POOL: dict[tuple[int, int, int], list[object]] = {}
_RAPID_OCR_POOL_MAX = 16


def _checkout_rapidocr(threads: int, side: int):
    from rapidocr_onnxruntime import RapidOCR

    key = (threads, side, id(RapidOCR))
    with _RAPID_OCR_POOL_LOCK:
        if key not in _RAPID_OCR_POOL:
            _RAPID_OCR_POOL.clear()
            _RAPID_OCR_POOL[key] = []
        bucket = _RAPID_OCR_POOL[key]
        if bucket:
            return key, bucket, bucket.pop()
    engine = RapidOCR(
        max_side_len=side,
        det_limit_side_len=side,
        det_limit_type="max",
        intra_op_num_threads=threads,
        inter_op_num_threads=1,
        print_verbose=False,
    )
    return key, bucket, engine


def _checkin_rapidocr(key: tuple[int, int, int], bucket: list[object], engine: object) -> None:
    with _RAPID_OCR_POOL_LOCK:
        # Identity also rejects engines borrowed before an A -> B -> A change.
        if _RAPID_OCR_POOL.get(key) is bucket and len(bucket) < _RAPID_OCR_POOL_MAX:
            bucket.append(engine)


def rapidocr_ocr(
    image_bytes: bytes,
    *,
    onnx_threads: int = 1,
    max_side: int = 1600,
    use_angle_cls: bool = False,
) -> str:
    threads = max(1, int(onnx_threads))
    side = max(512, int(max_side))
    key, bucket, engine = _checkout_rapidocr(threads, side)
    result, _ = engine(image_bytes, use_cls=bool(use_angle_cls))
    _checkin_rapidocr(key, bucket, engine)
    if not result:
        return ""
    lines: list[str] = []
    for item in result:
        if len(item) < 2:
            continue
        text = str(item[1]).strip()
        confidence = float(item[2]) if len(item) > 2 else 0.0
        if text and confidence >= 0.35:
            lines.append(text)
    return "\n".join(lines)


def write_cache_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def increment_ocr_stat(
    stats: dict[str, int] | None,
    lock: threading.Lock | None,
    key: str,
) -> None:
    if stats is None:
        return
    if lock is None:
        stats[key] = stats.get(key, 0) + 1
        return
    with lock:
        stats[key] = stats.get(key, 0) + 1


def tesseract_ocr(image_bytes: bytes, image_name: str) -> str:
    suffix = Path(image_name).suffix or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as image_file:
        image_file.write(image_bytes)
        image_path = Path(image_file.name)
    try:
        result = subprocess.run(
            ["tesseract", str(image_path), "stdout", "-l", "chi_sim+eng"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
        )
        return result.stdout.strip()
    finally:
        image_path.unlink(missing_ok=True)


# Compatibility aliases for the names used before OCR became its own plugin.
_rapidocr_ocr = rapidocr_ocr
_write_cache_text = write_cache_text
_increment_ocr_stat = increment_ocr_stat
_tesseract_ocr = tesseract_ocr


__all__ = [
    "increment_ocr_stat",
    "rapidocr_ocr",
    "tesseract_ocr",
    "write_cache_text",
]
