"""Bounded JSON and PNG text metadata reader. No image decoding or execution."""
import json
import struct
import zlib
from pathlib import Path

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
MAX_TEXT = 16 * 1024 * 1024
MAX_PNG = 512 * 1024 * 1024
KEYS = {"workflow", "prompt"}


class FormatError(ValueError):
    """Invalid or unsupported input."""


def parse_json(raw):
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise FormatError(f"Duplicate JSON key: {key!r}")
            result[key] = value
        return result

    def reject_constant(value):
        raise FormatError(f"Invalid JSON constant: {value}")

    try:
        if len(raw) > MAX_TEXT:
            raise FormatError("JSON exceeds the 16 MiB limit")
        result = json.loads(raw, object_pairs_hook=unique_pairs, parse_constant=reject_constant)
        if not isinstance(result, dict):
            raise FormatError("Expected a JSON object")
        return result
    except (UnicodeError, RecursionError, json.JSONDecodeError) as exc:
        raise FormatError(f"Invalid JSON: {exc}") from exc


def inflate_bounded(raw):
    try:
        decoder = zlib.decompressobj()
        result = decoder.decompress(raw, MAX_TEXT + 1)
        if len(result) > MAX_TEXT or decoder.unconsumed_tail:
            raise FormatError("Inflated text exceeds the 16 MiB limit")
        if not decoder.eof or decoder.unused_data:
            raise FormatError("Invalid compressed PNG text")
        return result
    except zlib.error as exc:
        raise FormatError("Invalid compressed PNG text") from exc


def split_null(raw):
    index = raw.find(b"\0")
    if index < 0:
        raise FormatError("Malformed PNG text: missing separator")
    return raw[:index], raw[index + 1:]


def decode_text(kind, data):
    key, rest = split_null(data)
    if not 1 <= len(key) <= 79:
        raise FormatError("Invalid PNG text keyword")
    key = key.decode("latin1")
    if key not in KEYS:
        return None
    if kind == b"tEXt":
        # ComfyUI serializes JSON using escaped Unicode.
        value = rest
    elif kind == b"zTXt":
        if not rest or rest[0] != 0:
            raise FormatError("Unsupported zTXt compression method")
        value = inflate_bounded(rest[1:])
    else:
        if len(rest) < 2 or rest[0] not in (0, 1) or rest[1] != 0:
            raise FormatError("Invalid iTXt compression flags")
        compressed = rest[0]
        _, rest = split_null(rest[2:])  # language
        _, rest = split_null(rest)  # translated keyword
        value = inflate_bounded(rest) if compressed else rest
    # tEXt formally uses Latin-1; some writers store UTF-8 anyway.
    if kind != b"iTXt":
        try:
            value.decode("utf-8")
        except UnicodeDecodeError:
            value = value.decode("latin1").encode("utf-8")
    return key, parse_json(value)


def read_png(path):
    if path.stat().st_size > MAX_PNG:
        raise FormatError("PNG exceeds the 512 MiB input limit")
    result = {}
    with path.open("rb") as stream:
        if stream.read(8) != PNG_MAGIC:
            raise FormatError("Not a PNG file")
        first = True
        text_total = 0
        while True:
            header = stream.read(8)
            if len(header) != 8:
                raise FormatError("PNG ended before IEND")
            length, kind = struct.unpack(">I4s", header)
            if first and (kind != b"IHDR" or length != 13):
                raise FormatError("Invalid PNG header")
            first = False
            if length > MAX_PNG:
                raise FormatError("PNG chunk too large")
            is_text = kind in (b"tEXt", b"zTXt", b"iTXt")
            if is_text:
                text_total += length
                if text_total > MAX_TEXT:
                    raise FormatError("PNG text exceeds the 16 MiB input limit")
            crc = zlib.crc32(kind)
            remaining = length
            data = bytearray() if is_text else None
            while remaining:
                block = stream.read(min(remaining, 65536))
                if not block:
                    raise FormatError("Truncated PNG chunk")
                crc = zlib.crc32(block, crc)
                if data is not None:
                    data.extend(block)
                remaining -= len(block)
            expected = stream.read(4)
            if len(expected) != 4 or struct.unpack(">I", expected)[0] != crc:
                raise FormatError("PNG chunk CRC mismatch")
            if data is not None:
                decoded = decode_text(kind, bytes(data))
                if decoded:
                    key, value = decoded
                    if key in result:
                        raise FormatError(f"Duplicate PNG metadata: {key}")
                    result[key] = value
            if kind == b"IEND":
                if length != 0:
                    raise FormatError("Invalid IEND")
                break
    if not result:
        raise FormatError("PNG contains no ComfyUI workflow or prompt metadata")
    return result


def read_source(path):
    """Return a map of one or more graph representations."""
    path = Path(path)
    if path.suffix.lower() == ".png":
        return read_png(path)
    if path.suffix.lower() != ".json":
        raise FormatError("Expected a .json or .png file")
    with path.open("rb") as stream:
        raw = stream.read(MAX_TEXT + 1)
    data = parse_json(raw)
    if isinstance(data.get("nodes"), list):
        return {"workflow": data}
    if isinstance(data.get("prompt"), dict):
        return {"prompt": data["prompt"]}
    return {"prompt": data}
