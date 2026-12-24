import contextlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

from comfyflowcheck.audit import audit
from comfyflowcheck.cli import main
from comfyflowcheck.metadata import FormatError, PNG_MAGIC, read_source, parse_json, inflate_bounded, MAX_TEXT


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def png(*texts):
    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    return (PNG_MAGIC + chunk(b"IHDR", header) + b"".join(texts)
            + chunk(b"IDAT", zlib.compress(b"\0\0\0\0")) + chunk(b"IEND", b""))


GRAPH = {
    "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sub/model.safetensors"}},
    "2": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": "test"}},
}
VISUAL = {"nodes": [{"id": 1, "type": "Loader", "widgets_values": ["model.safetensors"]},
                    {"id": 2, "type": "KSampler"}], "links": [[1, 1, 0, 2, 0, "MODEL"]]}
RAW = json.dumps(GRAPH).encode()


class TestMetadata(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def write(self, data, name="test.png"):
        path = self.root / name
        path.write_bytes(data)
        return path

    def test_text(self):
        path = self.write(png(chunk(b"tEXt", b"prompt\0" + RAW)))
        self.assertEqual(read_source(path), {"prompt": GRAPH})

    def test_two_fields(self):
        path = self.write(png(chunk(b"tEXt", b"prompt\0" + RAW),
                              chunk(b"tEXt", b"workflow\0" + json.dumps(VISUAL).encode())))
        self.assertEqual(read_source(path), {"prompt": GRAPH, "workflow": VISUAL})

    def test_ztxt(self):
        path = self.write(png(chunk(b"zTXt", b"prompt\0\0" + zlib.compress(RAW))))
        self.assertEqual(read_source(path)["prompt"], GRAPH)

    def test_itxt_compressed(self):
        path = self.write(png(chunk(b"iTXt", b"prompt\0\x01\0\0\0" + zlib.compress(RAW))))
        self.assertEqual(read_source(path)["prompt"], GRAPH)

    def test_itxt_plain(self):
        path = self.write(png(chunk(b"iTXt", b"prompt\0\0\0\0\0" + RAW)))
        self.assertEqual(read_source(path)["prompt"], GRAPH)

    def test_missing_metadata(self):
        with self.assertRaises(FormatError):
            read_source(self.write(png()))

    def test_duplicate_metadata(self):
        data = chunk(b"tEXt", b"prompt\0" + RAW)
        with self.assertRaises(FormatError):
            read_source(self.write(png(data, data)))

    def test_corrupt_png(self):
        data = bytearray(png(chunk(b"tEXt", b"prompt\0" + RAW)))
        data[-1] ^= 1
        with self.assertRaisesRegex(FormatError, "CRC"):
            read_source(self.write(data))

    def test_truncated(self):
        with self.assertRaises(FormatError):
            read_source(self.write(png()[:-5]))

    def test_zip_bomb(self):
        with self.assertRaisesRegex(FormatError, "limit"):
            inflate_bounded(zlib.compress(b"x" * (MAX_TEXT + 1)))

    def test_duplicate_json_keys(self):
        with self.assertRaises(FormatError):
            parse_json(b'{"a": 1, "a": 2}')

    def test_nan_json(self):
        with self.assertRaises(FormatError):
            parse_json(b'{"value": NaN}')

    def test_wrapped_api(self):
        path = self.write(json.dumps({"prompt": GRAPH, "client_id": "test"}).encode(), "prompt.json")
        self.assertEqual(read_source(path), {"prompt": GRAPH})

    def test_cli_extract_non_overwrite(self):
        path = self.write(png(chunk(b"tEXt", b"prompt\0" + RAW)))
        out = self.root / "output"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["extract", str(path), "--out", str(out)]), 0)
            old = (out / "test.prompt.json").read_bytes()
            self.assertEqual(main(["extract", str(path), "--out", str(out)]), 2)
        self.assertEqual((out / "test.prompt.json").read_bytes(), old)


class TestAudit(unittest.TestCase):
    def test_valid(self):
        result = audit(GRAPH, "prompt")
        self.assertEqual(result["node_count"], 2)
        self.assertEqual(result["link_count"], 1)
        self.assertEqual(result["issues"], [])
        self.assertEqual(result["model_references"][0]["status"], "unchecked")

    def test_visual(self):
        result = audit(VISUAL, "workflow")
        self.assertEqual(result["link_count"], 1)
        self.assertEqual(result["visual_model_candidates"][0]["name"], "model.safetensors")

    def test_visual_object_link(self):
        visual = dict(VISUAL, links=[{"origin_id": 1, "target_id": 2}])
        self.assertEqual(audit(visual, "workflow")["issues"], [])

    def test_dangling(self):
        graph = {"2": GRAPH["2"]}
        self.assertEqual(audit(graph, "prompt")["issues"][0]["code"], "dangling_link")

    def test_cycle(self):
        graph = {"1": {"class_type": "A", "inputs": {"x": ["2", 0]}},
                 "2": {"class_type": "B", "inputs": {"x": ["1", 0]}}}
        self.assertEqual(audit(graph, "prompt")["issues"][0]["code"], "cycle")

    def test_registry(self):
        result = audit(GRAPH, "prompt", known_nodes={"CheckpointLoaderSimple"})
        self.assertEqual(result["issues"][0]["code"], "unknown_node")

    def test_present_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "checkpoints" / "sub").mkdir(parents=True)
            result = audit(GRAPH, "prompt", root)
            self.assertEqual(result["model_references"][0]["status"], "not_found")
            (root / "checkpoints" / "sub" / "model.safetensors").touch()
            result = audit(GRAPH, "prompt", root)
            self.assertEqual(result["model_references"][0]["status"], "present")

    def test_traversal(self):
        for name in ("../../a.ckpt", "C:\\a.ckpt", "/etc/a", "a/../b", "a:stream"):
            graph = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": name}}}
            self.assertEqual(audit(graph, "prompt")["model_references"][0]["status"], "unsafe_path")

    def test_duplicate_visual_ids(self):
        invalid = dict(VISUAL, nodes=[VISUAL["nodes"][0], VISUAL["nodes"][0]])
        with self.assertRaises(FormatError):
            audit(invalid, "workflow")

    def test_cli_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "graph.json"
            file.write_text(json.dumps(GRAPH), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["check", str(file), "--models-dir", tmp]), 0)
                self.assertEqual(main(["check", str(file), "--models-dir", tmp, "--strict"]), 1)

    def test_large_acyclic_graph(self):
        graph = {str(i): {"class_type": "A", "inputs": {} if i == 0 else {"x": [str(i-1), 0]}}
                 for i in range(2500)}
        self.assertEqual(audit(graph, "prompt")["issues"], [])


if __name__ == "__main__":
    unittest.main()
