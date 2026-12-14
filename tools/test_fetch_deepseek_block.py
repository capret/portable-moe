"""Offline tests for byte-range checkpoint preparation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import fetch_deepseek_block as fetch


class DeepSeekFixtureTests(unittest.TestCase):
    def test_manifest_covers_each_routed_expert_and_table(self):
        names = {"engram-1.safetensors", "engram-map.bin"}
        self.assertEqual(len(fetch.EXPERTS), 14)
        for layer, experts in enumerate(fetch.EXPERTS):
            names.add(f"block-{layer}.safetensors")
            self.assertEqual(list(experts), sorted(set(experts)))
            self.assertTrue(all(0 <= i < 384 for i in experts))
            names.update(f"expert-{layer}-{i}.safetensors" for i in experts)
        hashes = Path(fetch.__file__).with_name("deepseek41.sha256").read_text()
        self.assertCountEqual(names, [line.split()[1] for line in hashes.splitlines()])

    def test_reject_whole_shard_or_unrelated_range_before_reading_body(self):
        with patch.object(fetch, "urlopen") as request:
            response = request.return_value.__enter__.return_value
            for status in (200, 206):
                response.status = status
                response.headers = {"Content-Range": "bytes 0-255/101535150944"}
                with self.assertRaisesRegex(ValueError, "byte range"):
                    fetch.read_range(47, 256, 256)
            response.read.assert_not_called()

    def test_failed_checksum_preserves_existing_file_and_discards_temp(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "block-0.safetensors"
            path.write_bytes(b"original")
            with patch.object(fetch, "read_range", return_value=b"abcd"):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    fetch.write_slice(path, [("test", "F32", [1], 3, 8, 4)], 1, 0)
            self.assertEqual(path.read_bytes(), b"original")
            self.assertEqual(list(path.parent.iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
