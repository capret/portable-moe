"""Offline tests for byte-range checkpoint preparation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import fetch_deepseek_block as fetch


class DeepSeekFixtureTests(unittest.TestCase):
    def test_head_download_preserves_shard_and_reuses_verified_file(self):
        payload = b"original shard"
        with TemporaryDirectory() as directory, patch.object(fetch, "CHUNK", 4), \
                patch.object(fetch, "HEAD_BYTES", len(payload)), \
                patch.object(fetch, "verify") as verify, patch.object(fetch, "read_range") as read:
            root = Path(directory)
            read.side_effect = lambda shard, start, size: payload[start:start+size]
            fetch.fetch_head(root, 1)
            self.assertEqual((root / fetch.HEAD_FILE).read_bytes(), payload)
            self.assertEqual([call.args for call in read.call_args_list],
                             [(43, 0, 4), (43, 4, 4), (43, 8, 4), (43, 12, 2)])
            verify.assert_called_once()
            read.reset_mock()
            fetch.fetch_head(root, 1)
            read.assert_not_called()
            verify.assert_called_with(root / fetch.HEAD_FILE)

    def test_manifest_covers_each_routed_expert_and_table(self):
        names = {"engram-1.safetensors", "engram-14.safetensors", "engram-map.bin", fetch.HEAD_FILE}
        self.assertEqual(len(fetch.EXPERTS), 40)
        self.assertEqual(len(fetch.DECODE_GROUPS), len(fetch.DECODE_INPUTS))
        for group in fetch.DECODE_GROUPS:
            self.assertEqual(len(group), len(fetch.EXPERTS))
        supplemental = fetch.decode_experts(1 + len(fetch.DECODE_INPUTS))
        for pos, token in enumerate(fetch.DECODE_INPUTS, len(fetch.TOKENS)):
            self.assertTrue(0 <= token < 129280)
            names.update(f"extra-{layer}-{pos}.safetensors" for layer in (0, *fetch.ENGRAM))
        for layer, experts in enumerate(fetch.EXPERTS):
            names.add(f"block-{layer}.safetensors")
            self.assertEqual(list(experts), sorted(set(experts)))
            extra = supplemental[layer]
            self.assertEqual(list(extra), sorted(set(extra) - set(experts)))
            self.assertTrue(all(0 <= i < 384 for i in experts + extra))
            names.update(f"expert-{layer}-{i}.safetensors" for i in experts + extra)
        hashes = Path(fetch.__file__).with_name("deepseek41.sha256").read_text()
        self.assertCountEqual(names, [line.split()[1] for line in hashes.splitlines()])

    def test_decode_fetch_reuses_the_original_prompt_slices(self):
        with TemporaryDirectory() as directory, patch.object(fetch, "verify") as verify, \
                patch.object(fetch, "read_range", side_effect=AssertionError("unexpected request")):
            root = Path(directory)
            names = [f"extra-{i}-{p}.safetensors" for i in (0, *fetch.ENGRAM)
                     for p in range(len(fetch.TOKENS), len(fetch.TOKENS) + len(fetch.DECODE_INPUTS))]
            names.extend(f"expert-{i}-{expert}.safetensors"
                         for i, ids in enumerate(fetch.decode_experts(1 + len(fetch.DECODE_INPUTS)))
                         for expert in ids)
            for name in names:
                (root / name).touch()
            fetch.fetch_decode(root, 1)
            self.assertEqual(verify.call_count, 3 + 126)
            verify.reset_mock()
            fetch.fetch_decode(root, 1, 1 + len(fetch.DECODE_INPUTS))
            self.assertCountEqual(names, [call.args[0].name for call in verify.call_args_list])
            for length in [1, 2 + len(fetch.DECODE_INPUTS)]:
                with self.assertRaisesRegex(ValueError, "fixture length"):
                    fetch.fetch_decode(root, 1, length)

    def test_second_engram_shard_uses_its_own_row_count_and_offsets(self):
        name = "layers.14.engram.embed.weight"
        count = 384016682
        layout = {name: {"shape": [count, 256], "dtype": "F8_E4M3",
                         "data_offsets": [16, 16 + count * 256]}}
        with patch.object(fetch, "token_map") as vocab, patch.object(fetch, "engram_rows") as rows, \
                patch.object(fetch, "header", return_value=(512, layout)) as header:
            rows.return_value.ravel.return_value.tolist.return_value = [count - 1]
            tensors = list(fetch.engram_tensors(Path("."), 14))
            header.assert_called_once_with(48)
            rows.assert_called_once_with(vocab.return_value, 14)
            self.assertEqual(tensors, [(f"layers.14.engram.embed.{count-1}.weight",
                                        "F8_E4M3", [256], 48, 528 + (count-1)*256, 256)])
            layout[name]["shape"][0] = 384006168
            with self.assertRaisesRegex(ValueError, "unexpected Engram table"):
                list(fetch.engram_tensors(Path("."), 14))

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
