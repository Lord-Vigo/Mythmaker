import json
import os
import tempfile
from pathlib import Path

import dataset_artifacts as da


def write(path: Path, obj):
    path.write_text(json.dumps(obj))


def main():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        d = root / "ds"
        d.mkdir()
        (d / "train.bin").write_bytes(b"\x00\x01" * 4)
        (d / "val.bin").write_bytes(b"\x02\x03" * 2)
        meta = {
            "status": "ok",
            "finished_at": 1.0,
            "tokenizer": "gpt2",
            "vocab_size": 50257,
            "dtype": "uint16",
            "eot_token_id": 50256,
        }
        write(d / "meta.json", meta)
        write(d / "samples.json", {"ok": True})

        insp = da.inspect_dataset(d)
        assert insp and not insp["incomplete"]
        assert insp["meta"]["vocab_size"] == 50257
        assert insp["tokenizer"]["dtype"] == "uint16"

        # stale bin newer than meta
        future = os.stat(d / "meta.json").st_mtime + 10
        os.utime(d / "train.bin", (future, future))
        insp2 = da.inspect_dataset(d)
        assert insp2["incomplete"]
        assert "stale build" in insp2["incomplete_reason"]

        # interrupted build state
        d2 = root / "ds2"
        d2.mkdir()
        (d2 / "train.bin").write_bytes(b"\x00\x01" * 4)
        write(d2 / "build.json", {"status": "interrupted", "pid": 999999})
        insp3 = da.inspect_dataset(d2)
        assert insp3["incomplete"]
        assert "build interrupted" in insp3["incomplete_reason"]

        # restricted tokenizer validation
        d3 = root / "ds3"
        d3.mkdir()
        (d3 / "train.bin").write_bytes((0).to_bytes(2, "little") * 8)
        write(d3 / "meta.json", {"status": "ok", "finished_at": 1, "tokenizer": "qwen2-restricted",
                                 "vocab_size": 8, "dtype": "uint16", "eot_token_id": 7,
                                 "restricted_vocab": True, "tokenizer_sha256": "abc"})
        write(d3 / "samples.json", {})
        write(d3 / "tokenizer.restriction.json", {"effective_vocab_size": 8, "tokenizer_sha256": "abc"})
        out = da.validate_dataset_for_training(d3, 8)
        assert out["tokenizer"] == "qwen2-restricted"
        try:
            da.validate_dataset_for_training(d3, 9)
        except ValueError as e:
            assert "vocab" in str(e).lower()
        else:
            raise AssertionError("expected vocab mismatch")

        # training request validation
        req = da.validate_training_request(d3, vocab_override=8)
        assert req["model_vocab"] == 8
        try:
            da.validate_training_request(d3, vocab_override=7)
        except ValueError as e:
            assert "does not match dataset" in str(e)
        else:
            raise AssertionError("expected mismatch")

    print("dataset artifact tests passed")


if __name__ == "__main__":
    main()
