import json

from tokenizers import Tokenizer

import preprocess
from tokenizer_utils import (build_restricted_qwen_tokenizer,
                             describe_tokenizer_json)


def qwen_like_json():
    reserved = (50_000, 50_001, 50_002, 50_003)
    vocab = {f"t{i}": i for i in range(60_000) if i not in reserved}
    vocab.update({"t0t1": 50_000, "a": 50_001, "b": 50_002, "ab": 50_003})
    added = []
    contents = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    contents += [f"<|special{i}|>" for i in range(19)]
    for i, content in enumerate(contents):
        added.append({"id": 60_000 + i, "content": content,
                      "single_word": False, "lstrip": False, "rstrip": False,
                      "normalized": False, "special": True})
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Whitespace", "invert": False},
        "post_processor": None,
        "decoder": {"type": "BPEDecoder", "suffix": ""},
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [["a", "b"], ["t0", "t1"], ["t50000", "t1"]],
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
        },
    }


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False))


def check_restricted(tmp_path, vocab_size, base_size, eot_id):
    src = tmp_path / "native.json"
    dst = tmp_path / f"restricted-{vocab_size}.json"
    write_json(src, qwen_like_json())
    info = build_restricted_qwen_tokenizer(src, dst, vocab_size)
    assert info["native_vocab_size"] == 60_022
    assert info["effective_vocab_size"] == vocab_size
    assert info["base_vocab_size"] == base_size
    assert info["eot_token_id"] == eot_id
    assert info["retained_added_token_count"] == 22
    assert info["merges_kept"] == 2

    data = json.loads(dst.read_text())
    ids = list(data["model"]["vocab"].values())
    ids.extend(t["id"] for t in data["added_tokens"])
    assert len(ids) == len(set(ids))
    assert min(ids) == 0
    assert max(ids) == vocab_size - 1
    assert data["model"]["merges"] == [["a", "b"], ["t0", "t1"]]
    added_ids = [t["id"] for t in data["added_tokens"]]
    assert added_ids == sorted(added_ids)
    eot_entries = [t for t in data["added_tokens"]
                   if t["content"] == "<|endoftext|>"]
    assert len(eot_entries) == 1 and eot_entries[0]["id"] == eot_id

    backend = Tokenizer.from_file(str(dst))
    assert backend.token_to_id("<|endoftext|>") == eot_id
    encoded = backend.encode("a b").ids
    assert encoded and max(encoded) < vocab_size
    assert backend.decode(encoded)


def test_restricted_qwen_50257(tmp_path):
    check_restricted(tmp_path, 50_257, 50_235, 50_256)
    assert preprocess.bin_dtype(50_257) == "uint16"


def test_restricted_qwen_intermediate(tmp_path):
    check_restricted(tmp_path, 60_000, 59_978, 59_999)
    assert preprocess.bin_dtype(60_000) == "uint16"


def test_restricted_qwen_rejects_bad_vocab(tmp_path):
    src = tmp_path / "native.json"
    dst = tmp_path / "out.json"
    write_json(src, qwen_like_json())
    for bad in (50_256, 60_023):
        try:
            build_restricted_qwen_tokenizer(src, dst, bad)
        except ValueError:
            continue
        raise AssertionError(f"vocab {bad} should be rejected")


def test_restricted_qwen_hash_changes(tmp_path):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    data = qwen_like_json()
    write_json(a, data)
    first = describe_tokenizer_json(a, 50_257)
    data["added_tokens"][1]["content"] = "<|changed|>"
    write_json(b, data)
    second = describe_tokenizer_json(b, 50_257)
    assert first["tokenizer_sha256"] != second["tokenizer_sha256"]


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for name in ("full", "mid", "bad", "hash"):
            (root / name).mkdir(parents=True)
        test_restricted_qwen_50257(root / "full")
        test_restricted_qwen_intermediate(root / "mid")
        test_restricted_qwen_rejects_bad_vocab(root / "bad")
        test_restricted_qwen_hash_changes(root / "hash")
    print("restricted Qwen tokenizer tests passed")
