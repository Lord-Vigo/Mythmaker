import hashlib
import json
from pathlib import Path

EOT_TOKEN = "<|endoftext|>"
RESTRICTED_QWEN_VERSION = 1
MIN_RESTRICTED_QWEN_VOCAB = 50257


def _load_json(src):
    if isinstance(src, dict):
        return json.loads(json.dumps(src))
    if isinstance(src, Path):
        return json.loads(src.read_text())
    if isinstance(src, str):
        path = Path(src)
        if path.exists():
            return json.loads(path.read_text())
        return json.loads(src)
    raise TypeError(f"unsupported tokenizer JSON source: {type(src).__name__}")


def _digest(data):
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _native_vocab(data):
    vocab = data.get("model", {}).get("vocab") or {}
    added = data.get("added_tokens") or []
    ids = [int(v) for v in vocab.values()]
    ids.extend(int(t.get("id", -1)) for t in added)
    return max(ids, default=-1) + 1


def _merge_pieces(merge):
    if isinstance(merge, (list, tuple)) and len(merge) == 2:
        return str(merge[0]), str(merge[1])
    if isinstance(merge, str) and " " in merge:
        left, right = merge.split(" ", 1)
        return left, right
    return None


def describe_tokenizer_json(src, vocab_size=None):
    data = _load_json(src)
    vocab = data.get("model", {}).get("vocab") or {}
    added = data.get("added_tokens") or []
    native = _native_vocab(data)
    eot_id = None
    for token in added:
        if token.get("content") == EOT_TOKEN:
            eot_id = int(token.get("id", -1))
            break
    effective = int(vocab_size) if vocab_size is not None else native
    return {
        "native_vocab_size": native,
        "effective_vocab_size": effective,
        "base_vocab_size": len(vocab),
        "eot_token_id": eot_id,
        "retained_added_token_count": len(added),
        "added_token_ids": [int(t.get("id", -1)) for t in added],
        "tokenizer_sha256": _digest(data),
    }


def build_restricted_qwen_tokenizer(src, dst, vocab_size, *, keep_added=None,
                                    eot_token=EOT_TOKEN):
    data = _load_json(src)
    model = data.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        raise ValueError("restricted Qwen tokenizer requires a BPE tokenizer JSON")
    vocab = model.get("vocab")
    if not isinstance(vocab, dict):
        raise ValueError("restricted Qwen tokenizer JSON has no model.vocab")
    added = data.get("added_tokens") or []
    effective = int(vocab_size)
    native = _native_vocab(data)
    if effective < MIN_RESTRICTED_QWEN_VOCAB:
        raise ValueError(
            f"restricted Qwen vocab must be >= {MIN_RESTRICTED_QWEN_VOCAB}")
    if effective > native:
        raise ValueError(
            f"restricted Qwen vocab {effective} exceeds native vocab {native}")

    if keep_added is None:
        kept_added = [dict(t) for t in added]
    else:
        wanted = set(keep_added)
        kept_added = [dict(t) for t in added if t.get("content") in wanted]
        missing = wanted.difference(t.get("content") for t in kept_added)
        if missing:
            raise ValueError(f"Qwen tokenizer lacks special tokens: {sorted(missing)}")
    if not kept_added:
        raise ValueError("restricted Qwen tokenizer requires added tokens")
    eot_entries = [t for t in kept_added if t.get("content") == eot_token]
    if len(eot_entries) != 1:
        raise ValueError(f"restricted Qwen tokenizer needs one {eot_token}")
    base_size = effective - len(kept_added)
    if base_size < 256:
        raise ValueError("restricted Qwen vocab is too small for 22 special tokens")

    kept_vocab = {}
    for token, token_id in vocab.items():
        token_id = int(token_id)
        if 0 <= token_id < base_size:
            kept_vocab[token] = token_id
    used_ids = set(kept_vocab.values())
    unused = 0
    for token_id in range(base_size):
        if token_id in used_ids:
            continue
        token = f"__qwen_unused{unused}__"
        while token in kept_vocab:
            unused += 1
            token = f"__qwen_unused{unused}__"
        kept_vocab[token] = token_id
        used_ids.add(token_id)
        unused += 1

    kept_merges = []
    for merge in model.get("merges") or []:
        pieces = _merge_pieces(merge)
        if pieces is None:
            continue
        left, right = pieces
        if left in kept_vocab and right in kept_vocab and left + right in kept_vocab:
            kept_merges.append(merge)

    eot_entry = eot_entries[0]
    other_added = [t for t in kept_added if t is not eot_entry]
    for i, token in enumerate(other_added):
        token["id"] = base_size + i
    eot_entry["id"] = effective - 1

    all_ids = [int(t["id"]) for t in kept_added]
    all_ids.extend(kept_vocab.values())
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("restricted Qwen tokenizer produced duplicate token ids")
    if any(token_id < 0 or token_id >= effective for token_id in all_ids):
        raise ValueError("restricted Qwen tokenizer produced out-of-range token ids")

    kept_added.sort(key=lambda t: int(t["id"]))
    model["vocab"] = kept_vocab
    model["merges"] = kept_merges
    data["added_tokens"] = kept_added

    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))

    return {
        "native_vocab_size": native,
        "effective_vocab_size": effective,
        "base_vocab_size": base_size,
        "eot_token_id": int(eot_entry["id"]),
        "retained_added_token_count": len(kept_added),
        "retained_added_tokens": [t.get("content") for t in kept_added],
        "merges_kept": len(kept_merges),
        "tokenizer_sha256": _digest(data),
        "restriction_version": RESTRICTED_QWEN_VERSION,
    }
