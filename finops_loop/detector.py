"""Decides whether a step repeats a recent one: state hashes first, embeddings second."""

import asyncio
import hashlib
import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from finops_loop.models import Match, Policy, Step

Vector = NDArray[np.float32]

# "timestamp" is not here: a backfill that loads one hour after another differs only by it.
VOLATILE_KEYS = frozenset({"request_id", "trace_id", "span_id", "idempotency_key", "nonce"})
# Any key with one of these words, e.g. timeoutMs or max_retries: trying harder is still the same try.
_RETRY_KEY = re.compile(
    r"(?:^|[_-]|(?<=[a-z])(?=[A-Z]))(?:timeout|delay|wait|backoff|retry|retries|attempts?)(?=$|[_-]|(?-i:[A-Z]))",
    re.IGNORECASE,
)
_VOLATILE_TEXT = re.compile(
    r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:?\d\d)?"  # timestamps
    r"|\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b"  # UUIDs
    r"|\b0x[0-9a-f]+\b"  # memory addresses
    r"|\b(?:req|request|trace)[-_]\w*\d\w*"  # request ids
    r"|\b\d+(?:\.\d+)?\s?(?:ms|s|secs?|seconds)\b",  # durations
    re.IGNORECASE,
)
_NUMBER = re.compile(r"\d+")
# Marks of a command, query, path or identifier, where one changed word changes the meaning.
_CODE = re.compile(r"""[_/=|<>{}$`"*\\]|(?<!\w)'|(?<!\S)-\w|\w\.\w""")

# Longer text would be cut by the model, making edits past the cut look identical. Embedding its
# two ends instead was tried: it killed agents that re-read a growing log or a long checklist.
MAX_EMBED_CHARS = 300


class Embedder(Protocol):
    async def embed(self, texts: list[str]) -> list[Vector]:
        """Return one L2-normalised vector per text."""
        ...


class MiniLMEmbedder:
    """A sentence-transformers model on CPU, converted at startup to 8-bit ONNX for speed.

    Reads the local model cache only, never the network.
    """

    def __init__(self, model_name: str) -> None:
        # Slow imports, not needed by most tests.
        import onnxruntime
        import torch
        from onnxruntime.quantization import QuantType, quantize_dynamic
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name, device="cpu", local_files_only=True).eval()
        self._tokenizer = model.tokenizer
        self._max_tokens = model.max_seq_length

        class Encoder(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = model  # registered, so the export sees its weights

            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
                output = self.model({"input_ids": input_ids, "attention_mask": attention_mask})["sentence_embedding"]
                return torch.nn.functional.normalize(output, dim=1)

        sample = self._tokenizer(["an example"], return_tensors="pt")
        with tempfile.TemporaryDirectory() as folder:
            full, small = str(Path(folder, "full.onnx")), str(Path(folder, "small.onnx"))
            torch.onnx.export(
                Encoder(),
                (sample["input_ids"], sample["attention_mask"]),
                full,
                input_names=["input_ids", "attention_mask"],
                dynamic_axes={"input_ids": {1: "length"}, "attention_mask": {1: "length"}},
                dynamo=False,
            )
            quantize_dynamic(full, small, weight_type=QuantType.QInt8, per_channel=True)
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = 4
            self._session = onnxruntime.InferenceSession(
                Path(small).read_bytes(), options, providers=["CPUExecutionProvider"]
            )

    def _encode(self, texts: list[str]) -> list[Vector]:
        # One at a time: in a batch, short texts are padded to the longest and cost as much.
        out: list[Vector] = []
        for text in texts:
            tokens = self._tokenizer([text], truncation=True, max_length=self._max_tokens, return_tensors="np")
            inputs = {k: tokens[k].astype(np.int64) for k in ("input_ids", "attention_mask")}
            out.append(np.asarray(self._session.run(None, inputs)[0][0], dtype=np.float32))
        return out

    async def embed(self, texts: list[str]) -> list[Vector]:
        return await asyncio.to_thread(self._encode, texts)


@dataclass(frozen=True, slots=True)
class Fingerprint:
    tool: str
    state_hash: str
    observation_hash: str
    literals: str  # hash of argument names, numbers and non-prose arguments, compared exactly
    action_vecs: list[Vector] | None  # one per prose argument; None if not comparable
    observation_vec: Vector | None

    def dump(self) -> bytes:
        head = json.dumps(
            [
                self.tool,
                self.state_hash,
                self.observation_hash,
                self.literals,
                None if self.action_vecs is None else len(self.action_vecs),
                self.observation_vec is not None,
            ]
        ).encode()
        vecs = [v.astype(np.float16).tobytes() for v in [*(self.action_vecs or []), self.observation_vec] if v is not None]
        return head + b"\n" + b"".join(vecs)

    @classmethod
    def load(cls, blob: bytes) -> "Fingerprint":
        head, _, raw = blob.partition(b"\n")
        tool, state_hash, observation_hash, literals, actions, has_observation = json.loads(head)
        count = (actions or 0) + int(has_observation)
        vecs = list(np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(count, -1)) if count else []
        return cls(
            tool=tool,
            state_hash=state_hash,
            observation_hash=observation_hash,
            literals=literals,
            action_vecs=None if actions is None else vecs[:actions],
            observation_vec=vecs[-1] if has_observation else None,
        )


def _is_volatile(key: str) -> bool:
    return key.lower() in VOLATILE_KEYS or _RETRY_KEY.search(key) is not None


def _canonical(value: JsonValue) -> JsonValue:
    if isinstance(value, dict):
        return {k: _canonical(v) for k, v in sorted(value.items()) if not _is_volatile(k)}
    if isinstance(value, list):
        return [_canonical(v) for v in value]
    return value


def _leaves(value: JsonValue, path: str = "") -> list[tuple[str, str]]:
    """Every scalar argument with the path of keys leading to it."""
    if isinstance(value, dict):
        return [leaf for k, v in value.items() for leaf in _leaves(v, f"{path}/{k}")]
    if isinstance(value, list):
        return [leaf for v in value for leaf in _leaves(v, path)]
    return [] if value is None else [(path, str(value))]


def _is_prose(text: str) -> bool:
    return " " in text and _CODE.search(text) is None


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _cosine(a: Vector | None, b: Vector | None) -> float:
    # Sizes differ when the embedding model was changed while a task was running.
    return float(a @ b) if a is not None and b is not None and a.shape == b.shape else 0.0


def _is_similar(a: Fingerprint, b: Fingerprint, policy: Policy) -> bool:
    return (
        a.tool == b.tool
        and a.literals == b.literals
        and a.action_vecs is not None
        and b.action_vecs is not None
        # Argument by argument: as one text, a long shared body hides a different recipient.
        and all(
            _cosine(x, y) >= policy.action_similarity
            for x, y in zip(a.action_vecs, b.action_vecs, strict=True)
        )
        and (
            a.observation_hash == b.observation_hash
            or _cosine(a.observation_vec, b.observation_vec) >= policy.observation_similarity
        )
    )


@dataclass(frozen=True, slots=True)
class Inspection:
    match: Match
    occurrences: int  # how many recent steps this one repeats
    gap: int  # how many steps ago the latest of them was; 0 if none
    fingerprint: Fingerprint


def _inspection(match: Match, repeats: list[bool], fingerprint: Fingerprint) -> Inspection:
    """`repeats` says for each recent step, newest first, whether the current one repeats it."""
    return Inspection(match, sum(repeats), repeats.index(True) + 1 if any(repeats) else 0, fingerprint)


async def inspect(step: Step, recent: list[Fingerprint], embedder: Embedder, policy: Policy) -> Inspection:
    """Classify a step against the recent window and return its fingerprint for storage."""
    args = _canonical(step.args)
    leaves = _leaves(args)
    action_text = " ".join(leaf for _, leaf in leaves)
    observation = _VOLATILE_TEXT.sub("~", " ".join(step.observation.split()))
    observation_hash = _sha(observation)
    action_hash = _sha(json.dumps([step.tool, args], ensure_ascii=False))
    state_hash = _sha(action_hash + observation_hash)

    same = next((old for old in recent if old.state_hash == state_hash), None)
    if same:
        repeats = [old.state_hash == state_hash or _is_similar(old, same, policy) for old in recent]
        return _inspection(Match.EXACT, repeats, same)

    # With no observation there is no evidence of being stuck, so only hashes are trusted.
    prose = [leaf for _, leaf in leaves if _is_prose(leaf)]
    comparable = bool(observation) and 0 < len(action_text) <= MAX_EMBED_CHARS
    texts = list(dict.fromkeys(prose)) if comparable else []
    if 0 < len(observation) <= MAX_EMBED_CHARS and observation not in texts:
        texts.append(observation)
    vectors = dict(zip(texts, await embedder.embed(texts), strict=True)) if texts else {}
    current = Fingerprint(
        tool=step.tool,
        state_hash=state_hash,
        observation_hash=observation_hash,
        # Embeddings judge prose only. They barely separate page=2 from page=3, so numbers,
        # single words and code must match exactly, under the same argument name. Hashed because
        # they can be passwords or personal data.
        literals=_sha(
            json.dumps(
                [
                    [(path, None if _is_prose(leaf) else leaf) for path, leaf in leaves],
                    _NUMBER.findall(action_text),
                    _NUMBER.findall(observation),
                ]
            )
        ),
        action_vecs=[vectors[leaf] for leaf in prose] if comparable else None,
        observation_vec=vectors.get(observation),
    )
    repeats = [_is_similar(old, current, policy) for old in recent]
    return _inspection(Match.SEMANTIC if any(repeats) else Match.NONE, repeats, current)
