"""Decides whether a step repeats a recent one: state hashes first, embeddings second."""

import asyncio
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from finops_loop.models import Match, Policy, Step

Vector = NDArray[np.float32]

# "timestamp" is not here: a backfill that loads one hour after another differs only by it.
VOLATILE_KEYS = frozenset({"request_id", "trace_id", "span_id", "idempotency_key", "nonce", "attempt"})
_VOLATILE_TEXT = re.compile(
    r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:?\d\d)?"  # timestamps
    r"|\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b"  # UUIDs
    r"|\b0x[0-9a-f]+\b"  # memory addresses
    r"|\b(?:req|request|trace)[-_]\w*\d\w*"  # request ids
    r"|\b\d+(?:\.\d+)?\s?(?:ms|s|secs?|seconds)\b",  # durations
    re.IGNORECASE,
)
_NUMBER = re.compile(r"\d+")

# Longer text would be cut by the model, making edits past the cut look identical.
MAX_EMBED_CHARS = 400


class Embedder(Protocol):
    async def embed(self, texts: list[str]) -> list[Vector]:
        """Return one L2-normalised vector per text."""
        ...


class MiniLMEmbedder:
    """sentence-transformers on CPU. Reads the local model cache only, never the network."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # slow import, not needed by tests

        self._model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
        self._encode(["warm up", "the first call is slow"])

    def _encode(self, texts: list[str]) -> list[Vector]:
        matrix = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return list(np.asarray(matrix, dtype=np.float32))

    async def embed(self, texts: list[str]) -> list[Vector]:
        return await asyncio.to_thread(self._encode, texts)


@dataclass(frozen=True, slots=True)
class Fingerprint:
    tool: str
    state_hash: str
    observation_hash: str
    literals: str  # numbers and identifiers, compared exactly
    action_vec: Vector | None
    observation_vec: Vector | None

    def dump(self) -> bytes:
        head = json.dumps(
            [
                self.tool,
                self.state_hash,
                self.observation_hash,
                self.literals,
                self.action_vec is not None,
                self.observation_vec is not None,
            ]
        ).encode()
        vecs = [v.astype(np.float16).tobytes() for v in (self.action_vec, self.observation_vec) if v is not None]
        return head + b"\n" + b"".join(vecs)

    @classmethod
    def load(cls, blob: bytes) -> "Fingerprint":
        head, _, raw = blob.partition(b"\n")
        tool, state_hash, observation_hash, literals, has_action, has_observation = json.loads(head)
        count = int(has_action) + int(has_observation)
        vecs = list(np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(count, -1)) if count else []
        return cls(
            tool=tool,
            state_hash=state_hash,
            observation_hash=observation_hash,
            literals=literals,
            action_vec=vecs[0] if has_action else None,
            observation_vec=vecs[-1] if has_observation else None,
        )


def _canonical(value: JsonValue) -> JsonValue:
    if isinstance(value, dict):
        return {k: _canonical(v) for k, v in sorted(value.items()) if k.lower() not in VOLATILE_KEYS}
    if isinstance(value, list):
        return [_canonical(v) for v in value]
    if isinstance(value, str):
        return " ".join(value.split())
    return value


def _leaves(value: JsonValue) -> list[str]:
    if isinstance(value, dict):
        return [leaf for v in value.values() for leaf in _leaves(v)]
    if isinstance(value, list):
        return [leaf for v in value for leaf in _leaves(v)]
    return [] if value is None else [str(value)]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _cosine(a: Vector | None, b: Vector | None) -> float:
    return float(a @ b) if a is not None and b is not None else 0.0


def _is_similar(a: Fingerprint, b: Fingerprint, policy: Policy) -> bool:
    return (
        a.tool == b.tool
        and a.literals == b.literals
        and _cosine(a.action_vec, b.action_vec) >= policy.action_similarity
        and (
            a.observation_hash == b.observation_hash
            or _cosine(a.observation_vec, b.observation_vec) >= policy.observation_similarity
        )
    )


@dataclass(frozen=True, slots=True)
class Inspection:
    match: Match
    occurrences: int  # how many recent steps this one repeats
    fingerprint: Fingerprint


async def inspect(step: Step, recent: list[Fingerprint], embedder: Embedder, policy: Policy) -> Inspection:
    """Classify a step against the recent window and return its fingerprint for storage."""
    args = _canonical(step.args)
    leaves = _leaves(args)
    action_text = " ".join(leaves)
    observation = _VOLATILE_TEXT.sub("~", " ".join(step.observation.split()))
    observation_hash = _sha(observation)
    action_hash = _sha(json.dumps([step.tool, args], ensure_ascii=False))
    state_hash = _sha(action_hash + observation_hash)

    exact = [old for old in recent if old.state_hash == state_hash]
    if exact:
        similar = sum(_is_similar(old, exact[0], policy) for old in recent if old.state_hash != state_hash)
        return Inspection(Match.EXACT, len(exact) + similar, exact[0])

    # With no observation there is no evidence of being stuck, so only hashes are trusted.
    texts = [t for t in (action_text, observation) if observation and 0 < len(t) <= MAX_EMBED_CHARS]
    vectors = dict(zip(texts, await embedder.embed(texts), strict=True)) if texts else {}
    current = Fingerprint(
        tool=step.tool,
        state_hash=state_hash,
        observation_hash=observation_hash,
        # Embeddings judge prose only. They barely separate page=2 from page=3, or one email
        # recipient from another when the body is the same, so those must match exactly.
        literals=json.dumps(
            [
                [leaf for leaf in leaves if " " not in leaf],
                _NUMBER.findall(action_text),
                _NUMBER.findall(observation),
            ]
        ),
        action_vec=vectors.get(action_text),
        observation_vec=vectors.get(observation),
    )
    similar = sum(_is_similar(old, current, policy) for old in recent)
    return Inspection(Match.SEMANTIC if similar else Match.NONE, similar, current)
