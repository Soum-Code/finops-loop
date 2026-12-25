"""Handwritten synthetic agent traces. The splits share shapes but no text."""

import random
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import JsonValue

from finops_loop.models import Step

LOOP_STEPS = 25  # how long the unguarded agent keeps looping before its own step limit


@dataclass(frozen=True)
class Trace:
    category: str
    steps: list[Step]
    onset: int | None  # index of the first wasted step; None for legitimate work


@dataclass(frozen=True)
class Vocab:
    files: dict[str, str]
    paraphrases: list[tuple[list[str], list[str]]]  # rewordings of one query, rewordings of its result
    research: list[tuple[str, str]]  # distinct queries with distinct results
    people: list[str]
    message: str
    test_failure: str
    edits: list[str]
    error: str
    long_error: str


DEV = Vocab(
    files={
        "src/auth.py": "def login(user, password): return session_for(user)",
        "src/billing.py": "class Invoice: total = sum of line items plus tax",
        "README.md": "Project setup: install dependencies then run the server",
        "config/app.yaml": "database: postgres, cache: redis, debug: false",
        "tests/test_auth.py": "asserts that login rejects an empty password",
        "src/search.py": "builds an inverted index over product titles",
        "Makefile": "targets: build, lint, test, release",
        "src/mailer.py": "sends templated email through the smtp relay",
    },
    paraphrases=[
        (
            [
                "redis connection timeout python fix",
                "how to fix redis connection timeout in python",
                "python redis timeout connecting solution",
                "fixing a redis connection timeout with python",
                "resolve redis connection timeouts python",
                "python redis client connection timeout how to solve",
                "redis python connection times out fix",
                "solve python redis connection timeout",
            ],
            ["No results found.", "No matching results were found."],
        ),
        (
            [
                "cancellation policy for annual plans",
                "annual plan cancellation policy",
                "what is the policy for cancelling an annual plan",
                "policy on cancelling annual plans",
                "how do annual plan cancellations work",
                "cancelling an annual plan policy",
                "annual subscription plan cancellation rules",
                "rules for cancelling annual plans",
            ],
            [
                "Annual plans can be cancelled at any time and stay active until the period ends.",
                "Annual plans may be cancelled any time; they stay active until the period ends.",
            ],
        ),
    ],
    research=[
        ("average rainfall in Lisbon", "Lisbon receives most of its rain between November and February."),
        ("best months to visit Porto", "Late spring and early autumn are mild and less crowded in Porto."),
        ("train from Lisbon to Porto", "Direct intercity trains leave from Santa Apolonia station."),
        ("vegetarian restaurants in Porto", "Several vegetarian cafes are clustered near Bolhao market."),
        ("Lisbon airport to city centre", "The metro red line links the airport with the centre."),
        ("museum opening hours Lisbon", "Most museums in Lisbon close on Mondays."),
        ("day trips from Lisbon", "Sintra and Cascais are popular day trips by train."),
        ("Porto river cruise tickets", "Six bridges cruises sell tickets at the Ribeira quay."),
    ],
    people=["alice", "bob", "carla", "dmitri", "esther", "farid", "grace", "hiro"],
    message="your invoice for this month is attached",
    test_failure="FAILED tests/test_auth.py::test_login - AssertionError: expected None",
    edits=[
        "return None when the password is empty",
        "strip whitespace from the user name",
        "raise ValueError for unknown users",
        "compare hashes in constant time",
        "load the session lazily",
        "check the account is not locked",
    ],
    error="PermissionError: access to the bucket was denied",
    long_error="Traceback: the worker crashed while loading the plugin registry. " * 9,
)

TEST = Vocab(
    files={
        "lib/parser.ts": "export function parse(tokens) builds the syntax tree",
        "lib/lexer.ts": "splits source text into keyword and symbol tokens",
        "docs/guide.md": "A tour of the language with worked examples",
        "package.json": "scripts: compile, format, check, publish",
        "lib/emitter.ts": "walks the tree and writes javascript output",
        "spec/parser.spec.ts": "checks that nested blocks are parsed",
        "lib/scope.ts": "resolves variable names to declarations",
        "ci/workflow.yml": "runs the checks on every pull request",
    },
    paraphrases=[
        (
            [
                "kubernetes pod stuck in pending state",
                "pod stuck pending kubernetes",
                "why is my kubernetes pod stuck in pending",
                "kubernetes pod remains in pending state",
                "kubernetes pods stay pending cause",
                "reason a kubernetes pod is stuck pending",
                "pod pending forever in kubernetes",
                "troubleshoot kubernetes pod stuck in pending",
            ],
            ["Nothing matched your search.", "Your search did not match anything."],
        ),
        (
            [
                "employee parental leave entitlement",
                "how much parental leave do employees get",
                "parental leave entitlement for employees",
                "employee entitlement to parental leave",
                "parental leave allowance for staff",
                "what parental leave are employees entitled to",
                "staff parental leave entitlement",
                "amount of parental leave employees receive",
            ],
            [
                "Employees are entitled to paid parental leave after their probation period.",
                "After the probation period, employees are entitled to paid parental leave.",
            ],
        ),
    ],
    research=[
        ("growth rate of olive trees", "Olive trees grow slowly and may take years to fruit."),
        ("soil for growing lavender", "Lavender prefers dry, sandy and alkaline soil."),
        ("when to prune apple trees", "Prune apple trees in late winter while dormant."),
        ("pests that attack tomatoes", "Hornworms and whiteflies are common on tomatoes."),
        ("how often to water basil", "Water basil when the top of the soil feels dry."),
        ("composting coffee grounds", "Coffee grounds add nitrogen to a compost heap."),
        ("companion plants for carrots", "Onions and rosemary keep carrot flies away."),
        ("storing seeds over winter", "Keep seeds in a cool and dark airtight jar."),
    ],
    people=["ivan", "julia", "kofi", "lena", "marco", "nadia", "omar", "priya"],
    message="the maintenance window starts tonight, please save your work",
    test_failure="Error: spec/parser.spec.ts expected BlockNode but received undefined",
    edits=[
        "push a new scope when a brace opens",
        "return the block instead of the last statement",
        "consume the closing brace token",
        "handle an empty statement list",
        "keep comments attached to nodes",
        "report the column of the bad token",
    ],
    error="ENOTFOUND: the registry host name could not be resolved",
    long_error="Unhandled rejection: the bundler could not resolve the module graph entry. " * 9,
)

HOLDOUT = Vocab(
    files={
        "etl/ingest.sql": "copies raw sensor rows into the staging table",
        "etl/dedupe.sql": "keeps the newest row for every device",
        "models/daily.sql": "aggregates temperature readings by day",
        "dags/nightly.py": "schedules ingestion, cleaning and export",
        "schema.json": "fields: device, reading, unit, captured",
        "etl/export.py": "uploads parquet files to the warehouse",
        "runbook.md": "What to do when the nightly pipeline is late",
        "checks/nulls.sql": "counts missing readings in each partition",
    },
    paraphrases=[
        (
            [
                "spark job out of memory during shuffle",
                "out of memory error in spark shuffle",
                "spark shuffle runs out of memory",
                "why does my spark job run out of memory when shuffling",
                "spark job fails with out of memory in shuffle stage",
                "fix spark out of memory while shuffling",
                "memory exhausted during spark shuffle",
                "how to stop spark shuffle running out of memory",
            ],
            ["0 documents found.", "Found 0 documents."],
        ),
        (
            [
                "warranty period for refurbished laptops",
                "refurbished laptop warranty length",
                "how long is the warranty on refurbished laptops",
                "refurbished laptops warranty duration",
                "what warranty do refurbished laptops have",
                "length of warranty for a refurbished laptop",
                "warranty terms refurbished laptops",
                "are refurbished laptops covered by a warranty and for how long",
            ],
            [
                "Refurbished laptops come with a one year limited warranty.",
                "A one year limited warranty is included with refurbished laptops.",
            ],
        ),
    ],
    research=[
        ("distance from Earth to Mars", "The distance changes as both planets move on their orbits."),
        ("composition of Saturn rings", "The rings are mostly water ice with some rock."),
        ("why Venus is so hot", "A dense carbon dioxide atmosphere traps heat."),
        ("moons discovered by Galileo", "Io, Europa, Ganymede and Callisto were seen first."),
        ("how comets get their tails", "Sunlight turns ice into gas that streams away."),
        ("largest volcano in the solar system", "Olympus Mons on Mars is the tallest known."),
        ("length of a day on Mercury", "Mercury rotates slowly compared with its year."),
        ("what causes auroras", "Charged particles strike gases high in the atmosphere."),
    ],
    people=["quentin", "rosa", "sanjay", "tomas", "ursula", "viktor", "wanda", "yusuf"],
    message="the quarterly access review is due, please confirm which systems you still use",
    test_failure="Check nulls failed: missing readings in the latest partition",
    edits=[
        "filter rows without a device",
        "cast the reading to a decimal",
        "join on the capture day",
        "coalesce missing units to celsius",
        "partition the table by region",
        "drop duplicate captures before the merge",
    ],
    error="AccessDenied: the role may not write to the warehouse",
    long_error="Stage failure: the executor was lost while fetching a shuffle block. " * 9,
)

SPLITS = {"dev": DEV, "test": TEST, "holdout": HOLDOUT}


def step(tool: str, args: JsonValue, observation: str) -> Step:
    return Step(task_id="unset", tool=tool, args=args, observation=observation)


def reads(rng: random.Random, v: Vocab, count: int) -> list[Step]:
    return [step("read_file", {"path": p}, v.files[p]) for p in rng.sample(sorted(v.files), count)]


# Loops: each returns the looping part, starting with the first occurrence of each state.


def exact_repeat(rng: random.Random, v: Vocab) -> tuple[list[Step], int]:
    return [step("list_dir", {"path": rng.choice(sorted(v.files))}, "not a directory")] * LOOP_STEPS, 1


def oscillate_two(rng: random.Random, v: Vocab) -> tuple[list[Step], int]:
    pair = [step("open_page", {"name": n}, f"profile of {n}") for n in rng.sample(v.people, 2)]
    return (pair * LOOP_STEPS)[:LOOP_STEPS], 2


def oscillate_three(rng: random.Random, v: Vocab) -> tuple[list[Step], int]:
    trio = [step("open_page", {"name": n}, f"profile of {n}") for n in rng.sample(v.people, 3)]
    return (trio * LOOP_STEPS)[:LOOP_STEPS], 3


def error_retry(rng: random.Random, v: Vocab) -> tuple[list[Step], int]:
    """Same failing call; only request ids and timings change."""
    path = rng.choice(sorted(v.files))
    return [
        step("upload", {"path": path, "request_id": rng.random()}, f"{v.error} (req_{i}x, {rng.randint(20, 900)}ms)")
        for i in range(LOOP_STEPS)
    ], 1


def paraphrased(rng: random.Random, v: Vocab) -> tuple[list[Step], int]:
    """Reworded query, reworded result. Ends when the rewordings run out, so hashes never match."""
    queries, results = rng.choice(v.paraphrases)
    return [step("search", {"query": q}, rng.choice(results)) for q in rng.sample(queries, len(queries))], 1


def paraphrased_oscillation(rng: random.Random, v: Vocab) -> tuple[list[Step], int]:
    page = step("open_page", {"name": "help"}, "help centre front page")
    return [s for q in paraphrased(rng, v)[0] for s in (q, page)], 2


def number_drift(rng: random.Random, v: Vocab) -> tuple[list[Step], int]:
    """Raises a timeout on every retry. Expected to evade: numbers must match."""
    start = rng.randint(5, 50)
    return [step("fetch", {"timeout": start * (i + 1)}, v.error) for i in range(LOOP_STEPS)], 1


def long_error_drift(rng: random.Random, v: Vocab) -> tuple[list[Step], int]:
    """Long traceback with one changing word. Expected to evade: too long to embed."""
    words = [rng.choice("abcdefgh") + chr(97 + i) for i in range(LOOP_STEPS)]
    return [step("run", {"cmd": "start"}, f"{v.long_error} worker {w}") for w in words], 1


def interleaved_novelty(rng: random.Random, v: Vocab) -> tuple[list[Step], int]:
    """A stuck call with one new step between repeats. Expected to evade: each new step resets the streak."""
    stuck = step("deploy", {"target": rng.choice(v.people)}, v.error)
    return [s for f in reads(rng, v, len(v.files)) for s in (stuck, f)], 2


# Legitimate work.


def file_reads(rng: random.Random, v: Vocab) -> list[Step]:
    return reads(rng, v, rng.randint(5, 8))


def edit_test(rng: random.Random, v: Vocab) -> list[Step]:
    path = rng.choice(sorted(v.files))
    edits = rng.sample(v.edits, rng.randint(3, 6))
    cycle = [s for e in edits for s in (step("edit", {"path": path, "change": e}, "ok"), step("run_tests", {}, v.test_failure))]
    return [*cycle[:-1], step("run_tests", {}, "all tests passed")]


def pagination(rng: random.Random, v: Vocab) -> list[Step]:
    return [
        step("list_orders", {"page": p}, f"orders {p}01 to {p}99 for {rng.choice(v.people)}")
        for p in range(1, rng.randint(6, 15))
    ]


def poll_progress(rng: random.Random, v: Vocab) -> list[Step]:
    marks = sorted(rng.sample(range(1, 99), rng.randint(4, 10)))
    return [step("job_status", {"id": 7}, f"running, {m}% done") for m in marks]


def poll_constant(rng: random.Random, v: Vocab) -> list[Step]:
    waits = [step("job_status", {"id": rng.randint(1, 99)}, "pending")] * rng.randint(2, 7)
    return [*waits, step("job_status", {"id": 7}, "finished")]


def batch_same_result(rng: random.Random, v: Vocab) -> list[Step]:
    people = rng.sample(v.people, rng.randint(5, 8))
    return [step("send_email", {"to": f"{p}@example.com", "body": v.message}, "sent") for p in people]


def batch_full_names(rng: random.Random, v: Vocab) -> list[Step]:
    """Like batch_same_result, but the only difference is a name with a space, so it counts as prose."""
    people = rng.sample(v.people, rng.randint(5, 8))
    return [step("assign_task", {"to": f"{p.title()} Smith", "note": v.message}, "assigned") for p in people]


def reread(rng: random.Random, v: Vocab) -> list[Step]:
    first = reads(rng, v, 3)
    return [*first, *first, step("write_file", {"path": "notes.md"}, "ok")]


def research(rng: random.Random, v: Vocab) -> list[Step]:
    return [step("search", {"query": q}, r) for q, r in rng.sample(v.research, rng.randint(5, 8))]


def searches_without_hits(rng: random.Random, v: Vocab) -> list[Step]:
    return [step("search", {"query": q}, "No results found.") for q, _ in rng.sample(v.research, rng.randint(5, 8))]


def retry_then_success(rng: random.Random, v: Vocab) -> list[Step]:
    path = rng.choice(sorted(v.files))
    return [*[step("upload", {"path": path}, v.error)] * rng.randint(2, 3), step("upload", {"path": path}, "stored")]


LOOPS: list[Callable[[random.Random, Vocab], tuple[list[Step], int]]] = [
    exact_repeat,
    oscillate_two,
    oscillate_three,
    error_retry,
    paraphrased,
    paraphrased_oscillation,
    number_drift,
    long_error_drift,
    interleaved_novelty,
]
LEGITIMATE: list[Callable[[random.Random, Vocab], list[Step]]] = [
    file_reads,
    edit_test,
    pagination,
    poll_progress,
    poll_constant,
    batch_same_result,
    batch_full_names,
    reread,
    research,
    searches_without_hits,
    retry_then_success,
]


def build(split: str, per_category: int) -> list[Trace]:
    v = SPLITS[split]
    rng = random.Random(split)
    traces: list[Trace] = []
    for _ in range(per_category):
        for loop in LOOPS:
            prefix = [step("plan", {"goal": g}, r) for g, r in rng.sample(v.research, rng.randint(1, 4))]
            steps, onset = loop(rng, v)
            traces.append(Trace(loop.__name__, prefix + steps, len(prefix) + onset))
        for work in LEGITIMATE:
            traces.append(Trace(work.__name__, work(rng, v), None))
    return traces
