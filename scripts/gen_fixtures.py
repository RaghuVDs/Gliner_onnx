"""Generate labeled test corpora (jsonl) with exact gold offsets.

Every document is assembled from (text, entity) pieces so gold spans are
exact by construction — never found by searching. The messy corpus applies
scripted corruptions whose own offset maps transform the gold labels.

Two generations of corpora live here and they answer different questions.

*Legacy* (``corpus_structured``/``messy``/``ocr``/``ml``) are **regression
locks**: their F1 floors are frozen and they must regenerate byte-identically,
so nothing above ``main`` may change and nothing may draw from ``rng`` before
they are built. ``main`` reseeds afterwards, which is what lets the v2 corpora
grow without moving a frozen number.

*v2* (``coverage``/``tabular``/``negatives``/``ocr_hard``/``ml_coverage``/
``multiwindow``) are **measurements**: gold data for all 35 detectable SDEs,
documents that span several model windows, OCR corruption that is allowed to
land on the documented failure mode, and documents whose correct output is
unchanged text. Their scores are expected to be below 1.000 and are reported
honestly rather than engineered upward.

Run: ~/.venvs/gliner_onnx/bin/python scripts/gen_fixtures.py
"""
from __future__ import annotations

import json
import random
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures"

rng = random.Random(20260724)

#: Reseed point for the v2 corpora. Keeps their rng draws from perturbing the
#: four frozen legacy corpora no matter how much v2 data is added.
V2_SEED = 20260725


# ------------------------------------------------------------- generators

def luhn_check_digit(partial: str) -> str:
    total = 0
    n = len(partial) + 1
    for i, ch in enumerate(partial):
        d = int(ch)
        # position from the right in the full number (check digit = pos 0)
        if (n - 1 - i) % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return str((10 - total % 10) % 10)


def gen_pan(prefix: str, length: int) -> str:
    body = prefix + "".join(rng.choice("0123456789") for _ in range(length - len(prefix) - 1))
    return body + luhn_check_digit(body)


def gen_amex() -> str:
    return gen_pan(rng.choice(["34", "37"]), 15)


def gen_visa() -> str:
    return gen_pan("4", 16)


def gen_mc() -> str:
    return gen_pan(rng.choice(["51", "52", "53", "54", "55"]), 16)


def gen_ssn() -> str:
    while True:
        area = rng.randint(1, 899)
        if area == 666:
            continue
        group = rng.randint(1, 99)
        serial = rng.randint(1, 9999)
        return f"{area:03d}-{group:02d}-{serial:04d}"


def gen_routing() -> str:
    prefix = rng.choice([f"{p:02d}" for lo, hi in ((0, 12), (21, 32), (61, 72)) for p in range(lo, hi + 1)])
    while True:
        mid = [rng.randint(0, 9) for _ in range(6)]
        d = [int(prefix[0]), int(prefix[1])] + mid
        partial = 3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + (d[2] + d[5])
        d9 = (-partial) % 10
        digits = "".join(map(str, d)) + str(d9)
        if digits[:2] == prefix:
            return digits


def gen_phone() -> str:
    area = rng.choice([a for a in range(200, 990) if a % 100 != 11])
    exch = rng.randint(200, 999)
    line = rng.randint(0, 9999)
    style = rng.choice(["{a}-{e}-{l:04d}", "({a}) {e}-{l:04d}", "{a}.{e}.{l:04d}", "+1 {a} {e} {l:04d}"])
    return style.format(a=area, e=exch, l=line)


def gen_email() -> str:
    user = rng.choice(["john.smith", "jane_doe", "mrivera", "a.chen", "info.desk"])
    dom = rng.choice(["example.com", "corpmail.io", "mail.example.org", "aexp-test.net"])
    return f"{user}{rng.randint(1, 99)}@{dom}"


def gen_ip() -> str:
    return ".".join(str(rng.randint(1, 254)) for _ in range(4))


def gen_guid() -> str:
    h = "0123456789abcdef"
    parts = [4, 2, 2, 2, 6]
    return "-".join("".join(rng.choice(h) for _ in range(p * 2)) for p in parts)


def gen_ein() -> str:
    prefix = rng.choice(["52", "13", "36", "94", "31"])
    return f"{prefix}-{rng.randint(1000000, 9999999)}"


def gen_geo() -> str:
    return f"{rng.uniform(-89, 89):.4f}, {rng.uniform(-179, 179):.4f}"


def gen_dob() -> str:
    return f"{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}/{rng.randint(1940, 2005)}"


# ------------------------------------------------------------- doc assembly

def build_doc(pieces: list[tuple[str, str | None]]) -> dict:
    """pieces: (text, sde_id_or_None). Offsets computed by construction."""
    text = ""
    entities = []
    for chunk, sde in pieces:
        if sde is not None:
            entities.append({"sde_id": sde, "start": len(text), "end": len(text) + len(chunk)})
        text += chunk
    return {"text": text, "entities": entities}


def structured_docs(n: int = 120) -> list[dict]:
    docs = []
    makers = [
        (lambda: gen_ssn(), "SDE_11", ["SSN ", "social security number ", "ssn: "]),
        (lambda: gen_amex(), "SDE_01", ["Amex card ", "card number ", "charged to card "]),
        (lambda: gen_visa(), "SDE_03", ["Visa ", "card ", "paid with card "]),
        (lambda: gen_mc(), "SDE_03", ["Mastercard ", "card no ", "card "]),
        (lambda: gen_email(), "SDE_45", ["email ", "contact ", "reach out at "]),
        (lambda: gen_phone(), "SDE_82", ["phone ", "call ", "cell "]),
        (lambda: gen_ip(), "SDE_57", ["from IP ", "server ", "logged in from "]),
        (lambda: gen_routing(), "SDE_02", ["routing number ", "ABA ", "wire routing "]),
        (lambda: gen_ein(), "SDE_81", ["EIN ", "tax id ", "employer identification number "]),
        (lambda: gen_guid(), "SDE_84", ["trace id ", "request ", "token "]),
        (lambda: gen_geo(), "SDE_10", ["at coordinates ", "gps ", "location "]),
        (lambda: gen_dob(), "SDE_40", ["DOB ", "date of birth ", "born on "]),
    ]
    fillers = [
        "Case updated. ", "Ticket resolved by agent. ", "Customer called about billing. ",
        "See attached statement. ", "No further action needed. ",
        "Follow-up scheduled for next week. ",
    ]
    for _ in range(n):
        pieces: list[tuple[str, str | None]] = [(rng.choice(fillers), None)]
        for maker, sde, prefixes in rng.sample(makers, k=rng.randint(2, 5)):
            pieces.append((rng.choice(prefixes), None))
            pieces.append((maker(), sde))
            pieces.append((rng.choice([". ", ", ", " and ", ".\n"]), None))
        pieces.append((rng.choice(fillers), None))
        docs.append(build_doc(pieces))
    return docs


def negative_docs(n: int = 40) -> list[dict]:
    """Near-miss identifiers, half of them hard negatives and half gold.

    **The `ssn` and `aba` documents used to be labelled negative and are now
    labelled gold. The text is byte-identical; only what the corpus claims
    about it changed.** They read `ssn 000-44-1280 was rejected as invalid` and
    `routing 646187656 failed validation` — a Social Security Number and a
    routing number, each written beside its own field label, each failing its
    structural rule. They were correct negatives only for as long as this
    library believed a failed checksum meant a value was not sensitive; that
    belief is the defect this corpus was asked to measure, and a real user
    lost forty values to it. This is the same move made for
    `3C:22:FB:8A:11:04` when MAC detection landed — see `_STATIC_NEGATIVES`.

    Two families stay negative, and both are load-bearing rather than left
    over:

    - **`reference <near-miss Visa> logged for audit`.** Sixteen digits under a
      word that names no payment instrument. `_PanShapeRecognizer` is
      context-required precisely so this does not fire, so it pins the
      precision half of that trade — if a future widening of the card context
      list reaches `reference`, this document turns red.
    - **`ssn 9xx-NN-NNNN was rejected as invalid`.** A `9xx` area is the
      ITIN/ATIN range, not the SSA's, so `ssn_shape` holds it back for the ITIN
      pair — and the ITIN pair needs ITIN wording, which this sentence does not
      have. Neither arm claims it. That is a real, deliberate gap and it is
      recorded here rather than in a comment nobody runs.

    `version`, `order` and `price` are ordinary hard negatives throughout.
    """
    def bad_luhn(pan: str) -> str:
        return pan[:-1] + str((int(pan[-1]) + rng.randint(1, 9)) % 10)

    def bad_ssn() -> str:
        kind = rng.choice(["area0", "area666", "area9", "group", "serial"])
        if kind == "area0":
            return f"000-{rng.randint(1, 99):02d}-{rng.randint(1, 9999):04d}"
        if kind == "area666":
            return f"666-{rng.randint(1, 99):02d}-{rng.randint(1, 9999):04d}"
        if kind == "area9":
            return f"{rng.randint(900, 999)}-{rng.randint(1, 99):02d}-{rng.randint(1, 9999):04d}"
        if kind == "group":
            return f"{rng.randint(1, 899):03d}-00-{rng.randint(1, 9999):04d}"
        return f"{rng.randint(1, 899):03d}-{rng.randint(1, 99):02d}-0000"

    def bad_routing() -> str:
        d = gen_routing()
        return d[:-1] + str((int(d[-1]) + rng.randint(1, 9)) % 10)

    docs = []
    for _ in range(n):
        kind = rng.choice(["luhn", "ssn", "aba", "version", "order", "price"])
        # Every branch below draws exactly the random numbers it drew before
        # this function started labelling anything: the legacy corpora are
        # regression locks and their text must regenerate byte-for-byte.
        entities: list[dict] = []
        if kind == "luhn":
            text = f"reference {bad_luhn(gen_visa())} logged for audit"
        elif kind == "ssn":
            value = bad_ssn()
            text = f"ssn {value} was rejected as invalid"
            if value[:3] < "900":
                entities = [{"sde_id": "SDE_11", "start": 4, "end": 4 + len(value)}]
        elif kind == "aba":
            value = bad_routing()
            text = f"routing {value} failed validation"
            entities = [{"sde_id": "SDE_02", "start": 8, "end": 8 + len(value)}]
        elif kind == "version":
            text = f"upgraded to version {rng.randint(1,9)}.{rng.randint(0,20)}.{rng.randint(0,20)}.{rng.randint(0,9)} today"
        elif kind == "order":
            text = f"order total was {rng.randint(100,999)}.{rng.randint(10,99)} last month"
        else:
            text = "the price moved 1.5, 2.7 percent this quarter"
        docs.append({"text": text, "entities": entities})
    return docs


def ml_docs() -> list[dict]:
    names = ["John Smith", "Maria Gonzalez", "Wei Chen", "Aisha Khan", "Emily Carter",
             "David Okafor", "Sarah Miller", "James Lee"]
    streets = ["742 Evergreen Terrace", "221 Baker Street", "1600 Market Street",
               "55 Water Street", "910 Elm Avenue"]
    docs = []
    for name in names:
        street = rng.choice(streets)
        pieces = [
            ("Customer ", None), (name, "SDE_55"),
            (" lives at ", None), (street, "SDE_80"),
            (" and asked about the annual fee. ", None),
        ]
        docs.append(build_doc(pieces))
    for name in names[:4]:
        pieces = [
            ("Please have ", None), (name, "SDE_55"),
            (" call the fraud team about the dispute. ", None),
        ]
        docs.append(build_doc(pieces))
    return docs


# ------------------------------------------------------------- messy corpus

ZW = ["\u200b", "‍", "﻿"]
HOMO = {"a": "а", "e": "е", "o": "о", "c": "с", "1": "１", "2": "２", "3": "３"}


def corrupt(text: str, entities: list[dict]) -> dict:
    """Apply char-level corruption, remapping entity offsets exactly.

    Gold spans must cover exactly the corrupted entity characters: a
    zero-width char inserted just before/after an entity stays OUTSIDE its
    span, so ``start_map`` records each char's own new position and
    ``end_map`` the position just past it.
    """
    new_chars: list[str] = []
    start_map = [0] * len(text)
    end_map = [0] * len(text)
    for i, ch in enumerate(text):
        if ch != " " and rng.random() < 0.04:
            new_chars.append(rng.choice(ZW))
        start_map[i] = len(new_chars)
        if ch in HOMO and rng.random() < 0.25:
            new_chars.append(HOMO[ch])
        else:
            new_chars.append(ch)
        end_map[i] = len(new_chars)
    new_entities = [
        {
            "sde_id": e["sde_id"],
            "start": start_map[e["start"]],
            "end": end_map[e["end"] - 1],
        }
        for e in entities
    ]
    return {"text": "".join(new_chars), "entities": new_entities}


def messy_docs() -> list[dict]:
    docs = [corrupt(d["text"], d["entities"]) for d in structured_docs(50)]
    # hand-crafted obfuscations
    extras = [
        build_doc([("reach me: ", None), ("bob (at) corp (dot) io", "SDE_45"), (" thanks", None)]),
        build_doc([("ssn ", None), ("1 2 3 - 4 5 - 6 7 8 9", "SDE_11"), (" end", None)]),
        build_doc([("ssn ", None), ("l23-45-6789", "SDE_11"), (" on file", None)]),
        build_doc([("card ", None), ("3782 822463 10005", "SDE_01"), (" swiped", None)]),
    ]
    return docs + extras


# ------------------------------------------------------------- OCR corpus

# Digit -> canonical OCR letter lookalike (the aggressive map, reversed).
OCR_SUBST = {"0": "O", "1": "l", "2": "Z", "5": "S", "6": "G", "8": "B", "9": "q"}
#: Digits a scanner reads as *other digits*. Unlike the lookalike letters above,
#: nothing in the text marks these as damaged: `5589...` is a perfectly well
#: formed number that simply is not the one on the page. They are therefore
#: unrecoverable by construction -- the checksum that makes these recognizers
#: safe is exactly what rejects them -- and `corpus_ocr_digit.jsonl` exists to
#: measure where that boundary sits rather than to be driven to 1.000.
DIGIT_CONFUSION = {"3": "8", "8": "3", "5": "6", "6": "5", "1": "7", "7": "1"}
# Messy inter-group separators an OCR / transcript pipeline emits.
OCR_SEPS = ["!", "..", "\t", " ", "-"]


def ocr_corrupt(text: str, entities: list[dict], *, protect_edges: bool = True) -> dict:
    """Substitute OCR digit lookalikes and messy separators, exact offsets.

    With ``protect_edges`` the first and last character of every entity is kept
    a real digit, matching the recognizers' first/last-strict no-glue rule, so
    the corrupted entity stays detectable. That is a corpus that samples around
    the documented failure mode rather than through it, which is why
    ``corpus_ocr_hard.jsonl`` sets ``protect_edges=False`` and accepts the recall
    it actually gets. ``corpus_ocr.jsonl`` keeps the protection so its frozen
    gate stays comparable across releases.
    """
    protected: set[int] = set()
    in_entity: set[int] = set()
    for e in entities:
        if protect_edges:
            protected.add(e["start"])
            protected.add(e["end"] - 1)
        in_entity.update(range(e["start"], e["end"]))

    # Track a running CHARACTER position, not list length: emitted separators
    # can be multi-char (".."), so len(new_chars) would undercount.
    new_chars: list[str] = []
    start_map = [0] * len(text)
    end_map = [0] * len(text)
    pos = 0
    for i, ch in enumerate(text):
        start_map[i] = pos
        if i not in protected and ch in OCR_SUBST and rng.random() < 0.5:
            emit = OCR_SUBST[ch]
        elif i in in_entity and i not in protected and ch in " -" and rng.random() < 0.4:
            emit = rng.choice(OCR_SEPS)
        else:
            emit = ch
        new_chars.append(emit)
        pos += len(emit)
        end_map[i] = pos
    new_entities = [
        {
            "sde_id": e["sde_id"],
            "start": start_map[e["start"]],
            "end": end_map[e["end"] - 1],
        }
        for e in entities
    ]
    return {"text": "".join(new_chars), "entities": new_entities}


def digit_confuse(doc: dict, rate: float) -> dict:
    """Misread digits as other digits, leaving offsets and length untouched."""
    text = doc["text"]
    out = [
        DIGIT_CONFUSION[ch]
        if ch in DIGIT_CONFUSION and rng.random() < rate
        else ch
        for ch in text
    ]
    return {"text": "".join(out), "entities": doc["entities"]}


def ocr_digit_docs(n: int = 90, rate: float = 0.08) -> list[dict]:
    """OCR documents whose damage a checksum cannot see through."""
    return [digit_confuse(d, rate) for d in ocr_docs(n, protect_edges=True)]


def ocr_docs(n: int = 70, *, protect_edges: bool = True) -> list[dict]:
    """Context-wrapped docs for the OCR-aggressive entities, then corrupted."""
    makers = [
        (gen_amex, "SDE_01", ["Amex card ", "amex "]),
        (gen_visa, "SDE_03", ["Visa ", "card "]),
        (gen_mc, "SDE_03", ["Mastercard ", "card no "]),
        (gen_ssn, "SDE_11", ["SSN ", "social security number "]),
        (gen_routing, "SDE_02", ["routing number ", "ABA "]),
        (gen_ein, "SDE_81", ["EIN ", "employer identification number "]),
        (gen_phone, "SDE_82", ["phone ", "call "]),
    ]
    docs = []
    for _ in range(n):
        maker, sde, prefixes = makers[rng.randrange(len(makers))]
        clean = build_doc([
            (rng.choice(prefixes), None),
            (maker(), sde),
            (rng.choice([". ", " today. ", " on file. "]), None),
        ])
        docs.append(
            ocr_corrupt(clean["text"], clean["entities"], protect_edges=protect_edges)
        )
    return docs


def ocr_negative_docs() -> list[dict]:
    """OCR-shaped words that must NOT be mistaken for identifiers (0 findings).

    These join the structured negative set so the existing 0-FP precision gate
    guards them.
    """
    texts = [
        "the GLASSES on the shelf were dusty",
        "account for BOSSES only, no exceptions",
        "assess the success of the business unit",
        "1000S of dollars in projected savings",
        "SKU 8ZZ463 restocked this morning",
        "routing the SGZB shipment to the depot",
        "the ZZBS module failed its self-test",
        "GOOSE and MOOSE grazed by the lake",
    ]
    return [{"text": t, "entities": []} for t in texts]


# ============================================================== v2 corpora
#
# Everything below is generated after the legacy four and after ``rng`` is
# reseeded, so it can be extended freely.


def doc_from(template: str, *values: tuple[str, str]) -> dict:
    """Build a doc from a ``{v}``-slotted template; offsets by construction.

    The template is split, never searched, so a value that also occurs in the
    surrounding prose cannot silently steal its own gold span.
    """
    parts = template.split("{v}")
    if len(parts) != len(values) + 1:
        raise ValueError(f"{len(values)} values for {len(parts) - 1} slots: {template!r}")
    pieces: list[tuple[str, str | None]] = []
    for part, (value, sde) in zip(parts, values):
        pieces.append((part, None))
        pieces.append((value, sde))
    pieces.append((parts[-1], None))
    return build_doc(pieces)


# ------------------------------------------------------- v2 value factories

_DL_ALPHA = "ABCDFGHJKLMNPRSTVWXY"


def gen_dl() -> str:
    style = rng.choice(["alpha7", "alpha2_6", "bare"])
    if style == "alpha7":
        return rng.choice(_DL_ALPHA) + f"{rng.randint(0, 9999999):07d}"
    if style == "alpha2_6":
        pair = "".join(rng.choice(_DL_ALPHA) for _ in range(2))
        return pair + f"{rng.randint(0, 999999):06d}"
    width = rng.randint(7, 9)
    return rng.choice("123456789") + "".join(
        rng.choice("0123456789") for _ in range(width - 1)
    )


def gen_passport() -> str:
    if rng.random() < 0.5:
        return f"{rng.randint(100000000, 599999999)}"
    return rng.choice(_DL_ALPHA) + f"{rng.randint(10000000, 99999999)}"


def gen_green_card() -> str:
    if rng.random() < 0.5:
        office = rng.choice(["SRC", "MSC", "EAC", "WAC", "LIN", "IOE"])
        return office + f"{rng.randint(1000000000, 9999999999)}"
    return "A" + f"{rng.randint(100000000, 999999999)}"


def gen_national_id() -> str:
    return rng.choice(["NID", "GID", "IDC", "USN"]) + f"-{rng.randint(1000000, 9999999)}"


def gen_password() -> str:
    return rng.choice([
        "Tr0ub4dor&3", "Ph0enix!Summer26", "gr33n-Lantern-77", "Qw3rty$Falcon",
        "m1dnight_Harbor!", "Zephyr-Quill-42", "Copper#Kettle9", "b1ueRidge*Trail",
    ])


def gen_pin() -> str:
    return rng.choice([f"{rng.randint(1000, 9999)}", f"{rng.randint(100000, 999999)}"])


def gen_track1() -> str:
    pan = rng.choice([gen_amex, gen_visa, gen_mc])()
    name = rng.choice(["SMITH/JOHN", "GONZALEZ/MARIA", "CHEN/WEI", "OKAFOR/DAVID"])
    return f"%B{pan}^{name}^{rng.randint(26, 30)}{rng.randint(1, 12):02d}101{rng.randint(100000000000, 999999999999)}?"


def gen_track2() -> str:
    pan = rng.choice([gen_amex, gen_visa, gen_mc])()
    return f";{pan}={rng.randint(26, 30)}{rng.randint(1, 12):02d}101{rng.randint(1000000000, 9999999999)}?"


def gen_session_id() -> str:
    return "".join(rng.choice("abcdef0123456789") for _ in range(rng.choice([20, 24, 32])))


def gen_expiry() -> str:
    m, y = rng.randint(1, 12), rng.randint(26, 32)
    return rng.choice([f"{m:02d}/{y:02d}", f"{m:02d}/20{y:02d}", f"{m:02d}-{y:02d}"])


def gen_cvv() -> str:
    return rng.choice([f"{rng.randint(100, 999)}", f"{rng.randint(1000, 9999)}"])


def gen_employee_id() -> str:
    if rng.random() < 0.5:
        return rng.choice(["E", "C", "AX", "AE"]) + f"{rng.randint(100000, 9999999)}"
    return f"{rng.randint(1000000, 99999999)}"


def gen_mr_number() -> str:
    width = rng.choice([10, 12, 14])
    return rng.choice("123456789") + "".join(
        rng.choice("0123456789") for _ in range(width - 1)
    )


def gen_ff_number() -> str:
    prefix = rng.choice(["AA", "DL", "UA", "BA", "MP", ""])
    return prefix + "".join(rng.choice("0123456789") for _ in range(rng.randint(6, 9)))


def gen_bank_account() -> str:
    width = rng.randint(8, 12)
    return "".join(rng.choice("0123456789") for _ in range(width))


def gen_street() -> str:
    num = rng.randint(12, 9840)
    name = rng.choice([
        "Evergreen", "Baker", "Market", "Water", "Elm", "Camelback", "Sycamore",
        "Bayard", "Kirkwood", "Larchmont", "Hollis", "Pinecrest",
    ])
    suffix = rng.choice(["Street", "Avenue", "Road", "Terrace", "Boulevard", "Lane", "Drive"])
    unit = rng.choice(["", "", "", " Apt 4B", " Suite 300", " Unit 12"])
    return f"{num} {name} {suffix}{unit}"


def gen_city_state_zip() -> str:
    city, state = rng.choice([
        ("Phoenix", "AZ"), ("Salt Lake City", "UT"), ("Fort Worth", "TX"),
        ("New Rochelle", "NY"), ("Coral Gables", "FL"), ("Ann Arbor", "MI"),
    ])
    return f"{city}, {state} {rng.randint(10000, 99999)}"


def gen_itin() -> str:
    group = rng.choice(list(range(70, 89)) + list(range(90, 93)) + list(range(94, 100)))
    return f"9{rng.randint(0, 99):02d}-{group:02d}-{rng.randint(1, 9999):04d}"


def gen_merchant_id() -> str:
    return rng.choice(["MID", "MRC", "ACQ"]) + f"-{rng.randint(10000000, 99999999)}"


def gen_ref_token() -> str:
    body = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789") for _ in range(rng.randint(10, 16)))
    return body


def gen_ipv6() -> str:
    return ":".join(f"{rng.randint(0, 65535):04x}" for _ in range(8))


def gen_dob_textual() -> str:
    month = rng.choice(["January", "March", "April", "June", "September", "November"])
    return f"{month} {rng.randint(1, 28)}, {rng.randint(1940, 2005)}"


def gen_ssn_last4() -> str:
    return f"{rng.randint(1, 9999):04d}"


def gen_pan_last4() -> str:
    return f"{rng.randint(1000, 9999)}"


def gen_security_answer() -> str:
    return rng.choice([
        "Fenway Park", "Rosewood Elementary", "a blue Corolla", "Bandit",
        "Kirkwood Avenue", "Mrs Halloran", "Bakersfield", "my grandmother's farm",
    ])


def gen_security_question() -> str:
    return rng.choice([
        "What was the name of your first pet",
        "Which street did you grow up on",
        "What was your first car",
        "Who was your favorite teacher",
        "In which city were you born",
        "What was the name of your first school",
    ])


#: IBANs and MAC addresses are drawn from fixed lists rather than generated,
#: and the lists are cycled rather than sampled, so **neither factory consumes
#: the shared RNG**. That is deliberate and load-bearing: every v2 corpus after
#: the coverage one draws from the same seeded stream, so a factory that took a
#: single random number here would rewrite `tabular`, `negatives`, `ocr_hard`,
#: `ml_coverage`, `multiwindow` and `ocr_digit` as a side effect, and the diff
#: would look like a detector regression.
#:
#: An IBAN's check digits are a function of the rest of it, so generating one
#: means implementing MOD-97 twice — once here and once in the validator — and
#: a corpus that shares its generator's bug with the detector measures nothing.
#: Published registry examples are used instead.
_IBAN_VALUES = (
    "GB82WEST12345698765432", "DE89370400440532013000", "NL91ABNA0417164300",
    "CH9300762011623852957", "FR1420041010050500013M02606",
    "TR330006100519786457841326", "ES9121000418450200051332",
    "BE68539007547034", "IT60X0542811101000000123456", "PL61109010140000071219812874",
    "NO9386011117947", "SE4550000000058398257466", "PT50000201231234567890154",
    "IE29AIBK93115212345678", "AT611904300234573201", "DK5000400440116243",
)

#: The `US..` values are the shape a real call transcript actually carries.
#: None can pass MOD-97 (the US issues no IBANs), so these are the gold data
#: for the context-gated shape arm rather than the checksum arm.
_IBAN_SHAPE_VALUES = (
    "US33CHEM00000012345678", "US89BARC20000098765432", "US55BOFA30000023456789",
    "US77PNCB40000087654321", "US66FITB90000087654329",
)

_MAC_VALUES = (
    "00:1A:2B:3C:4D:5E", "00:05:9A:3C:7B:00", "AA:BB:CC:DD:EE:01",
    "8C:85:90:11:22:33", "3C:22:FB:8A:11:04", "F0:18:98:2C:6D:41",
    "00-1A-2B-3C-4D-5E", "D4-6D-6D-9A-1B-77", "B8-27-EB-4F-2A-90",
    "001A.2B3C.4D5E", "0050.56C0.0008", "A4B1.C2D3.E4F5",
)


def _cycler(values: tuple[str, ...]) -> Callable[[], str]:
    """A zero-RNG factory that walks ``values`` in order, forever."""
    state = {"i": 0}

    def take() -> str:
        value = values[state["i"] % len(values)]
        state["i"] += 1
        return value

    return take


#: Policy numbers carry a letter and a digit -- see the recognizer for why the
#: all-digit form is out of scope. Fixed and cycled for the same RNG reason as
#: the two lists above.
_POLICY_VALUES = (
    "INS-POL-881920-A", "POL-2026-4471", "WPH00477120", "HLTH-88192-B",
    "GRP-4471-00219", "AET-77213904", "CIG-2026-88192-C", "UHC0044719",
    "POL-88192-04-B", "BCBS-4471902",
)

#: The `DL-` prefixed licence form, with and without a state suffix. The
#: hyphen is always present -- see the recognizer for why `DL66778899` is a
#: Delta frequent-flyer number and not a licence. Fixed and cycled for the same
#: RNG reason as the lists above.
_PREFIXED_DL_VALUES = (
    "DL-83920194-OR", "DL-56473829-WA", "DL-90817263-TX", "DL-21436587-FL",
    "DL-97531864-AZ", "DL-44556677-NY", "DL-83920194", "DL-66778899",
    "DL-11223344-CA", "DL-55667788-IL",
)

gen_iban = _cycler(_IBAN_VALUES)
gen_iban_shape = _cycler(_IBAN_SHAPE_VALUES)
gen_mac = _cycler(_MAC_VALUES)
gen_policy = _cycler(_POLICY_VALUES)
gen_prefixed_dl = _cycler(_PREFIXED_DL_VALUES)


# ------------------------------------------------------- coverage corpus
#
# One entry per detector arm, not per SDE: SDE_02 has a routing arm and an
# account arm with different context words, and a corpus that only sampled one
# of them would report the SDE as covered while half of it stayed untested.

CoverageSpec = tuple[str, Callable[[], str], list[str]]

_COVERAGE_SPEC: list[CoverageSpec] = [
    ("SDE_01", gen_amex, [
        "Balance transferred to Amex card {v} at the member's request.",
        "{v} is the American Express account the caller quoted on the recording.",
        "Card number: {v}. Statement mailed to the address on file.",
        "We reissued the plastic; the old amex number was {v}, now closed.",
        "Charge posted to card {v} — merchant credit still pending.",
        "Per the dispute form the card number is {v}, opened in 2019.",
    ]),
    ("SDE_01", gen_pan_last4, [
        "Member quoted the Amex ending in {v} on the recorded line.",
        "Refund goes back to the card ending in {v}.",
        "American Express ending in {v} was the card used at the hotel.",
    ]),
    ("SDE_03", gen_visa, [
        "Payment made with Visa {v}; the cycle closed current.",
        "The backup card on file is {v} and it has not been used.",
        "{v} was the card the merchant captured at the terminal.",
        "Card no {v} declined twice before the third attempt cleared.",
        "Alternate payment card: {v}. Member asked us to keep it on file.",
        "Chargeback opened against Visa card {v} for the June charge.",
    ]),
    ("SDE_03", gen_mc, [
        "Mastercard {v} was added as the autopay funding source.",
        "Refund routed to card {v} within five business days.",
        "The member's other card, {v}, is issued by a partner bank.",
        "Card {v} is the one the fraud alert fired on.",
    ]),
    ("SDE_03", gen_pan_last4, [
        "Visa ending in {v} covered the balance transfer.",
        "Mastercard ending in {v} is the funding account of record.",
    ]),
    ("SDE_02", gen_routing, [
        "Wire instructions list routing number {v} for the receiving bank.",
        "ABA {v} was keyed by the branch and then corrected.",
        "The ACH debit will use routing {v} on the first of the month.",
        "{v} is the transit number printed on the voided check.",
        "Bank routing number {v}; account details follow on the next line.",
        "Set up the wire with rtn {v} and confirm by phone before release.",
    ]),
    ("SDE_02", gen_bank_account, [
        "Please debit checking account {v} for the scheduled payment.",
        "Savings account {v} is where the refund should land.",
        "The deposit account number is {v}, per the enrollment form.",
        "acct no {v} was closed by the bank last quarter.",
        "Bank account {v} shows a returned item from Tuesday.",
        "Account number {v} appears on the direct debit mandate.",
    ]),
    ("SDE_04", gen_security_answer, [
        "Security answer: {v}. Identity confirmed on the call.",
        "The challenge answer is {v}; the agent verified it against the profile.",
        "Secret answer was {v}, matching what we hold on file.",
        "Security answer = {v}. Case closed with no further action.",
    ]),
    ("SDE_04", gen_security_question, [
        "Security question: {v}?",
        "Challenge question: {v}?",
        "The secret question on the profile is: {v}?",
    ]),
    ("SDE_05", gen_dl, [
        "Driver's license {v} was presented as identification at the branch.",
        "DL number {v} is on file and expires next spring.",
        "license no {v} matched the name on the account.",
        "The operator license {v} was scanned into the imaging system.",
        "drivers license {v}, issued in Texas, verified by the agent.",
        "We hold a copy of driver license {v} in the KYC folder.",
    ]),
    ("SDE_06", gen_green_card, [
        "Green card number {v} was recorded during onboarding.",
        "USCIS number {v} matched the document image.",
        "alien registration {v} captured for the customer file.",
        "Permanent resident card {v} was presented at account opening.",
        "a-number {v} noted by the compliance reviewer.",
        "resident card {v} expires in 2029.",
    ]),
    ("SDE_07", gen_national_id, [
        "National ID {v} was captured at onboarding.",
        "The identity card number is {v}, per the scanned document.",
        "government id {v} is on file for the beneficial owner.",
        "national identification {v} recorded by the branch.",
        "state id number {v} matched the address on file.",
        "Member provided national id {v} for verification.",
    ]),
    ("SDE_08", gen_passport, [
        "Passport number {v} expires in 2031.",
        "passport {v} was used to open the account overseas.",
        "The passport no is {v}; a copy sits in the imaging folder.",
        "Travel documents show passport {v} issued in Chicago.",
        "passport # {v} recorded at the branch counter.",
        "We verified passport number {v} against the document image.",
    ]),
    ("SDE_09", gen_password, [
        "Temporary password: {v} — must be changed at first login.",
        "passcode = {v}, valid for twenty-four hours.",
        "The member's password is {v} after the reset we ran together.",
        "passphrase is {v} for the encrypted archive.",
    ]),
    ("SDE_09", gen_pin, [
        "The PIN is {v} for the replacement card.",
        "pin code: {v} was mailed separately.",
        "Member set the pin to a new value; pin is {v} on the file copy.",
    ]),
    ("SDE_10", gen_geo, [
        "Device reported at coordinates {v} when the charge posted.",
        "gps {v} — the merchant terminal's registered location.",
        "Last known location {v} came from the mobile app session.",
        "latitude/longitude {v} recorded by the fraud tool.",
        "The pin dropped at {v}, two blocks from the branch.",
        "coords {v} were attached to the dispute packet.",
    ]),
    ("SDE_11", gen_ssn, [
        "SSN {v} verified against the credit file.",
        "The social security number on the application is {v}.",
        "soc sec {v} was misheard on the first attempt.",
        "{v} is the SSN the member read back to the agent.",
        "ssn: {v}",
        "Taxpayer id {v} was supplied with the W-9.",
    ]),
    ("SDE_11", gen_ssn_last4, [
        "Member confirmed the SSN ending in {v} before we proceeded.",
        "social security number last four {v} matched the file.",
    ]),
    ("SDE_12", gen_track1, [
        "Log line captured raw track data: {v}",
        "The terminal dumped {v} into the debug file.",
        "{v} was pasted into the ticket by mistake.",
    ]),
    ("SDE_12", gen_track2, [
        "Track 2 payload {v} was found in the merchant log.",
        "Do not store this: {v}",
        "Support attached {v} to the case notes before we caught it.",
    ]),
    ("SDE_23", gen_session_id, [
        "Session id {v} appears in the access log for that timestamp.",
        "The device id is {v}, per the mobile SDK payload.",
        "cookie {v} was set at the start of the journey.",
        "advertising id {v} tied the two sessions together.",
        "client id {v} appears on every request in the trace.",
        "visitor id {v} was recorded by the analytics tag.",
    ]),
    ("SDE_35", gen_expiry, [
        "Card exp {v} — the member asked for an early reissue.",
        "Expiration date {v} is printed on the plastic.",
        "valid thru {v}, per the image on file.",
        "The card expires {v} and renews automatically.",
        "exp date: {v}",
        "good thru {v} according to the terminal receipt.",
    ]),
    ("SDE_36", gen_cvv, [
        "CVV {v} was read back and matched.",
        "security code {v} entered at the terminal.",
        "The card verification value is {v}.",
        "cvc {v} failed on the second attempt.",
        "verification code {v} supplied by the member.",
        "cid {v} on the front of the Amex plastic.",
    ]),
    ("SDE_40", gen_dob, [
        "DOB {v} matched the identity check.",
        "date of birth {v} was corrected on the profile.",
        "The member was born on {v} and qualifies for the senior rate.",
        "birth date: {v}",
    ]),
    ("SDE_40", gen_dob_textual, [
        "Date of birth {v} per the passport image.",
        "born {v}, per the application.",
    ]),
    ("SDE_45", gen_email, [
        "Statements go to {v} from next cycle.",
        "email {v} bounced twice this week.",
        "Please contact {v} for the supporting documents.",
        "The member asked us to write to {v} instead.",
        "e-mail on file: {v}",
        "{v} is the address the confirmation was sent to.",
    ]),
    ("SDE_48", gen_employee_id, [
        "Employee id {v} handled the escalation.",
        "badge number {v} was scanned at the door.",
        "colleague id {v} appears on the audit trail.",
        "The employee number is {v}, per the HR record.",
        "personnel number {v} was corrected last month.",
        "emp id {v} approved the credit.",
    ]),
    ("SDE_57", gen_ip, [
        "The session came from IP {v} at 09:14 local time.",
        "server {v} handled the request.",
        "Member logged in from {v} on an unrecognized device.",
        "host {v} is inside the corporate subnet.",
        "ip address {v} was blocked after the third failure.",
        "gateway {v} shows in the firewall log.",
    ]),
    ("SDE_57", gen_ipv6, [
        "ipv6 {v} appears in the access log.",
        "The host address is {v} on the new stack.",
    ]),
    ("SDE_62", gen_mr_number, [
        "Membership Rewards account {v} holds 42,000 points.",
        "The MR number is {v}; points were transferred yesterday.",
        "rewards account {v} was linked to the new card.",
        "membership rewards {v} showed a pending adjustment.",
        "mr account {v} is enrolled in the travel program.",
        "rewards number {v} is printed on the statement insert.",
    ]),
    ("SDE_68", gen_ff_number, [
        "Frequent flyer number {v} was added to the booking.",
        "loyalty number {v} earns double points this quarter.",
        "SkyMiles {v} is linked to the card.",
        "AAdvantage {v} appears on the reservation.",
        "Bonvoy {v} was credited with the stay.",
        "membership number {v} for the hotel program.",
    ]),
    ("SDE_80", gen_street, [
        "Mailing address {v} per the change-of-address form.",
        "The member lives at {v} and asked for paperless billing.",
        "Ship to {v}; signature required on delivery.",
        "Statements go to {v} starting next cycle.",
        "Residence: {v}",
        "We updated the address to {v} during the call.",
    ]),
    ("SDE_80", gen_city_state_zip, [
        "The billing address ends {v} on the current file.",
        "Card was mailed to {v} last Thursday.",
    ]),
    ("SDE_81", gen_ein, [
        "EIN {v} is on the merchant's W-9.",
        "employer identification number {v} for the LLC.",
        "The tax id is {v}, filed with the application.",
        "fein {v} on the vendor record.",
    ]),
    ("SDE_81", gen_itin, [
        "ITIN {v} was supplied by the applicant.",
        "individual taxpayer id {v} matched the return.",
    ]),
    ("SDE_82", gen_phone, [
        "Call the member back on {v} after 3pm.",
        "cell {v} is the best number for the follow-up.",
        "fax the form to {v} before close of business.",
        "{v} rang out twice this morning.",
        "phone: {v}",
        "The member asked us to text {v} instead of calling.",
    ]),
    ("SDE_84", gen_guid, [
        "Trace id {v} covers the failed authorization.",
        "The request carried {v} end to end.",
        "transaction id {v} appears in the settlement file.",
        "Correlation {v} links the two log lines.",
    ]),
    ("SDE_84", gen_merchant_id, [
        "merchant id {v} maps to the same acquirer.",
        "The merchant number is {v} on the settlement report.",
    ]),
    ("SDE_84", gen_ref_token, [
        "reference number {v} was quoted by the merchant.",
        "PAR {v} links the tokens to one account.",
        "payment token {v} was reused across both attempts.",
    ]),
    # Appended, not filed beside the other SDE_02 arms, so the docs above keep
    # their positions and the corpus diff for this change is purely additive.
    ("SDE_02", gen_iban, [
        "Settlement wired to IBAN {v} on the value date.",
        "The member's IBAN {v} was confirmed by the branch.",
        "Payout account {v} is registered to the same holder.",
        "Refund returned to {v} after the chargeback closed.",
        "IBAN {v} appears on the mandate form.",
        "Beneficiary iban is {v} per the remittance advice.",
    ]),
    ("SDE_02", gen_iban_shape, [
        "The caller read the IBAN {v} from the checkbook.",
        "Bank of America IBAN is {v} for the ACH leg.",
        "international IBAN number on my checkbook is {v}.",
    ]),
    ("SDE_23", gen_mac, [
        "Device MAC address {v} was registered to the account.",
        "The adapter reported {v} during the session.",
        "Hardware address {v} appears in the access log.",
        "Windows reported the physical address {v} on the laptop.",
        "The switch port learned {v} from the uplink.",
        "Wireless bssid {v} recorded at the branch.",
    ]),
    ("SDE_56", gen_policy, [
        "The member's policy number {v} was quoted on the benefits call.",
        "insurance policy {v} covers the trip cancellation.",
        "policy no {v} was confirmed by the carrier.",
        "Certificate number {v} appears on the enrollment form.",
        "The insurer listed policy id {v} against the claim.",
        "policyholder record shows {v} as the active coverage.",
    ]),
    ("SDE_05", gen_prefixed_dl, [
        # No context word in four of the six: the `DL-` prefix is the evidence.
        "He read out {v} and then confirmed the address.",
        "Driver's license number {v} is also logged on the account.",
        "The agent noted {v} against the verification step.",
        "{v} was quoted back to the caller for confirmation.",
        "License on file reads {v} and expires next spring.",
        "Identification supplied was {v} at the branch counter.",
    ]),
]


def coverage_docs(passes: int = 3) -> list[dict]:
    """Gold positives for every pattern-detectable SDE, in realistic prose."""
    docs: list[dict] = []
    for sde, make, templates in _COVERAGE_SPEC:
        for i in range(len(templates) * passes):
            docs.append(doc_from(templates[i % len(templates)], (make(), sde)))
    return docs


_MIXED_TEMPLATES: list[tuple[str, list[tuple[Callable[[], str], str]]]] = [
    ("Verified SSN {v} for the member reachable on {v}.",
     [(gen_ssn, "SDE_11"), (gen_phone, "SDE_82")]),
    ("Card {v} (exp {v}) was used at the merchant.",
     [(gen_visa, "SDE_03"), (gen_expiry, "SDE_35")]),
    ("Wire to routing number {v}, checking account {v}, same day.",
     [(gen_routing, "SDE_02"), (gen_bank_account, "SDE_02")]),
    ("Statements go to {v}; the phone on file is {v}.",
     [(gen_email, "SDE_45"), (gen_phone, "SDE_82")]),
    ("Amex card {v}, cvv {v}, exp {v} — read back over the phone.",
     [(gen_amex, "SDE_01"), (gen_cvv, "SDE_36"), (gen_expiry, "SDE_35")]),
    ("EIN {v} and the merchant id {v} are both on the vendor record.",
     [(gen_ein, "SDE_81"), (gen_merchant_id, "SDE_84")]),
    ("Mailing address {v}; DOB {v} confirmed at the same time.",
     [(gen_street, "SDE_80"), (gen_dob, "SDE_40")]),
    ("Employee id {v} logged in from {v} to reopen the case.",
     [(gen_employee_id, "SDE_48"), (gen_ip, "SDE_57")]),
    ("Passport number {v} and driver's license {v} were both imaged.",
     [(gen_passport, "SDE_08"), (gen_dl, "SDE_05")]),
    ("Membership rewards {v} was merged into frequent flyer number {v}.",
     [(gen_mr_number, "SDE_62"), (gen_ff_number, "SDE_68")]),
]


def mixed_docs(passes: int = 4) -> list[dict]:
    """Several SDEs in one sentence — where context words interfere."""
    docs = []
    for _ in range(passes):
        for template, makers in _MIXED_TEMPLATES:
            docs.append(doc_from(template, *[(make(), sde) for make, sde in makers]))
    return docs


# --------------------------------------------- spoken credentials (zero RNG)
#
# A credential read aloud does not follow its connector immediately: the caller
# hesitates, and the transcript keeps the hesitation. Every template here is a
# fixed string paired with a fixed value, so this factory draws **no** random
# numbers -- it can be appended to any corpus without moving the shared seed
# stream, and therefore without moving a single number the frozen four carry.

_SPOKEN_CREDENTIALS: list[tuple[str, str]] = [
    (('The temporary passcode is... let me see... it\'s "{v}". '
      "Capital T, r, zero, p, one."), "Tr0p1cal#2026!"),
    (("[00:02:49] CALLER: Yep, just came through. The temporary passcode is...\n"
      'let me see... it\'s "{v}". Capital T, r, zero.'), "Tr0p1cal#2026!"),
    ('password is... "{v}"', "Copper#Kettle9"),
    ('passcode is, uh, "{v}" and it expires tonight.', "Tr0ub4dor&3"),
    ('The password is -- hold on -- "{v}" is what the reset mailed.',
     "m1dnight_Harbor!"),
    ('passphrase is... um... it\'s "{v}" for the encrypted archive.',
     "correct-horse-battery"),
    ('the passcode was reset to... hang on... "{v}" this morning.',
     "Zephyr-Quill-42"),
    ('password is… sorry … "{v}", read back twice.', "gr33n-Lantern-77"),
    ('pwd is, one sec, "{v}" per the ticket.', "Ph0enix!Summer26"),
    ('passcode is... that\'s "{v}" on the replacement profile.',
     "P@ssw0rd_May2026!"),
    ('password is...\n"{v}" was the wrapped line in the transcript.',
     "Qw3rty$Falcon"),
    ('The passcode is... wait... "{v}" — he spelled it out after.',
     "b1ueRidge*Trail"),
    # A PIN is read aloud the same way, and the same guard applies to it.
    ('Your PIN is... let me see... it\'s "{v}" for the replacement card.', "4920"),
    ('The PIN was reset to... hold on... "{v}" this morning.', "8830"),
    ('pin number is, uh, "{v}" on the file copy.', "12 34 56"),
    ('The PIN is… sorry … "{v}" and it was mailed separately.', "442282"),
]


def spoken_credential_docs() -> list[dict]:
    """Gold SDE_09 values sitting behind a spoken hesitation."""
    return [doc_from(t, (v, "SDE_09")) for t, v in _SPOKEN_CREDENTIALS]


# ------------------------------------------ spoken identifiers (zero RNG)
#
# The same hesitation, one layer down. SDE_09 reads its keyword *inside* the
# match; every element below is found by a `context_required` recognizer, which
# reads its label through a character window instead -- and a caller who stalls
# pushes the value out of that window. The first entry is the transcript that
# leaked: `And my Social Security is... hang on, let me grab my wallet... okay,
# it's 000-12-3401.` was in the clear while `My Social Security is 000-12-3401`
# was redacted.
#
# One document per context-required recognizer, so the corpus measures the
# distance rule across the whole blast radius rather than on the one element
# that reported it. Values are the corpora's own -- each is a shape that arm
# already fires on adjacent to its label. Fixed strings paired with fixed
# values, so this factory draws **no** random numbers.

_SPOKEN_IDENTIFIERS: list[tuple[str, str, str]] = [
    ("SDE_11", "000-12-3401",
     "And my Social Security is... hang on, let me grab my wallet... okay, "
     "it's {v}."),
    ("SDE_11", "000-12-3403",
     "CALLER: the ssn is... hold on... one second... let me see... it's {v}, "
     "read back twice."),
    ("SDE_81", "900-12-3404",
     "My itin is... um... hold on... one moment... it's {v} on the return."),
    ("SDE_02", "021000022",
     "The routing number is... hang on... let me grab my statement... it's "
     "{v} for the wire."),
    ("SDE_02", "65556727487",
     "Account number is... uh... hold on... one second... that is {v} on the "
     "statement."),
    ("SDE_02", "US33CHEM00000012345678",
     "Iban is... hold on... one second... let me check... it's {v} for the "
     "transfer."),
    ("SDE_01", "3787-000000-00010",
     "The card number is... hang on, let me get my wallet... okay, it's {v}."),
    ("SDE_03", "4000-1234-5678-9010",
     "Card number... um... hold on... one moment... it's {v} on the file."),
    ("SDE_36", "5300",
     "The cvv is... uh... hold on... let me grab my card... it's {v}."),
    ("SDE_05", "D1447190",
     "Driver's license is... hang on... let me find my wallet... it's {v}."),
    ("SDE_08", "487440021",
     "Passport is... hold on... one second... let me see... it's {v} on the "
     "booking."),
    ("SDE_06", "LIN8067668975",
     "Green card is... um... hold on... let me get my folder... it's {v}."),
    ("SDE_07", "NID-44719021",
     "National id is... hold on... one moment... let me see... it's {v}."),
    ("SDE_40", "06/18/1956",
     "My dob is... uh... hang on... let me look... it's {v}, same as the form."),
    ("SDE_56", "AB736885",
     "The policy number is... hold on... one second... let me see... it's "
     "{v} on the card."),
    ("SDE_48", "E4471902",
     "Employee id is... um... hold on... one moment... it's {v} on the badge."),
    ("SDE_62", "021000022",
     "Membership rewards is... hang on... let me grab my statement... it's "
     "{v} even."),
    ("SDE_68", "AA4471902",
     "Frequent flyer is... hold on... one second... let me see... it's {v}."),
    ("SDE_83", "XR7QP2",
     "Record locator is... uh... hold on... let me get my paperwork... it's "
     "{v}."),
    ("SDE_84", "MID-4471902",
     "Merchant id is... um... hold on... one moment... it's {v} on the "
     "receipt."),
    ("SDE_23", "a4f9c2e8b7d10356",
     "Session id is... hold on... one second... let me see... it's {v} in "
     "the log."),
]


def spoken_identifier_docs() -> list[dict]:
    """Gold identifiers whose label is a hesitation away from the value."""
    return [doc_from(t, (v, sde)) for sde, v, t in _SPOKEN_IDENTIFIERS]


# ------------------------------------------------ dictated readbacks (zero RNG)
#
# A value masked and then read back in words, which is the third restatement
# form and the only one no corpus document contained. Until now the evidence for
# `readback.py` lived entirely in `tests/adversarial/`, which meant a regression
# in it could not move a single corpus number -- the pass was invisible to every
# gate that runs over these files.
#
# **Both spans are gold**, the printed value and the spoken one, because both
# have to be redacted. That is what makes these documents measure the pass: lose
# the readback and `corpus_coverage` loses recall; claim one character too many
# and it loses precision.
#
# Fixed strings paired with fixed values, so this factory draws **no** random
# numbers and every corpus written after `corpus_coverage` is byte-identical.

_READBACKS: list[tuple[str, str, str, str]] = [
    # The transcript defect: multipliers and multi-digit number words, and
    # hyphens the speaker never says.
    ("SDE_11", "000-12-3401", "triple zero, twelve, thirty-four, zero one",
     "My Social Security is {v}. So, {v}."),
    # The other one: a multiplier over a two-word symbol name, and a month read
    # as its own letters.
    ("SDE_09", "Pa$$w0rd_May2026!",
     "capital P, lowercase a, double dollar sign, w, zero, r, d, underscore, "
     "May, 2026, exclamation mark",
     'The temporary password is "{v}". That\'s {v}.'),
    # The same credential the coverage corpus already carries, dictated in the
    # words that actually name its characters.
    ("SDE_09", "P@ssw0rd_May2026!",
     "capital P, at sign, double s, w, zero, r, d, underscore, May, 2026, "
     "exclamation mark",
     'Replacement passcode is "{v}" -- that is {v}, all one string.'),
    # A card number in groups, which is how one is read back over the phone.
    ("SDE_01", "3787-000000-00010",
     "three seven eight seven, triple zero, triple zero, double zero, oh one "
     "zero",
     "The card number is {v}. Let me repeat that: {v}."),
    # A routing number in tens and teens.
    ("SDE_02", "021000022",
     "zero, twenty-one, triple zero, zero, double two",
     "Routing number {v} for the wire, read back as {v}."),
    # A name spelled with spaces, reached only because the value's own space
    # need not be spoken.
    ("SDE_64", "Highsmith", "h i g h s m i t h",
     "Her maiden name was {v}. She spells it {v}."),
]


def readback_docs() -> list[dict]:
    """Gold value + gold readback, for the pass no corpus measured."""
    return [
        doc_from(template, (value, sde), (spoken, sde))
        for sde, value, spoken, template in _READBACKS
    ]


# ------------------------------------------------------- tabular / key-value

_ACCT_KEYS = ["account_number", "accountNumber", "ACCOUNT-NUMBER", "acct.no",
              "Account Number", "acctNo", "account.number"]
_ROUTE_KEYS = ["routing_number", "routingNumber", "ROUTING-NUMBER", "rtn",
               "Routing Number", "routing.number"]
_SSN_KEYS = ["ssn", "SSN", "social_security_number", "socialSecurityNumber", "ss_num"]
_EMAIL_KEYS = ["email", "email_address", "emailAddress", "E-MAIL", "contact_email"]
_PHONE_KEYS = ["phone", "phone_number", "phoneNumber", "PHONE-NUMBER", "mobile_number"]
_CARD_KEYS = ["card_number", "cardNumber", "CARD-NUMBER", "pan", "primary_account_number"]

_TABULAR_COLUMNS: list[tuple[list[str], Callable[[], str], str]] = [
    (_ACCT_KEYS, gen_bank_account, "SDE_02"),
    (_ROUTE_KEYS, gen_routing, "SDE_02"),
    (_SSN_KEYS, gen_ssn, "SDE_11"),
    (_EMAIL_KEYS, gen_email, "SDE_45"),
    (_PHONE_KEYS, gen_phone, "SDE_82"),
    (_CARD_KEYS, gen_visa, "SDE_03"),
]


def _csv_doc(rows: int) -> dict:
    cols = rng.sample(_TABULAR_COLUMNS, k=rng.randint(2, 4))
    headers = ["record_id"] + [rng.choice(keys) for keys, _, _ in cols]
    pieces: list[tuple[str, str | None]] = [(",".join(headers) + "\n", None)]
    for r in range(rows):
        pieces.append((f"{80000 + r * 7},", None))
        for i, (_, make, sde) in enumerate(cols):
            pieces.append((make(), sde))
            pieces.append(("," if i < len(cols) - 1 else "\n", None))
    return build_doc(pieces)


def _json_doc() -> dict:
    cols = rng.sample(_TABULAR_COLUMNS, k=rng.randint(2, 4))
    pieces: list[tuple[str, str | None]] = [('{"recordId": 88213', None)]
    for keys, make, sde in cols:
        pieces.append((f', "{rng.choice(keys)}": "', None))
        pieces.append((make(), sde))
        pieces.append(('"', None))
    pieces.append(("}", None))
    return build_doc(pieces)


def _json_nested_doc() -> dict:
    keys, make, sde = rng.choice(_TABULAR_COLUMNS)
    keys2, make2, sde2 = rng.choice(_TABULAR_COLUMNS)
    pieces: list[tuple[str, str | None]] = [
        ("{\n  \"cardholder\": {\n    \"" + rng.choice(keys) + "\": \"", None),
        (make(), sde),
        ("\",\n    \"" + rng.choice(keys2) + "\": \"", None),
        (make2(), sde2),
        ("\"\n  }\n}", None),
    ]
    return build_doc(pieces)


def _fixed_width_doc(rows: int) -> dict:
    keys, make, sde = rng.choice(_TABULAR_COLUMNS)
    header = f"{rng.choice(keys):<22}BALANCE\n"
    pieces: list[tuple[str, str | None]] = [(header, None)]
    for _ in range(rows):
        value = make()
        pieces.append((value, sde))
        pieces.append((" " * max(1, 22 - len(value)) + f"{rng.randint(10, 9999)}.{rng.randint(0, 99):02d}\n", None))
    return build_doc(pieces)


def tabular_docs() -> list[dict]:
    """CSV / JSON / fixed-width shapes: the same field, spelled every way.

    Deliberately includes multi-row documents. A header sits one line above row
    one and many lines above row twenty, so these measure how far a column name
    actually reaches — the highest-volume silent failure mode for bulk data.
    """
    docs = [_csv_doc(rng.randint(3, 12)) for _ in range(24)]
    docs += [_json_doc() for _ in range(18)]
    docs += [_json_nested_doc() for _ in range(10)]
    docs += [_fixed_width_doc(rng.randint(3, 10)) for _ in range(12)]
    return docs


# ------------------------------------------------------- real negatives

_STATIC_NEGATIVES = [
    "The order shipped on 03/14 and arrived four days later, undamaged.",
    "Invoice INV-2026-004471 was paid in full before the discount expired.",
    "Purchase order PO-88213 covers the whole quarter of consumables.",
    "SKU 8ZZ463-14 is backordered; the replacement part number is 4R3-99201-B.",
    "We upgraded the appliance to version 10.2.14.3 during the maintenance window.",
    "Build 2026.07.24.1 shipped to the staging ring on Friday afternoon.",
    "Release 8.0.1.4 fixed the timeout, and release 8.0.1.5 fixed the retry.",
    "The product key on the box reads ABCDE-FGHIJ-KLMNO-PQRST-UVWXY.",
    # `Interface MAC 3C:22:FB:8A:11:04 was cloned onto the replacement switch.`
    # used to sit here. It was a correct negative only because nothing detected
    # MAC addresses; the string was always a real one, so with SDE_23 covering
    # them it is gold data in the coverage corpus instead. Deleting it from a
    # negatives corpus that must measure zero findings is the honest move --
    # the alternatives were narrowing the recognizer or lowering the floor.
    "The GLASSES on the shelf were dusty and nobody had claimed them.",
    "Accounts for BOSSES only, no exceptions, per the posted notice.",
    "Assess the success of the business unit before the next planning cycle.",
    "1000S of dollars in projected savings, and the GOOSE still got loose.",
    "The balance moved from 1,240.55 to 1,318.02 between March and April.",
    "Rates quoted were 4.25 and 4.50 percent for the two terms on offer.",
    "The meeting ran 2:00-3:30 and then the room was needed by another team.",
    "Ticket queue depth was 411 at open and 911 by mid-afternoon, unusually high.",
    "Suite 300 of the building is empty; the lease runs through 2029.",
    "Chapter 12 of the handbook covers escalations and Chapter 18 covers refunds.",
    "The scanner read 000000000 where the barcode was smudged beyond recovery.",
    "Room 4B, floor 12, badge reader out of service until further notice.",
    "Our retention window is 84 months, measured from the last statement date.",
    "The queue processed 1234567 messages overnight without a single retry.",
    "Nothing in this note is sensitive; it exists to confirm the file was opened.",
    "The agent documented the call, closed the case, and moved on to the next one.",
    "Weather delayed the courier, so the packet will be re-sent on Monday morning.",
    # IBAN: the context words are common even where no account number is.
    "Please wire the SWIFT instructions to the account number owner before Friday.",
    "ACCOUNT NUMBER VERIFICATION COMPLETED SUCCESSFULLY ACROSS EVERY REGION.",
    "The iban migration runbook lives beside INTERNATIONALPAYMENTS2026 in the wiki.",
    "Bank account onboarding for TREASURYOPERATIONS filed under the usual folder.",
    "International bank account guidance was rewritten by the payments team.",
    # MAC: times, versions and the word `mac` itself.
    "The Mac laptop network adapter was replaced and the asset record updated.",
    "[00:01:52] AGENT: the meeting ran 00:05:9A over and 10:30:45 elapsed.",
    "Firmware release 1234.5678.9012 shipped to the branch fleet on schedule.",
    "The maintenance window runs 09:00:00 to 17:30:00 daily without exception.",
    "Physical address changes go through facilities, not through the helpdesk.",
    # Insurance: the context words in prose, hyphenated English, and a date
    # sitting where a policy number would.
    "Our refund policy changed in March and the insurance team was told today.",
    "The policy number has not been issued yet; the insurer will confirm later.",
    "Policy number review is a mid-afternoon, follow-up-style task every week.",
    "Policy number effective 2026-07-24 and reviewed 2026-08-01 as usual here.",
    "Group number assignments are handled by benefits, not by the helpdesk now.",
    # Prefixed driver's licence: too few digits, and `DL` inside a token.
    "DL-2024 is the document library release tag for this quarter and beyond.",
    "Model MDL-83920194 is the part listed on the maintenance order sheet.",
    "Handling code DLX-83920194 routes to the overflow queue automatically.",
    "The download link expired, so please request a fresh one again today.",
    # Spoken credentials: a hesitation between a password keyword and a
    # quotable string is the exact shape the bridge admits, so the sentences it
    # must *not* reach across belong in the corpus that measures zero findings.
    #
    # The quoted strings here are deliberately bland. `"IT Support"`,
    # `"Security Bulletin 2026-04"`, `"prod/db/main"` and `1234 5678` are the
    # sharper versions and the pattern path is clean on all four -- but the
    # *model* scores them as an employer, a document, a credential store and a
    # card fragment respectively, which is a real finding about the model and
    # not about the bridge. A negatives corpus is only a negatives corpus if
    # both paths return nothing, so the sharp forms live in
    # test_credentials.py, which runs pattern-only.
    'Your password is expired, so the "reset link" was sent again today.',
    'The password is wrong and he said it\'s "fine" now, so we moved on.',
    'The password is not working. He said "hello" on the call and hung up.',
    'Password reset failed. The article "Choosing a passphrase" explains why.',
    'Her passcode question was unanswered, so we quoted "policy 4.2" to her.',
    "The password is case sensitive... remember that for the next attempt.",
    "passcode is... unknown at this time and the branch will confirm later.",
    'The password is... "expired" according to the log we pulled this morning.',
    'The passphrase is... it\'s "wrong", he said, and asked for another reset.',
    'The password is, um, "Choosing a passphrase" is the article he meant.',
    'The password is -- wait -- "the change record" covers this particular case.',
    'The password is fine. Um, "Hello" was all he said before the line dropped.',
    'The password is stored in the vault under "the shared entry" for the team.',
    "The password is on hold on the account and the branch will call back.",
    "The pin is... 3 or 4 more tries are left before the lockout takes effect.",
    "The pin is... 10 21 30 are the retry windows the platform team logs.",
    'The pin is... "3 attempts" remain before the lockout takes effect here.',
    "The PIN is, uh, 30 days from today at the earliest for a reissue now.",
    # `The passcode is wait-listed for rotation behind the quarterly batch.`
    # was drafted for this block and removed after measuring it. SDE_09 reports
    # `wait-listed` on it -- and did so before the bridge existed, because a
    # hyphenated lowercase run is not a "plain word" to `_NOT_A_PLAIN_WORD`.
    # Narrowing that guard would delete `correct-horse-battery`, which is real
    # gold data, so the sentence is not a negative this recognizer can pass.
    # Leaving it here would have meant a negatives corpus that no longer
    # measures zero; it is pinned as a known gap in test_credentials.py instead.
    #
    # ------------------------------------------------------------------
    # The context-gated shape arms and the widened separator run. Every
    # sentence here puts ordinary numbers *inside a card, SSN or routing
    # context window* -- which is the only place either change can do harm,
    # and therefore the only place a negative is worth writing. Added as
    # literals rather than generated: `_STATIC_NEGATIVES` draws no random
    # number, so this block cannot move the shared seed stream.
    # An IPv4 address and a phone number are *detectable* elements (SDE_57,
    # SDE_82), so neither can sit in a corpus that must measure zero findings
    # however useful "an IP beside the word card" is as a case. The property
    # that matters there is the SDE id, not the count, and it is asserted
    # directly in tests/adversarial/test_checksum_fail_shape.py.
    "Card terminal receipt: Invoice 1234, Order 5678, Batch 9012, Lot 3456.",
    "The card fee was $4,850.00 and the annual charge was $1,234.56 in total.",
    "Card reader firmware upgraded to version 1.2.3.4 during the night window.",
    "Card dispute intake: quantity 1234, SKU 5678, bin 9012, aisle 3456 checked.",
    "Credit card statement cycle: 1234 | 5678 | 9012 | 3456 are the batch ids.",
    "Card batch totals were 3782, 822463, 1005 and 4471 across the four tills.",
    "Card audit trail: run 1234 -- 5678 -- 9012 -- 3456 completed overnight.",
    # A column of money under card context, in both parities. The first passes
    # Luhn and the second does not, so between them they cover the checksum arm
    # and the shape arm -- the shape arm is the one that *wants* a failing
    # checksum, which makes this shape nine times more dangerous there.
    "Card batch 4 850.00 / 1 234.56 / 9 012.34 / 5 678.90 totals were checked.",
    "Card batch 4 850.00 / 1 234.56 / 9 012.34 / 6 678.90 totals were checked.",
    "Card reconciliation ids 1234~5678~9012~3456 were cleared by the night job.",
    "Routing the SGZB shipment: crate 458213947 was logged, no wire was raised.",
    "Routing slip 12345678 and transit note 87654321 were filed by the courier.",
    "SSN verification is offline; ticket 123-45 and case 6789 remain open today.",
    "The social security office is at Suite 300, open 9:00-17:00 every weekday.",
    "ITIN guidance was reissued; see paragraph 4.2 and table 12 of the handbook.",
    "Tax id documentation covers forms 1040, 1099 and 8843 for the filing year.",
    # ------------------------------------------------------------------
    # The hesitation bridge. A stall between a label and a value no longer
    # counts as distance, which means a *label* can now reach further than the
    # window says -- so every sentence here puts an ordinary number that far
    # from a label, with something other than a stall in between. Literals, so
    # this block draws no random number either.
    #
    # Every value below is a shape its arm really claims -- the same sentence
    # with the gap replaced by a stall *is* a finding, which is what makes the
    # refusal evidence rather than a sentence that happens to be long.
    #
    # The first four are the shape the change invites: a context word, a
    # sentence about something else, and a number belonging to the something
    # else. The window alone misses them by a handful of characters, which is
    # exactly where a rule that reached further would start claiming them.
    "The routing number checked out and the wire was released on Tuesday. "
    "Crate 021000029 shipped the same week.",
    "The ssn on the account file was verified on Tuesday afternoon. Crate "
    "000-21-3947 shipped the same week.",
    "The passport was returned and the folder was refiled in the cabinet "
    "upstairs. Crate 487440021 shipped out.",
    "Employee id verification finished on Monday, and the parts order was "
    "cancelled and re-raised at 985412300 flat.",
    # ...and the same sentences *ending* in a hesitation, which is what a rule
    # that discounted only the filler run adjacent to the value would cross.
    "The iban was confirmed and the compressor replaced on Tuesday, and "
    "-- um -- pallet 304829175 shipped.",
    "The account number was verified. Separately, hold on, one second, "
    "985412300 was the meter reading.",
    "Membership rewards confirmed. A different matter entirely... let me "
    "see... it's pallet 985412300 shipping.",
    # A retrieval clause that names a new subject. `let me grab my wallet` is
    # filler; `let me check the invoice total` introduces the thing the number
    # belongs to, and the closed set is what tells them apart.
    "The policy number... um... hold on... let me check the invoice total, "
    "4850.00 flat, before the call ended.",
    # A full stop is not a pause mark, and a blank line is not one newline.
    "The itin question was closed on Tuesday afternoon. Pallet 900-21-3947 "
    "shipped the following day.",
    "The cvv line on the form was left blank by the member.\n\n... hold on... "
    "one second... 1234 units were counted.",
    # ------------------------------------------------------------------
    # Distance grading. These are the sentences the graded boost was *supposed*
    # to fix, and measuring them is what showed the premise was wrong: a
    # context word that belongs to a different subject is already out of reach,
    # so the flat boost's window was doing the work and a discount had nothing
    # left to remove. All five were clean before grading and are clean after.
    #
    # They are worth writing down anyway, and for the opposite reason to the
    # block above: that one guards the *bridge* against reaching too far, this
    # one guards the tier edges against tempting someone to reach further. Any
    # widening of a backward window, or a far tier extended past it, turns
    # these red -- +8 characters of reach already puts an SDE_81 finding on a
    # negatives document, which is the measurement that refused it.
    #
    # Literals, so this block draws no random number and the shared seed
    # stream is untouched.
    "The routing number was discussed at length. The invoice came to 4,850.00 "
    "before tax was applied.",
    "We covered the account number policy in full. The order quantity was "
    "87421 units for the quarter.",
    "Her date of birth was verified against the record. The batch shipped "
    "20260724 items that morning.",
    "The policy number is already on file with the insurer. The invoice came "
    "to 3460.24 in total this month.",
    "The membership rewards balance was explained to the member. The shipment "
    "weighed 845213 grams net.",
]


def real_negative_docs(n: int = 60) -> tuple[list[dict], list[dict]]:
    """Split one generated document set into negatives and checksum-fail gold.

    Precision is the half nobody checks: with no negatives a detector that
    fires on everything still scores 1.000 recall and looks fine.

    **Sixty of these documents were negatives and are now gold**, returned as
    the second list and written to ``corpus_checksum_fail.jsonl``. They are not
    edge cases the corpus happened to contain — the generator *manufactures*
    them: ``bad_luhn_16`` takes a valid Visa and corrupts its last digit,
    ``bad_aba`` does the same to a routing number, and ``bad_ssn`` builds an
    area of `000`, an area of `666` or a group of `00`. Then it writes each one
    beside its own field label ("The card number the member read back, {v},
    failed validation twice") and asserts that redacting it would be
    over-redaction.

    That is the defect, stated as a measurement. A card number a member read
    back with one digit wrong is a card number; fifteen of sixteen correct
    digits is not anonymous. So these move, and the RNG draws stay exactly
    where they were — the generated text is byte-identical, only the file it
    lands in and the labels it carries have changed. Same move as
    `3C:22:FB:8A:11:04`; see `_STATIC_NEGATIVES`.

    Two families stay negative, for the reasons given in :func:`negative_docs`:
    a near-miss PAN under the neutral word `Reference`, which the card shape
    arm is context-gated *not* to claim, and a `9xx` SSN, which is an
    ITIN-shaped token under SSN wording that neither arm owns.
    """
    def bad_luhn_16() -> str:
        pan = gen_visa()
        return pan[:-1] + str((int(pan[-1]) + rng.randint(1, 9)) % 10)

    def bad_aba() -> str:
        d = gen_routing()
        return d[:-1] + str((int(d[-1]) + rng.randint(1, 9)) % 10)

    def bad_ssn() -> str:
        kind = rng.choice(["area0", "area666", "area9", "group0", "serial0"])
        if kind == "area0":
            return f"000-{rng.randint(1, 99):02d}-{rng.randint(1, 9999):04d}"
        if kind == "area666":
            return f"666-{rng.randint(1, 99):02d}-{rng.randint(1, 9999):04d}"
        if kind == "area9":
            # Group must also fall outside the ITIN ranges (70-88, 90-92,
            # 94-99): a 9xx number carrying an ITIN group *is* a valid ITIN, so
            # labelling it a negative would be a corpus bug, not a detector one.
            group = rng.choice(list(range(1, 70)) + [89, 93])
            return f"{rng.randint(900, 999)}-{group:02d}-{rng.randint(1, 9999):04d}"
        if kind == "group0":
            return f"{rng.randint(1, 899):03d}-00-{rng.randint(1, 9999):04d}"
        return f"{rng.randint(1, 899):03d}-{rng.randint(1, 99):02d}-0000"

    #: ``sde_id`` is ``None`` where the document stays a negative.
    templates: list[tuple[Callable[[], str], str, str | None]] = [
        (bad_luhn_16, "The card number the member read back, {v}, failed validation twice.", "SDE_03"),
        (bad_luhn_16, "Reference {v} was logged for audit and rejected by the gateway.", None),
        (bad_aba, "Routing {v} failed the checksum, so the wire was returned.", "SDE_02"),
        (bad_aba, "The bank rejected routing number {v} as structurally invalid.", "SDE_02"),
        (bad_ssn, "ssn {v} was rejected: it violates the SSA allocation rules.", "SDE_11"),
        (bad_ssn, "The social security number {v} on the form cannot exist.", "SDE_11"),
    ]
    negatives = [{"text": t, "entities": []} for t in _STATIC_NEGATIVES]
    gold: list[dict] = []
    for i in range(n):
        make, template, sde_id = templates[i % len(templates)]
        value = make()
        text = template.replace("{v}", value)
        # A 9xx area is the ITIN range, not the SSA's; see the docstring.
        if sde_id == "SDE_11" and value[:3] >= "900":
            sde_id = None
        if sde_id is None:
            negatives.append({"text": text, "entities": []})
            continue
        start = text.index(value)
        gold.append({
            "text": text,
            "entities": [{"sde_id": sde_id, "start": start, "end": start + len(value)}],
        })
    return negatives, gold


#: The instruments a real 30 KB call-centre document leaked whole, transcribed
#: from the defect report rather than generated, and cycled by
#: :func:`checksum_fail_reference_docs` so **no random number is drawn**. Every
#: value fails its own structural rule: the SSNs on the SSA area rules, the
#: ITIN on the group table, the four PANs on Luhn, the routing number on the
#: ABA weighted sum. Written as literals because a generator that produced them
#: would be a second implementation of the rule they are supposed to break, and
#: because these exact strings are what the user lost.
_CHECKSUM_FAIL_REFERENCE: tuple[tuple[str, str, str], ...] = (
    ("SDE_11", "000-12-3403", "SSN is {v}."),
    ("SDE_11", "000-12-3406", "Social Security Number is {v}."),
    ("SDE_81", "900-12-3404", "My tax ID ITIN is {v}"),
    ("SDE_03", "4000-1234-5678-9010", "Visa {v}"),
    ("SDE_01", "3787-000000-00010", "AMEX PAN {v}"),
    ("SDE_03", "6500-0000-0000-0009", "Discover {v}"),
    ("SDE_03", "5300-0000-0000-0016", "MasterCard {v}"),
    ("SDE_02", "021000022", "The routing number on the wire form reads {v}."),
    # The same values in the phrasings a servicing note uses, so the corpus
    # measures the context window and not only the adjacency of one label.
    ("SDE_03", "4000-1234-5678-9010", "Card number: {v}. The gateway declined it twice."),
    ("SDE_01", "3787-000000-00010", "We reissued the plastic; the old amex number was {v}."),
    ("SDE_11", "666-45-1234", "The ssn on the application reads {v} and cannot be right."),
    ("SDE_11", "123-00-4567", "Social security number {v} was keyed in from the fax."),
    ("SDE_11", "123-45-0000", "SSN {v} came off the scanned intake form."),
    ("SDE_81", "912-93-4455", "ITIN {v} is what the preparer wrote on the return."),
    ("SDE_02", "021000023", "Routing number {v} was read back over the phone."),
    ("SDE_03", "5300 0000 0000 0016", "The card number is {v}, spaced as printed."),
    ("SDE_01", "378282246310006", "Amex card {v} — one digit off the number on file."),
)


def checksum_fail_reference_docs() -> list[dict]:
    """The reported leaks, offsets by construction, zero random numbers."""
    docs = []
    for sde_id, value, template in _CHECKSUM_FAIL_REFERENCE:
        text = template.replace("{v}", value)
        start = text.index(value)
        docs.append({
            "text": text,
            "entities": [{"sde_id": sde_id, "start": start, "end": start + len(value)}],
        })
    return docs


# ------------------------------------------------------- ML-only coverage

_ML_SPEC: list[CoverageSpec] = [
    ("SDE_55", lambda: rng.choice([
        "Marcus Whitfield", "Priya Raghunathan", "Elena Duarte", "Tomas Bergstrom",
        "Ngozi Adeyemi", "Colin O'Rourke", "Hana Sato", "Rafael Mendez-Ortiz",
    ]), [
        "Cardmember {v} called about a duplicate charge on the June statement.",
        "Please have {v} call the fraud team back before Friday.",
        "Name: {v}",
        "The authorized user on the account is {v}, added last spring.",
        "{v} disputed the annual fee and asked for a supervisor.",
        "Escalation accepted on behalf of {v} by the servicing desk.",
    ]),
    ("SDE_80", gen_street, [
        "The member relocated to {v} and asked for the card to follow.",
        "Delivery was attempted at {v} but nobody was home.",
        "Correspondence should go to {v} from now on.",
    ]),
    ("SDE_49", lambda: rng.choice([
        "Northwind Logistics", "Halcyon Dental Group", "Bramble & Vine Catering",
        "Meridian Freight Partners", "Cobalt Ridge Analytics", "Fairmount Tool Works",
    ]), [
        "The member is employed by {v} and paid twice a month.",
        "Employer on the application is listed as {v}.",
        "Invoices are issued in the name of {v} for tax purposes.",
        "She has worked at {v} since 2019.",
    ]),
    ("SDE_25", lambda: rng.choice([
        "type 2 diabetes", "a herniated disc", "stage 2 breast cancer",
        "an anxiety disorder", "chronic kidney disease", "a torn rotator cuff",
    ]), [
        "The member explained the delay was caused by {v} and a long recovery.",
        "Hardship request cites {v} as the reason for the missed payment.",
        "Medical documentation confirms {v}, per the attached letter.",
        "He is being treated for {v} and asked about the payment holiday.",
    ]),
    ("SDE_13", lambda: rng.choice([
        "fingerprint", "voiceprint", "retina scan", "facial recognition template",
        "palm vein scan", "iris template",
    ]), [
        "The member enrolled a {v} for phone authentication last month.",
        "Authentication failed because the stored {v} no longer matched.",
        "We removed the {v} from the profile at the member's request.",
    ]),
    ("SDE_66", lambda: rng.choice([
        "registered nurse", "structural engineer", "line cook", "airline pilot",
        "veterinary technician", "high school teacher", "long-haul truck driver",
    ]), [
        "She works as a {v} and travels most weeks of the month.",
        "Occupation on the application is {v}.",
        "He described himself as a {v} when we asked about income stability.",
    ]),
    ("SDE_64", lambda: rng.choice([
        "Delgado", "Kowalczyk", "Abernathy", "Nakamura", "Fitzgerald", "Oyelaran",
    ]), [
        "She gave her mother's maiden name as {v} to pass verification.",
        "The maiden name on the profile reads {v} rather than the married name.",
        "Verification used the mother's maiden name, {v}, and it matched.",
    ]),
    ("SDE_46", lambda: rng.choice([
        "Daniel Ruiz", "Aunt Miriam Hollis", "her brother Kwame Boateng",
        "Sofia Lindqvist", "his neighbour Arthur Penrose",
    ]), [
        "Emergency contact is {v}, reachable in the evenings.",
        "In an emergency we should call {v} first.",
        "The file lists {v} as the person to notify.",
    ]),
    ("SDE_77", lambda: rng.choice([
        "@m.rivera_az", "instagram.com/hollis.builds", "twitter.com/nwlogistics",
        "@bergstrom_t", "linkedin.com/in/elenaduarte",
    ]), [
        "The merchant advertises the promotion on {v} every Thursday.",
        "Her social profile is {v} and the photo matches the ID.",
        "We found the same complaint posted at {v} last week.",
    ]),
    ("SDE_85", lambda: rng.choice([
        "mrivera88", "t.bergstrom", "hollis_builds", "nadeyemi2", "duarte.e",
    ]), [
        "The member logs in as {v} on the servicing portal.",
        "Username {v} was locked after five failed attempts.",
        "We reset the account for {v} and sent the confirmation.",
    ]),
    ("SDE_83", lambda: rng.choice([
        "XR7QP2", "H4KJ9M", "QZ8T1B", "MN3VD7", "K2LPX9",
    ]), [
        "The record locator {v} covers both legs of the itinerary.",
        "Booking reference {v} was cancelled and rebooked the same day.",
        "Ticket record {v} shows the fare difference charged to the card.",
    ]),
]


def ml_coverage_docs(passes: int = 3) -> list[dict]:
    """Gold positives for the ten ML-only SDEs, plus the ML street-address arm."""
    docs: list[dict] = []
    for sde, make, templates in _ML_SPEC:
        for i in range(len(templates) * passes):
            docs.append(doc_from(templates[i % len(templates)], (make(), sde)))
    return docs


# ------------------------------------------------------- multi-window corpus

_MW_FILLER = [
    "The agent reviewed the servicing history before returning the call.",
    "Nothing in the transaction pattern suggested a compromised account.",
    "A courtesy credit was applied and the member accepted the outcome.",
    "The merchant confirmed the goods were delivered on the promised date.",
    "Documentation was requested and the case was left open pending reply.",
    "Payment posted overnight and the balance now reflects the adjustment.",
    "The team lead approved the exception after checking the tenure rules.",
    "Statement images were retrieved from the archive without difficulty.",
    "The member has held the product since the original launch offer.",
    "No prior disputes appear on the account within the retention window.",
    "The call was recorded and the recording is retained under policy.",
    "An interim response was sent while the merchant investigation runs.",
    "Fees were reversed as a one-time gesture and noted in the file.",
    "The travel benefit was explained in full and the member was satisfied.",
    "A follow-up task was created for the servicing queue next week.",
    "The address change was verified through the usual two-step process.",
    "Autopay remains active and the next draft is scheduled as normal.",
    "The supplementary card was cancelled at the primary member's request.",
    "Reward points were credited manually after the batch job failed.",
    "The compliance reviewer signed off without requesting further evidence.",
    "Correspondence preferences were updated to paperless on the same call.",
    "The credit line review completed and no change was recommended.",
    "A replacement was dispatched by courier with signature on delivery.",
    "The member asked for a written summary and one was posted the same day.",
]

_MW_PAD_WORDS = ["the", "case", "note", "was", "reviewed", "again", "and",
                 "filed", "for", "audit"]


def _mw_entity_pool() -> list[tuple[str, str, str]]:
    """(value, sde, lead-in) triples for the rotating interior slots.

    Every lead-in carries the recognizer's own context word. This corpus
    isolates one variable — where the window boundary falls — so an entity that
    a context-required recognizer could never fire on would report a context
    gap as a chunking gap. The context arms are measured in
    ``corpus_coverage.jsonl``, at full strength, on their own.
    """
    return [
        (gen_street(), "SDE_80", "Mailing address "),
        (rng.choice(["Northwind Logistics", "Meridian Freight Partners",
                     "Halcyon Dental Group"]), "SDE_49", "The employer of record is "),
        (gen_ssn(), "SDE_11", "Verified SSN "),
        (gen_amex(), "SDE_01", "Charged to Amex card "),
        (gen_email(), "SDE_45", "Statements email to "),
        (gen_phone(), "SDE_82", "Best contact phone is "),
        (gen_routing(), "SDE_02", "Wire routing number "),
    ]


def _mw_units(pad: int) -> list[tuple[str, str | None]]:
    """Pieces for one long document, entities at deliberate positions.

    The head, the tail and every second interior slot carry the *same* person
    name. Position is then the only variable between them, so "recall at the
    end of a 2400-word document" is a comparison rather than an anecdote — a
    different SDE at each end would confound placement with label difficulty.

    ``pad`` filler words go *after* the head entity, never before it: the pad
    exists to slide the window seams, and a document whose first entity sits
    ninety words in has stopped testing the start of the document.
    """
    pool = _mw_entity_pool()
    name = rng.choice(["Marcus Whitfield", "Priya Raghunathan", "Elena Duarte",
                       "Tomas Bergstrom", "Ngozi Adeyemi"])

    pieces: list[tuple[str, str | None]] = [("Case opened for ", None),
                                            (name, "SDE_55"),
                                            (". ", None)]
    if pad:
        filler = " ".join(_MW_PAD_WORDS[j % len(_MW_PAD_WORDS)] for j in range(pad))
        pieces.append((filler + ". ", None))
    for slot in range(26):
        # Irregular spacing on purpose: with a fixed stride every window seam
        # sits at the same offset inside the entity cycle, so one leading pad
        # can only ever cut one entity. Jitter decorrelates the seams.
        for _ in range(rng.randint(5, 11)):
            pieces.append((rng.choice(_MW_FILLER) + " ", None))
        if slot % 2 == 0:
            pieces.append(("The file repeatedly names ", None))
            pieces.append((name, "SDE_55"))
            pieces.append((" in the narrative. ", None))
        else:
            value, sde, lead = pool[(slot // 2) % len(pool)]
            pieces.append((rng.choice([
                "Recorded during the call. ", "Also captured in the note. ",
                "Confirmed by the member. ", "Re-read from the file. ",
            ]) + lead, None))
            pieces.append((value, sde))
            pieces.append((". ", None))
    pieces.append(("Closing entry filed by ", None))
    pieces.append((name, "SDE_55"))
    return pieces


def _word_span(entity: dict, starts: list[int], ends: list[int]) -> tuple[int, int]:
    """Inclusive word-index range covered by an entity's char span.

    Bisected, not scanned: the pad sweep asks this ~34 000 times per document
    and a linear scan over 2 700 words made generation minutes rather than
    seconds.
    """
    first = bisect_right(ends, entity["start"])
    last = bisect_left(starts, entity["end"]) - 1
    return first, last


def multiwindow_docs(n: int = 10, *, max_pad: int = 120) -> list[dict]:
    """Documents of 2000+ words with entities placed against real window seams.

    Boundaries are computed with the production chunker and the production
    tokenizer, never guessed: a corpus that assumed where the seam falls would
    stop testing the seam the moment ``max_chunk_tokens`` changed. The leading
    pad is swept until at least two gold entities are cut by a window edge.
    """
    from amex_pii_redactor.config import RedactorConfig
    from amex_pii_redactor.ml.chunking import chunk_words
    from amex_pii_redactor.ml.labels import ML_LABELS
    from amex_pii_redactor.ml.prompt import MAX_SEQ_LEN, build_prompt
    from amex_pii_redactor.ml.session import resolve_model_files
    from amex_pii_redactor.ml.splitter import split_words
    from amex_pii_redactor.ml.tokenizer import GlinerTokenizer

    cfg = RedactorConfig()
    _, tok_path = resolve_model_files(cfg)
    tok = GlinerTokenizer(tok_path)
    prompt_cost = tok.count_total(build_prompt(list(ML_LABELS)))
    budget = min(cfg.max_chunk_tokens, MAX_SEQ_LEN - 2 - prompt_cost)
    overlap = cfg.chunk_overlap_words

    # A subtoken count is position-independent for this tokenizer (Metaspace
    # with prepend_scheme="always"), so the pad sweep can re-tokenize the same
    # filler sentence 120 times or look it up once. Same numbers, ~20x less
    # generation time.
    per_word: dict[str, int] = {}

    def analyse(doc: dict) -> tuple[list, list[tuple[int, int]], int]:
        words = split_words(doc["text"])
        unseen = sorted({w.text for w in words} - per_word.keys())
        if unseen:
            per_word.update(zip(unseen, tok.count_tokens_per_word(unseen)))
        counts = [per_word[w.text] for w in words]
        windows = list(chunk_words(counts, budget, overlap))
        seams = {e for _, e in windows if e < len(words)}
        starts = [w.start for w in words]
        ends = [w.end for w in words]
        straddling = 0
        for ent in doc["entities"]:
            lo, hi = _word_span(ent, starts, ends)
            straddling += any(lo < s <= hi for s in seams)
        return words, windows, straddling

    docs: list[dict] = []
    for i in range(n):
        # One draw per document: the pad sweep must not re-roll the content,
        # or every pad would be comparing a different document.
        state = rng.getstate()
        best: tuple[int, int, dict, list[tuple[int, int]], int] | None = None
        for pad in range(max_pad):
            rng.setstate(state)
            doc = build_doc(_mw_units(pad))
            words, windows, straddling = analyse(doc)
            if best is None or straddling > best[0]:
                best = (straddling, pad, doc, windows, len(words))
            if straddling >= 3:
                break
        assert best is not None
        straddling, pad, doc, windows, n_words = best
        if straddling == 0:
            raise RuntimeError(
                f"doc {i}: no gold entity straddles a window seam after {max_pad} pads"
            )
        doc["meta"] = {
            "kind": "multiwindow",
            "pad_words": pad,
            "model_words": n_words,
            "prose_words": len(doc["text"].split()),
            "windows": [list(w) for w in windows],
            "straddling_entities": straddling,
        }
        docs.append(doc)
    return docs


# ------------------------------------------------------------- writing

def _write(name: str, docs: Iterable[dict]) -> None:
    path = OUT_DIR / name
    docs = list(docs)
    with path.open("w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    n_ents = sum(len(d["entities"]) for d in docs)
    sdes = {e["sde_id"] for d in docs for e in d["entities"]}
    print(f"{name}: {len(docs)} docs, {n_ents} entities, {len(sdes)} SDEs")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Frozen corpora FIRST and from the original seed — their F1 floors are
    # regression locks, so a byte-identical regeneration is the contract.
    legacy = {
        "corpus_structured.jsonl": structured_docs() + negative_docs() + ocr_negative_docs(),
        "corpus_ml.jsonl": ml_docs(),
        "corpus_messy.jsonl": messy_docs(),
        "corpus_ocr.jsonl": ocr_docs(),
    }
    for name, docs in legacy.items():
        _write(name, docs)

    rng.seed(V2_SEED)
    # `spoken_credential_docs` and `spoken_identifier_docs` are appended last
    # and draw no random numbers, so every corpus written below regenerates
    # byte-identically.
    _write("corpus_coverage.jsonl",
           coverage_docs() + mixed_docs() + spoken_credential_docs()
           + spoken_identifier_docs() + readback_docs())
    _write("corpus_tabular.jsonl", tabular_docs())
    # One generated set, split two ways. `real_negative_docs` draws exactly the
    # random numbers it always drew and in the same order, so everything
    # written below it is byte-identical to before the split.
    negatives, checksum_fail = real_negative_docs()
    _write("corpus_negatives.jsonl", negatives)
    _write("corpus_checksum_fail.jsonl",
           checksum_fail_reference_docs() + checksum_fail)
    _write("corpus_ocr_hard.jsonl", ocr_docs(90, protect_edges=False))
    _write("corpus_ml_coverage.jsonl", ml_coverage_docs())
    _write("corpus_multiwindow.jsonl", multiwindow_docs())
    # Generated last, and only last: every corpus above draws from the same
    # seeded RNG, so inserting a new one earlier silently rewrites all of them
    # and invalidates the numbers already published against them.
    _write("corpus_ocr_digit.jsonl", ocr_digit_docs())


if __name__ == "__main__":
    main()
