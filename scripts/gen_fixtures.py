"""Generate labeled test corpora (jsonl) with exact gold offsets.

Every document is assembled from (text, entity) pieces so gold spans are
exact by construction — never found by searching. The messy corpus applies
scripted corruptions whose own offset maps transform the gold labels.

Run: ~/.venvs/gliner_onnx/bin/python scripts/gen_fixtures.py
"""
from __future__ import annotations

import json
import random
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures"

rng = random.Random(20260724)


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
    """Hard negatives: near-miss identifiers that must yield ZERO findings."""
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
        if kind == "luhn":
            text = f"reference {bad_luhn(gen_visa())} logged for audit"
        elif kind == "ssn":
            text = f"ssn {bad_ssn()} was rejected as invalid"
        elif kind == "aba":
            text = f"routing {bad_routing()} failed validation"
        elif kind == "version":
            text = f"upgraded to version {rng.randint(1,9)}.{rng.randint(0,20)}.{rng.randint(0,20)}.{rng.randint(0,9)} today"
        elif kind == "order":
            text = f"order total was {rng.randint(100,999)}.{rng.randint(10,99)} last month"
        else:
            text = "the price moved 1.5, 2.7 percent this quarter"
        docs.append({"text": text, "entities": []})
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
# Messy inter-group separators an OCR / transcript pipeline emits.
OCR_SEPS = ["!", "..", "\t", " ", "-"]


def ocr_corrupt(text: str, entities: list[dict]) -> dict:
    """Substitute OCR digit lookalikes and messy separators, exact offsets.

    The first and last character of every entity is protected (kept a real
    digit) to match the recognizers' first/last-strict no-glue rule, so the
    corrupted entity stays detectable.
    """
    protected: set[int] = set()
    in_entity: set[int] = set()
    for e in entities:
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


def ocr_docs(n: int = 70) -> list[dict]:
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
        docs.append(ocr_corrupt(clean["text"], clean["entities"]))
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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    corpora = {
        "corpus_structured.jsonl": structured_docs() + negative_docs() + ocr_negative_docs(),
        "corpus_ml.jsonl": ml_docs(),
        "corpus_messy.jsonl": messy_docs(),
        "corpus_ocr.jsonl": ocr_docs(),
    }
    for name, docs in corpora.items():
        path = OUT_DIR / name
        with path.open("w", encoding="utf-8") as fh:
            for d in docs:
                fh.write(json.dumps(d, ensure_ascii=False) + "\n")
        n_ents = sum(len(d["entities"]) for d in docs)
        print(f"{name}: {len(docs)} docs, {n_ents} entities")


if __name__ == "__main__":
    main()
