"""Evidence check for LLM summaries (issue C1).

This replaces the old "30% keyword overlap" test. For every claim (problem, method,
key_result, limitations) it checks, against the source text:

  1. numbers   - every number in the claim must occur in the source;
  2. coverage  - the claim's content words must be found in the best-matching
                 source sentences (evidence sentence is returned for display);
  3. entities  - acronyms / CamelCase names in the claim must occur in the source;
  4. negation  - a claim and its evidence sentence must agree on negation.

IMPORTANT LIMITS: this is a lexical heuristic. It catches invented numbers, invented
names and content with no basis in the text. It CANNOT detect paraphrased
contradictions ("requires X" vs "eliminates X") or wrong causal claims; that needs an
entailment (NLI) model or human review. Thresholds below are uncalibrated defaults
and must be tuned on a labelled set (see tests/ and docs in the audit plan).
"""
import re
from statistics import mean

FIELDS = ("problem", "method", "key_result", "limitations")

DOC_MIN_COVERAGE = 0.50     # below -> unsupported
LOCAL_MIN_COVERAGE = 0.60   # below -> partially supported

_STOP = frozenset("""a an the and or but if then than that this these those with without within for from
into onto over under about above below between among through during before after of on in at by to as
is are was were be been being has have had do does did so such it its they their them we our us you your
which who whom whose what when where why how can could may might must shall should will would also more
most less least very via per each both either other another some any all many much one two three first
second paper propose proposes proposed present presents presented show shows showed shown study studies
work method methods approach approaches model models result results using used use based new not no""".split())

_NEG = frozenset({"not", "no", "never", "cannot", "without", "fails", "fail", "failed", "lack",
                  "lacks", "lacking", "unable", "neither", "nor"})
_NOT_STATED = re.compile(r"\bnot (stated|reported|mentioned|specified|provided|available|discussed)\b", re.I)
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_LIST_MARKER = re.compile(r"(?m)^\s*(?:[-*+]|\d+[.)])\s+")
_ENT = re.compile(r"\b(?:[A-Z]{2,}[A-Za-z0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b")
_WORD_NUMS = {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six",
              "7": "seven", "8": "eight", "9": "nine", "10": "ten", "11": "eleven", "12": "twelve"}
_SUFFIXES = ("ization", "ations", "ation", "ingly", "ness", "ments", "ment", "ities", "ity",
             "ing", "ies", "ied", "ed", "es", "ly", "s")


def _stem(w: str) -> str:
    for suf in _SUFFIXES:
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower().replace("-", " "))


def _content_stems(text: str) -> set[str]:
    return {_stem(w) for w in _tokens(text)
            if w not in _STOP and len(w) > 2 and not w.isdigit()}


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUM.findall(text)}


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _has_neg(text: str) -> bool:
    toks = _tokens(text)
    return any(t in _NEG for t in toks) or "n't" in text.lower()


class SourceIndex:
    def __init__(self, source: str):
        self.sents = _sentences(source) or [source]
        self.sent_stems = [_content_stems(s) for s in self.sents]
        self.all_stems = set().union(*self.sent_stems) if self.sent_stems else set()
        self.tokens = set(_tokens(source))
        self.numbers = _numbers(source)

    def has_number(self, n: str) -> bool:
        if n in self.numbers:
            return True
        word = _WORD_NUMS.get(n)
        return bool(word and word in self.tokens)


def check_claim(field: str, text: str, idx: SourceIndex) -> dict:
    text = (text or "").strip()
    stems = _content_stems(text)
    out = {"field": field, "status": "supported", "issues": [], "evidence": "", "coverage": 1.0}

    if _NOT_STATED.search(text) and len(stems) <= 4:
        return out                                # honest "not stated" is always acceptable
    if not text:
        out.update(status="unsupported", issues=["empty claim"], coverage=0.0)
        return out
    if len(stems) < 3:
        out.update(status="partially_supported", issues=["too short to verify"], coverage=0.0)
        return out

    issues, hard, soft = [], False, False

    missing_nums = sorted(n for n in _numbers(text) if not idx.has_number(n))
    if missing_nums:
        issues.append("numbers not in source: " + ", ".join(missing_nums))
        hard = True

    doc_cov = len(stems & idx.all_stems) / len(stems)
    ranked = sorted(range(len(idx.sents)), key=lambda i: -len(stems & idx.sent_stems[i]))
    best = ranked[:2]
    local_stems = set().union(*(idx.sent_stems[i] for i in best)) if best else set()
    local_cov = len(stems & local_stems) / len(stems)
    out["evidence"] = idx.sents[ranked[0]] if ranked else ""
    out["coverage"] = round(local_cov, 2)

    if doc_cov < DOC_MIN_COVERAGE:
        unseen = sorted(stems - idx.all_stems)[:6]
        issues.append(f"only {doc_cov:.0%} of the claim's content words appear in the source "
                      f"(e.g. {', '.join(unseen)})")
        hard = True
    elif local_cov < LOCAL_MIN_COVERAGE:
        issues.append(f"claim is spread across unrelated sentences ({local_cov:.0%} matched in best evidence)")
        soft = True

    ents = sorted({e for e in _ENT.findall(text) if e.lower() not in idx.tokens})
    if ents:
        issues.append("names not in source: " + ", ".join(ents))
        soft = True

    if out["evidence"] and _has_neg(text) != _has_neg(out["evidence"]):
        issues.append("negation differs from the closest source sentence")
        soft = True

    out["issues"] = issues
    out["status"] = "unsupported" if hard else ("partially_supported" if soft else "supported")
    return out


def verify_summary(summary: dict, source: str) -> dict:
    idx = SourceIndex(source)
    claims = [check_claim(f, str(summary.get(f, "")), idx) for f in FIELDS]
    statuses = {c["status"] for c in claims}
    if "unsupported" in statuses:
        verdict = "unsupported"
    elif "partially_supported" in statuses:
        verdict = "partially_supported"
    else:
        verdict = "supported"
    return {
        "verdict": verdict,
        "verified": verdict == "supported",
        # lexical coverage of the claims by the source; NOT a probability of correctness
        "confidence_score": round(mean(c["coverage"] for c in claims), 2),
        "claims": claims,
    }


def numbers_missing_from(output_text: str, source_text: str) -> list[str]:
    """Numbers in a generated text (synthesis/comparison) that never occur in its sources."""
    idx = SourceIndex(source_text)
    cleaned = _LIST_MARKER.sub("", output_text)
    return sorted({n for n in _numbers(cleaned) if not idx.has_number(n)}, key=lambda s: (len(s), s))
