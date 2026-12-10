import pytest

from src.verification import numbers_missing_from, verify_summary

SOURCE = (
    "Attention Free Transformer. We introduce Attention Free Transformer (AFT), an efficient variant "
    "of Transformers that eliminates the need for dot product self attention. In an AFT layer, the key "
    "and value are first combined with a set of learned position biases, and the result is multiplied "
    "with the query element-wise. AFT achieves competitive performance on image autoregressive modeling, "
    "language modeling and image classification while reducing memory complexity. We evaluate on 3 "
    "benchmarks."
)

FAITHFUL = {
    "problem": "Dot product self attention in Transformers is costly.",
    "method": "AFT combines key and value with learned position biases and multiplies the result with the query.",
    "key_result": "AFT achieves competitive performance on image modeling, language modeling and classification with reduced memory complexity.",
    "limitations": "Not stated in the provided text.",
}


def test_faithful_summary_is_supported():
    r = verify_summary(FAITHFUL, SOURCE)
    assert r["verdict"] == "supported", r["claims"]
    assert r["verified"] is True


def test_invented_numbers_are_caught():
    s = {**FAITHFUL, "key_result": "AFT achieves 99.9% accuracy and a 40x speedup on every benchmark."}
    r = verify_summary(s, SOURCE)
    assert r["verdict"] == "unsupported"
    assert any("99.9" in i for c in r["claims"] for i in c["issues"])


def test_number_words_match_digits():
    s = {**FAITHFUL, "key_result": "AFT is evaluated on three benchmarks with competitive performance."}
    r = verify_summary(s, SOURCE)
    assert not any("numbers not in source" in i for c in r["claims"] for i in c["issues"])


def test_invented_limitation_is_flagged():
    s = {**FAITHFUL, "limitations": "The model cannot be trained on video data and fails on speech recognition."}
    r = verify_summary(s, SOURCE)
    assert r["verdict"] != "supported"


def test_invented_entity_is_flagged():
    s = {**FAITHFUL, "method": "AFT replaces dot product self attention and builds on BERT and ResNet with learned position biases."}
    r = verify_summary(s, SOURCE)
    assert r["verdict"] != "supported"
    assert any("BERT" in i for c in r["claims"] for i in c["issues"])


def test_unrelated_text_is_unsupported():
    s = {k: "Quantum chromodynamics lattice simulations predict hadron masses precisely." for k in FAITHFUL}
    assert verify_summary(s, SOURCE)["verdict"] == "unsupported"


@pytest.mark.xfail(reason="KNOWN LIMIT: lexical checks cannot detect paraphrased contradictions; "
                          "needs an NLI/entailment model or human review", strict=False)
def test_reversed_claim_is_detected():
    s = {**FAITHFUL, "method": "AFT requires dot product self attention and keeps the key and value layers."}
    assert verify_summary(s, SOURCE)["verdict"] != "supported"


def test_evidence_sentence_is_returned():
    r = verify_summary(FAITHFUL, SOURCE)
    assert "learned position biases" in r["claims"][1]["evidence"]


def test_numbers_missing_from_generated_text_ignores_list_markers():
    out = "1. **Core Themes** ...\n2. **Key Differences** AFT uses 3 benchmarks.\n3. **Gaps** none. It gets 91.2 accuracy."
    assert numbers_missing_from(out, SOURCE) == ["91.2"]
