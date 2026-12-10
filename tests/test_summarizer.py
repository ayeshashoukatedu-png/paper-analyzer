import json
from types import SimpleNamespace

import pytest

import src.summarizer as summ
from src.extractor import Paper
from src.summarizer import LLMError, validate_summary_json

GOOD = {
    "problem": "Dot product self attention in Transformers is costly.",
    "method": "AFT combines key and value with learned position biases.",
    "key_result": "AFT achieves competitive performance with reduced memory complexity.",
    "limitations": "Not stated in the provided text.",
}


def make_paper(abstract="We introduce Attention Free Transformer (AFT), an efficient variant of "
               "Transformers, because dot product self attention in Transformers is costly. AFT "
               "combines key and value with learned position biases. It achieves competitive "
               "performance with reduced memory complexity."):
    return Paper("p1", "p1.pdf", "Attention Free Transformer", abstract, "", "", abstract)


class FakeClient:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls += 1
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=r))])


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(summ, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(summ.time, "sleep", lambda s: None)
    return tmp_path


def use_client(monkeypatch, client):
    monkeypatch.setattr(summ, "_get_client", lambda key=None: client)


# ---------------------------------------------------------------- validation (C16)
def test_validate_accepts_good_and_drops_extra_keys():
    out = validate_summary_json({**GOOD, "extra": "x"})
    assert set(out) == set(GOOD)


@pytest.mark.parametrize("bad", [[], "text", {"problem": "x"}, {**GOOD, "method": ""}, {**GOOD, "method": 5}])
def test_validate_rejects_bad_shapes(bad):
    with pytest.raises(ValueError):
        validate_summary_json(bad)


def test_validate_joins_list_values():
    out = validate_summary_json({**GOOD, "method": ["a", "b"]})
    assert out["method"] == "a b"


# ---------------------------------------------------------------- error types (C13)
def test_missing_key_raises_specific_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMError) as e:
        summ.summarize(make_paper())
    assert e.value.code == "no_api_key"


def test_api_failure_is_distinct_from_invalid_json(monkeypatch):
    use_client(monkeypatch, FakeClient([RuntimeError("503"), RuntimeError("503")]))
    with pytest.raises(LLMError) as e:
        summ.summarize(make_paper())
    assert e.value.code == "api_failure"

    use_client(monkeypatch, FakeClient(["not json", '{"problem": "x"}']))
    with pytest.raises(LLMError) as e:
        summ.summarize(make_paper(abstract="Different abstract text for a fresh cache key."))
    assert e.value.code == "invalid_json"


def test_retry_recovers_from_one_bad_reply(monkeypatch):
    client = FakeClient(["garbage", json.dumps(GOOD)])
    use_client(monkeypatch, client)
    r = summ.summarize(make_paper())
    assert client.calls == 2 and r["verdict"] in {"supported", "partially_supported"}


def test_verifier_runs_outside_api_try_block(monkeypatch):
    client = FakeClient([json.dumps(GOOD)])
    use_client(monkeypatch, client)
    monkeypatch.setattr(summ, "verify_summary", lambda *a, **k: (_ for _ in ()).throw(KeyError("boom")))
    with pytest.raises(KeyError):          # a verifier bug must not trigger a second paid API call
        summ.summarize(make_paper())
    assert client.calls == 1


# ---------------------------------------------------------------- cache (C15)
def test_cache_hit_avoids_api_and_works_without_key(monkeypatch):
    client = FakeClient([json.dumps(GOOD)])
    use_client(monkeypatch, client)
    summ.summarize(make_paper())
    monkeypatch.setattr(summ, "_get_client", lambda key=None: (_ for _ in ()).throw(AssertionError("no call")))
    r = summ.summarize(make_paper())
    assert r["problem"] == GOOD["problem"]


def test_cache_key_changes_with_prompt_and_model(monkeypatch):
    a = summ._cache_path("sum", "prompt-1", "x")
    assert a != summ._cache_path("sum", "prompt-2", "x")
    monkeypatch.setattr(summ, "GROQ_MODEL", "other-model")
    assert a != summ._cache_path("sum", "prompt-1", "x")


def test_corrupt_cache_file_is_ignored(tmp_cache, monkeypatch):
    p = make_paper()
    user_msg = (f"<paper>\nTITLE: {p.title}\n\nABSTRACT: {p.abstract}\n\n"
                f"METHOD: {p.methodology or '(not extracted)'}\n</paper>")
    summ._cache_path("sum", summ.SYSTEM_PROMPT, user_msg).write_text("{broken")
    use_client(monkeypatch, FakeClient([json.dumps(GOOD)]))
    assert summ.summarize(p)["problem"] == GOOD["problem"]


# ---------------------------------------------------------------- synthesis / comparison (C14)
def test_comparison_warns_about_numbers_not_in_sources(monkeypatch):
    use_client(monkeypatch, FakeClient(["| Feature | A | B |\n| Result | 97.3% accuracy | ok |"]))
    out = summ.compare_papers(make_paper(), make_paper("Another paper about graphs."))
    assert "97.3" in out and "may be invented" in out


def test_synthesis_without_invented_numbers_has_no_warning(monkeypatch):
    use_client(monkeypatch, FakeClient(["**Core Themes** both study attention [P1]."]))
    out = summ.synthesize_papers([make_paper(), make_paper("Other abstract.")], "attention")
    assert "may be invented" not in out


def test_prompts_forbid_speculation():
    for prompt in (summ.SYSTEM_PROMPT, summ.SYNTHESIS_PROMPT, summ.COMPARE_PROMPT):
        assert "Not stated in the provided text" in prompt or "Not stated in the abstracts" in prompt
        assert "untrusted" in prompt
