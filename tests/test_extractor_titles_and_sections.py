from src.config import METHOD_END_EXTRA, SECTION_END_ALWAYS, SECTION_HEADINGS
from src.extractor import (
    _find_section, _guess_title, _looks_like_authors, fix_spaced_small_caps, normalize_text,
)


def blk(text, size=10.0, bold=False):
    return {"text": text, "size": size, "bold": bold}


# ---------------------------------------------------------------- C7 normalisation
def test_ligatures_are_expanded():
    assert normalize_text("Person Re-Identiﬁcation eﬃcient") == "Person Re-Identification efficient"


def test_broken_diacritics_are_repaired():
    assert normalize_text("Nathana¨el Carraz") == "Nathanaël Carraz"
    assert normalize_text("Universit´e d’Ant") .startswith("Université")
    assert normalize_text("Izzeddin G¨ur") == "Izzeddin Gür"


# ---------------------------------------------------------------- C4 titles
def test_spaced_small_caps_fixed():
    raw = "T RAIN S HORT , T EST L ONG : A TTENTION WITH L INEAR B IASES E NABLES I NPUT L ENGTH E XTRAPOLATION"
    assert fix_spaced_small_caps(raw) == \
        "TRAIN SHORT, TEST LONG: ATTENTION WITH LINEAR BIASES ENABLES INPUT LENGTH EXTRAPOLATION"


def test_normal_all_caps_title_untouched():
    t = "A SURVEY ON ATTENTION IN VISION MODELS"
    assert fix_spaced_small_caps(t) == t


def test_author_and_affiliation_lines_detected():
    assert _looks_like_authors("Sungho Jeon 1 ∗ , Ching-Feng Yeh 2 , Hakan Inan 2")
    assert _looks_like_authors("Wanrong Zhu 1 , Zhiting Hu 2 , 3 , Eric P. Xing 2 , 3")
    assert _looks_like_authors("Division of Speech, Music and Hearing, KTH Royal Institute of Technology")
    assert _looks_like_authors("On Tai Wu, Frodo Kin Sun Chan, Zunhao Zhang, Yan Nei Law")
    assert not _looks_like_authors("Attention Bottlenecks for Multimodal Fusion")


def test_title_skips_author_line_even_if_largest():
    blocks = [
        blk("Published as a conference paper at ICLR 2022", 9),
        blk("Sungho Jeon 1 ∗ , Ching-Feng Yeh 2 , Hakan Inan 2", 18),
        blk("Attention or Convolution: Transformer Encoders", 16, True),
        blk("in Speech Recognition", 16, True),
        blk("Abstract", 11, True),
    ]
    assert _guess_title(blocks) == "Attention or Convolution: Transformer Encoders in Speech Recognition"


def test_title_extends_backwards_over_same_size_lines():
    blocks = [
        blk("Attention is not all you need:", 17.2, True),
        blk("pure attention loses rank doubly exponentially with depth", 17.2, True),
        blk("Yihe Dong 1 , Jean-Baptiste Cordonnier 2", 11),
    ]
    # the largest-then-longest line is the 2nd; backward extension must recover line 1
    assert _guess_title(blocks) == \
        "Attention is not all you need: pure attention loses rank doubly exponentially with depth"


def test_title_not_taken_from_long_body_sentence():
    blocks = [blk("of text mining " + "word " * 60, 12)]
    assert _guess_title(blocks) == ""


# ---------------------------------------------------------------- C5 methodology
def _method(blocks):
    return _find_section(blocks, SECTION_HEADINGS["methodology"],
                         end_exact=SECTION_END_ALWAYS + METHOD_END_EXTRA, strict_start=True)


def test_methodology_stops_at_experiments_and_references():
    blocks = [blk("3 Method", 11, True), blk("We define the model."), blk("4 Experiments", 11, True),
              blk("We train on X.")]
    assert _method(blocks) == "We define the model."


def test_methodology_not_started_from_bibliography():
    body = [blk(f"line {i}") for i in range(30)]
    refs = [blk("References", 11, True), blk("Methods for X. In Proceedings of ACL, 2014."),
            blk("Approach to Y. arXiv preprint 2016.")]
    assert _method(body + refs) == ""


def test_methodology_prefix_match_needs_heading_style():
    blocks = [blk("Methods for X are many and varied"), blk("some body text")]  # plain body line
    assert _method(blocks) == ""
    blocks = [blk("Methods and Materials", 11, True), blk("body text here")]
    assert _method(blocks) == "body text here"


# ---------------------------------------------------------------- C6 inline abstracts
def test_inline_abstract_same_line_is_kept():
    blocks = [blk("Abstract: We study X in depth."), blk("More abstract text."), blk("1 Introduction", 11, True)]
    out = _find_section(blocks, SECTION_HEADINGS["abstract"], stop_at_abstract_end=True)
    assert out == "We study X in depth. More abstract text."


def test_inline_abstract_long_line():
    long_line = "Abstract—" + "We study a very interesting problem and propose a solution. " * 3
    blocks = [blk(long_line), blk("Index Terms—attention"), blk("I. INTRODUCTION")]
    out = _find_section(blocks, SECTION_HEADINGS["abstract"], stop_at_abstract_end=True)
    assert out.startswith("We study a very interesting problem") and "Index Terms" not in out
