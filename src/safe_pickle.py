"""Restricted unpickler for the index artifacts (security, issue on pickle deserialization).

Plain pickle.load executes arbitrary code from the file. This loader only resolves
the small set of classes the index legitimately contains and refuses everything else
(os.system, subprocess, eval, ...). It does NOT make an untrusted artifact safe to
use in general - keep artifacts from trusted sources and keep the checksum manifest.
"""
import importlib
import pickle

_BUILTINS_OK = {"set", "frozenset", "dict", "list", "tuple", "int", "float", "complex",
                "str", "bytes", "bytearray", "slice", "range", "bool", "object"}
_NUMPY_HELPERS = {
    "numpy.core.multiarray": {"_reconstruct", "scalar"},
    "numpy._core.multiarray": {"_reconstruct", "scalar"},
    "numpy.core.numeric": {"_frombuffer"},
    "numpy._core.numeric": {"_frombuffer"},
}
_EXACT = {("src.extractor", "Paper"), ("collections", "OrderedDict"),
          ("collections", "defaultdict"), ("_codecs", "encode")}


class UnsafePickleError(pickle.UnpicklingError):
    pass


def _is_class(module: str, name: str) -> bool:
    try:
        return isinstance(getattr(importlib.import_module(module), name), type)
    except Exception:
        return False


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        ok = False
        if module == "builtins":
            ok = name in _BUILTINS_OK
        elif (module, name) in _EXACT:
            ok = True
        elif name in _NUMPY_HELPERS.get(module, ()):
            ok = True
        elif module == "numpy" or module.startswith(("scipy.sparse", "sklearn.", "rank_bm25")):
            ok = _is_class(module, name)           # classes only, never functions
        if not ok:
            raise UnsafePickleError(
                f"blocked unpickling of {module}.{name}; rebuild the index with "
                f"`python -m src.indexer` if this file is legitimate")
        return super().find_class(module, name)


def load_pickle(path):
    with open(path, "rb") as f:
        return _RestrictedUnpickler(f).load()
