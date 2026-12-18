"""Keep the parameter documentation in sync with the code.

The estimators forward **kwargs to BoostParams, and the parameter reference
lives in three places that can drift apart: BoostParams (the source of truth),
the structured _PARAM_GROUPS used to render docstrings, and the table in
docs/parameters.md. These tests fail if any of them disagree.
"""

import ast
import re
from pathlib import Path

from yabt.boosting import BoostParams
from yabt.sklearn_api import (
    YABTClassifier,
    YABTMultiTaskRegressor,
    YABTRegressor,
    _EXTRA_PARAMS,
    _MULTITASK_PARAMS,
    _PARAM_GROUPS,
)

PARAM_DOC = Path(__file__).resolve().parent.parent / "docs" / "parameters.md"

# The cat_*/svd_*/validation_fraction params live on the estimator, not on
# BoostParams (see sklearn_api._EXTRA_PARAMS).
ALL_PARAMS = {f.name for f in BoostParams.__dataclass_fields__.values()} | set(_EXTRA_PARAMS)


def _flat_groups():
    for group in _PARAM_GROUPS:
        yield from group


def _default_token(sig: str) -> str:
    """'float, default=1e-3' -> '1e-3'; 'str, default=\"auto\"' -> '\"auto\"'."""
    return sig.split("default=")[1]


def test_param_groups_cover_boostparams_exactly():
    names = [name for name, _, _ in _flat_groups()]
    assert len(names) == len(set(names)), "duplicate parameter in _PARAM_GROUPS"
    assert set(names) == ALL_PARAMS


def test_param_group_defaults_match_actual_defaults():
    actual = {f.name: f.default for f in BoostParams.__dataclass_fields__.values()}
    actual.update(_EXTRA_PARAMS)
    for name, sig, _ in _flat_groups():
        documented = ast.literal_eval(_default_token(sig))
        assert documented == actual[name], (
            f"{name}: docstring default {documented!r} != actual {actual[name]!r}"
        )


def test_multitask_params_are_a_valid_subset():
    assert _MULTITASK_PARAMS <= ALL_PARAMS


def _doc_param_names(cls) -> set[str]:
    return set(re.findall(r"^    ([a-z0-9_]+) :", cls.__doc__, re.M))


def test_full_estimators_document_every_param():
    for cls in (YABTClassifier, YABTRegressor):
        assert _doc_param_names(cls) == ALL_PARAMS


def test_multitask_docstring_lists_only_honored_params():
    assert _doc_param_names(YABTMultiTaskRegressor) == set(_MULTITASK_PARAMS)


def test_param_doc_table_matches_param_groups():
    table = PARAM_DOC.read_text()

    rows = set(re.findall(r"^\| `([a-z0-9_]+)` \|", table, re.M))
    assert rows == ALL_PARAMS, "docs/parameters.md param set differs from the code"

    for name, sig, desc in _flat_groups():
        default = _default_token(sig)
        desc_md = " ".join(desc.split("\n")).replace("``", "`")
        expected = f"| `{name}` | `{default}` | {desc_md} |"
        assert expected in table, (
            f"docs/parameters.md row out of sync for {name!r}:\n{expected}"
        )
