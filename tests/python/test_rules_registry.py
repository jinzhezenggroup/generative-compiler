"""Contract tests keeping the optimization rules registry in sync with code."""

from __future__ import annotations

import importlib
import re
import subprocess
import sys
from pathlib import Path

import pytest
from generative_compiler import rules
from generative_compiler.tensor.affine_passes import AFFINE_SCHEDULE_PASSES
from generative_compiler.tensor.materialization import RULES as MATERIALIZATION_RULES
from generative_compiler.tensor.optimize import PASSES as TENSOR_PASSES

_CODE_RE = re.compile(r"^[A-Z]{3}\d{3}$")
_KEBAB_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def test_rule_codes_names_and_categories_are_valid_and_unique() -> None:
    category_prefixes = {cat.prefix for cat in rules.RULE_CATEGORIES}
    assert len(category_prefixes) == len(rules.RULE_CATEGORIES)

    codes: set[str] = set()
    names: set[str] = set()
    for rule in rules.OPTIMIZATION_RULES:
        assert _CODE_RE.match(rule.code), f"invalid rule code: {rule.code}"
        assert rule.code[:3] == rule.category
        assert rule.category in category_prefixes
        assert _KEBAB_RE.match(rule.name), f"invalid rule name: {rule.name}"
        assert rule.code not in codes, f"duplicate rule code: {rule.code}"
        assert rule.name not in names, f"duplicate rule name: {rule.name}"
        codes.add(rule.code)
        names.add(rule.name)

        # Every documentation field must be populated for Sphinx generation.
        for field_name in (
            "pass_name",
            "source",
            "summary",
            "what_it_does",
            "why_it_helps",
            "safety_and_invariants",
            "example_before",
            "example_after",
            "controls",
        ):
            value = getattr(rule, field_name)
            assert isinstance(value, str) and value.strip(), (
                f"{rule.code}.{field_name} must be a non-empty string"
            )
        assert rule.backends, f"{rule.code}.backends must be non-empty"
        assert rule.scope in ("general", "domain-pattern"), (
            f"{rule.code}.scope must be 'general' or 'domain-pattern', got {rule.scope!r}"
        )

    # Related rule codes must resolve to real active rules.
    for rule in rules.OPTIMIZATION_RULES:
        for rel in rule.related:
            assert rel in codes, f"{rule.code} references unknown related rule {rel}"

    # Ruff-style rule redirects must be valid, unique, non-colliding, and non-chaining.
    redirect_codes: set[str] = set()
    redirect_names: set[str] = set()
    legacy_names = {
        legacy for rule in rules.OPTIMIZATION_RULES for legacy in rule.legacy_names
    }
    for redir in rules.RULE_REDIRECTS:
        assert _CODE_RE.match(redir.code), f"invalid redirect code: {redir.code}"
        assert _KEBAB_RE.match(redir.name), f"invalid redirect name: {redir.name}"
        assert redir.code not in codes, (
            f"redirect {redir.code} collides with active rule"
        )
        assert redir.name not in names and redir.name not in legacy_names, (
            f"redirect name {redir.name} collides with active rule"
        )
        assert redir.code not in redirect_codes, f"duplicate redirect {redir.code}"
        assert redir.name not in redirect_names, f"duplicate redirect name {redir.name}"
        assert redir.target in codes, (
            f"redirect {redir.code} targets unknown or non-canonical rule {redir.target}"
        )
        assert redir.reason.strip(), (
            f"redirect {redir.code} must have a non-empty reason"
        )
        redirect_codes.add(redir.code)
        redirect_names.add(redir.name)


def test_every_rule_source_resolves_to_live_symbol() -> None:
    """Prevent documentation drift by importing every declared source symbol."""
    for rule in rules.OPTIMIZATION_RULES:
        assert ":" in rule.source, f"{rule.code} source must use 'module:symbol'"
        module = importlib.import_module(rule.module_path)
        assert hasattr(module, rule.symbol_name), (
            f"{rule.code} references missing symbol {rule.source}"
        )


def test_core_and_affine_passes_have_documented_rules() -> None:
    """Every declared optimizer and affine schedule pass must be documented."""
    for pass_name in TENSOR_PASSES:
        assert rules.rules_for_pass(pass_name), (
            f"TensorIR pass {pass_name!r} is missing from generative_compiler.rules"
        )
    for stage_name in AFFINE_SCHEDULE_PASSES:
        assert rules.rules_for_pass(stage_name), (
            f"Affine pass {stage_name!r} is missing from generative_compiler.rules"
        )
    for mat_rule in MATERIALIZATION_RULES:
        assert rules.rules_for_pass(mat_rule), (
            f"Materialization rule {mat_rule!r} is missing from generative_compiler.rules"
        )
    for prog_stage in ("effect_aware_gvn", "effect_aware_dce"):
        assert rules.rules_for_pass(prog_stage), (
            f"ProgramIR stage {prog_stage!r} is missing from generative_compiler.rules"
        )


def test_lookup_and_filter_helpers() -> None:
    r = rules.get_rule("OPT004")
    assert r.name == "algebraic-identity-canonicalization"
    assert rules.get_rule("opt004") is r
    assert rules.get_rule("algebraic-identity-canonicalization") is r

    # Ruff-style transparent redirects resolve legacy codes and names to canonical rules.
    assert rules.get_rule("OPT005") is r
    assert rules.get_rule("opt005") is r
    assert rules.get_rule("exact-pow2-reciprocal") is r
    assert rules.resolve_rule_code("OPT005") == "OPT004"
    redir = rules.get_redirect("OPT005")
    assert redir is not None and redir.target == "OPT004"
    assert rules.get_redirect("exact-pow2-reciprocal") is redir
    assert rules.get_redirect("OPT004") is None
    assert any(item.code == "OPT005" for item in rules.redirects_for_rule("OPT004"))

    # Legacy canonical names & cross-category redirects resolve seamlessly.
    assert rules.get_rule("OPT002") is rules.get_rule("OPT003")
    assert rules.get_rule("AFF001") is rules.get_rule("OPT007")
    assert rules.get_rule("FUS006") is rules.get_rule("FUS005")
    assert rules.get_rule("FUS007") is rules.get_rule("FUS005")
    assert rules.get_rule("factorized-csr-edge-fusion") is rules.get_rule("FUS005")
    assert rules.get_rule("SAD003") is rules.get_rule("SAD001")
    assert rules.get_rule("SAD013") is rules.get_rule("SAD001")
    assert rules.get_rule("logsumexp-softmax-derivative") is rules.get_rule("SAD001")
    assert rules.get_rule("SAD007") is rules.get_rule("SAD005")
    assert rules.get_rule("SAD008") is rules.get_rule("SAD005")
    assert rules.get_rule("safe-euclidean-norm-derivative") is rules.get_rule("SAD005")

    with pytest.raises(KeyError):
        rules.get_rule("NOPE999")

    assert rules.get_category("opt").prefix == "OPT"
    with pytest.raises(KeyError):
        rules.get_category("ZZZ")

    exact_opt = rules.list_rules(category="OPT", semantics="bit-exact")
    assert exact_opt
    assert all(
        item.category == "OPT" and item.semantics == "bit-exact" for item in exact_opt
    )

    cuda_rules = rules.list_rules(backend="cuda")
    assert all("all" in item.backends or "cuda" in item.backends for item in cuda_rules)

    general_rules = rules.list_rules(scope="general")
    domain_rules = rules.list_rules(scope="domain-pattern")
    assert general_rules and domain_rules
    assert len(general_rules) + len(domain_rules) == len(rules.OPTIMIZATION_RULES)
    assert {r.code for r in domain_rules} == {"FUS005"}
    assert rules.get_rule("ALG009").module_path == "generative_compiler.tensor.optimize"
    assert rules.get_rule("ALG010").module_path == "generative_compiler.tensor.optimize"
    assert rules.get_rule("FUS008").scope == "general"


def test_view_canonicalization_eliminates_identity_transpose() -> None:
    """OPT002 folded into OPT003: view_canonicalization alone removes identity transposes."""
    from generative_compiler.tensor import (
        Index,
        IndexSpace,
        Program,
        TensorSpec,
        input_tensor,
        transpose,
    )
    from generative_compiler.tensor.optimize import rewrite

    i = Index("i", IndexSpace("n", "batch", 4))
    j = Index("j", IndexSpace("d", "matrix", 3))
    x = input_tensor("x", TensorSpec((i, j), dtype="float32", role="input"))
    id_tr = transpose(x, (0, 1))
    prog = Program({"y": id_tr})
    rewritten = rewrite(prog, "view_canonicalization")
    assert rewritten.outputs["y"] is x
    # Legacy standalone pass name remains backwards-compatible.
    assert rewrite(prog, "identity_transposes").outputs["y"] is x


def test_rules_module_import_is_dependency_light() -> None:
    """Importing generative_compiler.rules must not pull in NumPy or Torch."""
    root = Path(__file__).resolve().parents[2]
    code = (
        "import sys\n"
        "import generative_compiler.rules as r\n"
        "assert 'numpy' not in sys.modules\n"
        "assert 'torch' not in sys.modules\n"
        "assert len(r.OPTIMIZATION_RULES) > 0\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env={"PYTHONPATH": str(root / "python")},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr


def test_no_extra_markdown_docs_outside_readme() -> None:
    """Ensure Sphinx documentation stays pure reStructuredText (only README.md)."""
    root = Path(__file__).resolve().parents[2]
    docs_md = list((root / "docs").rglob("*.md"))
    assert docs_md == [], f"Unexpected Markdown files in docs/: {docs_md}"


def test_all_rule_diagrams_render_valid_svg() -> None:
    """Verify every active optimization rule and the pipeline map render valid SVG XML."""
    import importlib.util
    import xml.etree.ElementTree as ET

    root = Path(__file__).resolve().parents[2]
    mod_path = root / "docs" / "_ext" / "rule_diagrams.py"
    spec = importlib.util.spec_from_file_location("_test_rule_diagrams", mod_path)
    assert spec is not None and spec.loader is not None
    rule_diagrams = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = rule_diagrams
    spec.loader.exec_module(rule_diagrams)

    counts = {
        cat.prefix: len(rules.rules_by_category(cat.prefix))
        for cat in rules.RULE_CATEGORIES
    }
    overview_svg = rule_diagrams.render_pipeline_overview_svg(
        rules.RULE_CATEGORIES, counts
    )
    overview_root = ET.fromstring(overview_svg)
    assert overview_root.tag.endswith("svg")

    for rule in rules.OPTIMIZATION_RULES:
        assert rule.code in rule_diagrams._RULE_DIAGRAMS, (
            f"Missing tailored SVG diagram for rule {rule.code}"
        )
        svg_text = rule_diagrams.render_rule_diagram_svg(rule)
        parsed = ET.fromstring(svg_text)
        assert parsed.tag.endswith("svg")
        assert rule.code in svg_text
