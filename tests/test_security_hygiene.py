"""Pre-publication security, privacy, licensing, and hygiene audit tests.

Scans EVERY file in the repository (excluding .git, __pycache__, .pytest_cache)
to enforce zero leaked secrets, zero personal usernames or local paths, zero
prohibited binaries/PDFs/.env files, valid MIT LICENSE, strict .gitignore,
explicit Independent/Unofficial attribution with BibTeX in README.md, and
README-vs-JSON numerical consistency.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Build sensitive patterns dynamically so this test file never embeds raw secrets/paths
_SECRET_PATTERNS = {
    "github_classic_pat": re.compile(r"\b" + "gh" + r"[pousr]_[A-Za-z0-9]{20,}"),
    "github_fine_pat": re.compile(r"\b" + "github_" + r"pat_[A-Za-z0-9_]{20,}"),
    "google_api_key": re.compile(r"AI" + r"za[0-9A-Za-z\-_]{35}"),
    "openai_anthropic_key": re.compile(r"\b" + "sk" + r"-[A-Za-z0-9\-_]{20,}"),
    "slack_token": re.compile(r"\b" + "xox" + r"[baprs]-[A-Za-z0-9\-]{10,}"),
    "aws_access_key": re.compile(r"\b" + "AK" + r"IA[0-9A-Z]{16}\b"),
    "private_key_block": re.compile("BEGIN " + r"(RSA |EC |DSA |OPENSSH )?" + "PRIVATE KEY"),
    "bearer_token": re.compile(r"Bearer\s+[A-Za-z0-9\-_\.=]{24,}"),
    "openalex_or_generic_api_key_assign": re.compile(
        r"(?i)(OPENALEX_API_KEY|OPENAI_API_KEY|ANTHROPIC_API_KEY|GEMINI_API_KEY|GH_TOKEN|GITHUB_TOKEN)\s*=\s*['\"]?[A-Za-z0-9_\-]{12,}"
    ),
}

_LOCAL_PATH_AND_PII_PATTERNS = {
    "macos_users_path": re.compile("/Us" + "ers/"),
    "linux_home_path": re.compile("/ho" + "me/[A-Za-z0-9._-]+/"),
    "windows_users_path": re.compile(r"C:" + r"[\\/]Us" + r"ers[\\/]"),
    "personal_handle_1": re.compile("hepbe" + "arda", re.IGNORECASE),
    "personal_handle_2": re.compile("arda" + "hepbektas", re.IGNORECASE),
}

_EXCLUDED_DIRS = {".git", "__pycache__", ".pytest_cache"}
_FORBIDDEN_SUFFIXES = {".pdf", ".key", ".pem", ".p12", ".pfx"}


def _iter_repo_files() -> list[Path]:
    files: list[Path] = []
    for p in sorted(REPO_ROOT.rglob("*")):
        if any(part in _EXCLUDED_DIRS for part in p.parts):
            continue
        if p.is_file():
            files.append(p)
    return files


def test_zero_forbidden_files_and_binaries() -> None:
    """Repository must contain zero .env, .pdf, .key/.pem, or .licenses files."""
    violations: list[str] = []
    for p in _iter_repo_files():
        rel = str(p.relative_to(REPO_ROOT))
        if p.name == ".env" or (p.name.startswith(".env.") and p.name != ".env.example"):
            violations.append(f"env file: {rel}")
        if p.suffix.lower() in _FORBIDDEN_SUFFIXES:
            violations.append(f"forbidden suffix: {rel}")
        if ".licenses" in p.parts or p.name == ".licenses":
            violations.append(f"forbidden .licenses artifact: {rel}")
    assert violations == [], f"Forbidden files found in repo: {violations}"


def test_zero_secrets_tokens_or_api_keys_in_all_files() -> None:
    """Every file in the repository must be free of API keys, OAuth tokens, and private keys."""
    hits: list[tuple[str, str, str]] = []
    for p in _iter_repo_files():
        rel = str(p.relative_to(REPO_ROOT))
        text = p.read_bytes().decode("utf-8", errors="ignore")
        for name, pat in _SECRET_PATTERNS.items():
            for match in pat.finditer(text):
                hits.append((rel, name, match.group(0)[:40]))
    assert hits == [], f"Secret/token matches found: {hits}"


def test_zero_personal_usernames_or_local_paths_in_all_files() -> None:
    """Every file in the repository must be free of local filesystem paths and personal usernames."""
    hits: list[tuple[str, str, str]] = []
    for p in _iter_repo_files():
        rel = str(p.relative_to(REPO_ROOT))
        text = p.read_bytes().decode("utf-8", errors="ignore")
        for name, pat in _LOCAL_PATH_AND_PII_PATTERNS.items():
            for match in pat.finditer(text):
                hits.append((rel, name, match.group(0)[:40]))
    assert hits == [], f"Personal username or local path leaks found: {hits}"


def test_license_gitignore_and_readme_attribution_hygiene() -> None:
    """Verify valid MIT LICENSE, strict .gitignore rules, and README attribution + BibTeX + links."""
    # 1. Valid MIT LICENSE
    license_path = REPO_ROOT / "LICENSE"
    assert license_path.is_file()
    lic_text = license_path.read_text(encoding="utf-8")
    assert "MIT License" in lic_text
    assert "Permission is hereby granted, free of charge" in lic_text

    # 2. Strict .gitignore
    gi_path = REPO_ROOT / ".gitignore"
    assert gi_path.is_file()
    gi_lines = {ln.strip() for ln in gi_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
    for required_rule in (".env", "*.key", "*.pem", "*.pdf", ".licenses/"):
        assert required_rule in gi_lines, f".gitignore missing required rule: {required_rule}"

    # 3. README attribution, BibTeX, and valid relative file/image links
    readme_path = REPO_ROOT / "README.md"
    assert readme_path.is_file()
    readme = readme_path.read_text(encoding="utf-8")
    assert "Independent" in readme and "Unofficial" in readme
    assert "2611.02543" in readme
    assert "```bibtex" in readme and "eprint" in readme

    links = re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", readme)
    assert len(links) >= 6
    missing_targets = [
        target for target in links
        if not target.startswith(("http://", "https://", "#"))
        and not (REPO_ROOT / target).exists()
    ]
    assert missing_targets == [], f"Broken local links in README.md: {missing_targets}"


def test_committed_results_json_integrity_and_readme_consistency() -> None:
    """Committed reproduction_summary.json must be finite, 12/12 PASS, and match README goodput table."""
    summary_path = REPO_ROOT / "results" / "reproduction_summary.json"
    assert summary_path.is_file()
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    # Recursive finite-number check (no NaN / Inf)
    def _assert_finite(obj: object, path: str = "$") -> None:
        if isinstance(obj, float):
            assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _assert_finite(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                _assert_finite(v, f"{path}[{idx}]")

    _assert_finite(data)

    # All 12 claims passed
    scorecard = data["scorecard"]
    assert len(scorecard) == 12
    assert all(bool(r["passed"]) for r in scorecard), f"Failed claims: {[r['id'] for r in scorecard if not r['passed']]}"

    # Every cell in README 7-System Goodput table must match reproduction_summary.json exactly (to 0.1)
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    sc_labels = {
        "1P3D_default": "**`1P3D` default (`2x` host)**",
        "1P3D_tools3x": "**`1P3D` tools `3x` (`2x` host)**",
        "1P3D_GPU_only": "**`1P3D` GPU-only**",
        "1P1D_default": "**`1P1D` default (`2x` host)**",
        "1P1D_tools3x": "**`1P1D` tools `3x` (`2x` host)**",
        "1P1D_GPU_only": "**`1P1D` GPU-only**",
    }
    pol_cols = ["HiCache", "CONCUR", "ThunderAgent", "Continuum", "Crossflow", "Composition", "BASIN-Arrival", "BASIN"]
    m6 = data["exp4"]["main6"]
    for sc, label in sc_labels.items():
        row_line = next((ln for ln in readme.splitlines() if label in ln), None)
        assert row_line is not None, f"Missing README table row for {sc}"
        cells = [c.strip().replace("*", "") for c in row_line.strip("|").split("|")]
        pdict = m6[sc]
        expected_vals = [f"{pdict[p]['mean_goodput']:.1f}" for p in pol_cols]
        assert cells[1:9] == expected_vals, f"README mismatch for {sc}: {cells[1:9]} vs {expected_vals}"
        best_base = max(pdict[p]["mean_goodput"] for p in pol_cols if p not in ("BASIN", "BASIN-Arrival"))
        expected_ratio = f"{pdict['BASIN']['mean_goodput'] / best_base:.2f}×"
        assert cells[9] == expected_ratio, f"README ratio mismatch for {sc}: {cells[9]} vs {expected_ratio}"
