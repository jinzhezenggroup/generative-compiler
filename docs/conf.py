"""Sphinx configuration for Generative Compiler documentation."""

from __future__ import annotations

import os
import sys
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent
REPO_ROOT = DOCS_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(DOCS_DIR / "_ext"))

import generative_compiler  # noqa: E402

# -- Project information -----------------------------------------------------

project = "Generative Compiler"
author = "Jinzhe Zeng Group"
copyright = "2026, Jinzhe Zeng Group"
release = generative_compiler.__version__
version = generative_compiler.__version__

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "compiler_docgen",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# Pure reStructuredText documentation (no extra Markdown docs besides README.md).
source_suffix = {".rst": "restructuredtext"}
root_doc = "index"

# -- Autodoc & Napoleon ------------------------------------------------------

autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
    "member-order": "bysource",
}
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented"
autodoc_mock_imports = ["numpy", "torch", "jax"]

napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_use_ivar = True
napoleon_use_param = True
napoleon_use_rtype = True

# -- Intersphinx -------------------------------------------------------------

# Disable external network fetches when offline (e.g., air-gapped CI/local checks)
# while keeping cross-references active on Read the Docs.
intersphinx_mapping = (
    {}
    if os.environ.get("SPHINX_OFFLINE")
    else {
        "python": ("https://docs.python.org/3", None),
        "numpy": ("https://numpy.org/doc/stable/", None),
    }
)
intersphinx_timeout = 10

# -- HTML output -------------------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_title = "Generative Compiler"
html_static_path = ["_static"]
html_css_files = ["custom.css"]

html_theme_options = {
    "github_url": "https://github.com/jinzhezenggroup/generative-compiler",
    "show_nav_level": 2,
    "navigation_depth": 3,
    "show_toc_level": 2,
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "secondary_sidebar_items": ["page-toc", "edit-this-page"],
    "use_edit_page_button": True,
}

html_context = {
    "github_user": "jinzhezenggroup",
    "github_repo": "generative-compiler",
    "github_version": "main",
    "doc_path": "docs",
}
