# Configuration file for the Sphinx documentation builder.
# https://www.sphinx-doc.org/en/master/usage/configuration.html
#
# Build locally with:
#     uv sync --group docs
#     uv run sphinx-build -b html docs docs/_build/html

import os
import sys
from importlib.metadata import PackageNotFoundError, version as _pkg_version

# Prefer the installed package (uv sync installs it in editable mode), but fall
# back to the source tree so a bare `sphinx-build` from a checkout still works.
sys.path.insert(0, os.path.abspath("../src"))


# -- Project information -----------------------------------------------------

project = "stare_pet"
author = "Betsy Bartlett, Mike Schmidt, Francesca Zanderigo"
copyright = "2021-2026, Mike Schmidt"

# Single source of truth for the version is pyproject.toml.
try:
    release = _pkg_version("stare_pet")
except PackageNotFoundError:
    release = "unknown"
version = ".".join(release.split(".")[:2])


# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",  # the code uses NumPy-style docstrings
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinxarg.ext",
]

root_doc = "index"
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# -- autodoc / autosummary ---------------------------------------------------

autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
}
autodoc_member_order = "bysource"
autodoc_typehints = "description"

napoleon_google_docstring = False
napoleon_numpy_docstring = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}


# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_rtd_theme"
html_title = f"STARE {release}"
