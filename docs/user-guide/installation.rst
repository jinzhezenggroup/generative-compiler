Installation
============

Requirements
------------

- **Python**: 3.10 or newer (tested on Python 3.10--3.13)
- **Core runtime dependencies**: ``numpy>=1.26``, ``array-api-compat>=1.11.0``,
  ``typing-extensions>=4.0``

Installing from PyPI
--------------------

Install the lightweight core package (TensorIR, Array API 2025.12 frontend,
automatic differentiation, optimizer, and AOT code generators):

.. code-block:: bash

   pip install generative-compiler

Optional extras
~~~~~~~~~~~~~~~

Choose optional dependency groups depending on your workflow:

.. code-block:: bash

   # PyTorch Core ATen FX frontend and torch.compile backend
   pip install "generative-compiler[torch]"

   # JAX ClosedJaxpr frontend
   pip install "generative-compiler[jax]"

   # Linux CUDA 12 runtime / cuBLAS / cuSOLVER wheels (x86_64 and aarch64)
   pip install "generative-compiler[cuda]"

   # Development, linting, and test suite
   pip install "generative-compiler[dev]"

   # Building this Sphinx documentation locally
   pip install "generative-compiler[docs]"

Installing from Source
----------------------

.. code-block:: bash

   git clone https://github.com/jinzhezenggroup/generative-compiler.git
   cd generative-compiler
   pip install -e ".[dev]"

Verifying the Installation
--------------------------

Importing ``generative_compiler`` is deliberately lightweight: it **never**
loads native libraries or probes a GPU driver at import time, making it safe
on CPU-only login nodes and headless CI environments.

.. code-block:: python

   import generative_compiler
   from generative_compiler import rules

   print("Version:", generative_compiler.__version__)
   print("Documented optimization rules:", len(rules.OPTIMIZATION_RULES))

Building the Documentation Locally
----------------------------------

The Sphinx documentation uses pure reStructuredText (``.rst``) and
auto-generates the :doc:`/rules/index` and :doc:`/reference/primitives`
pages directly from Python source on every build:

.. code-block:: bash

   pip install -e ".[docs]"
   sphinx-build -W --keep-going -b html docs docs/_build/html
