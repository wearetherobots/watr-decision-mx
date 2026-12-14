"""WATR Decision MX — open, Jev-compatible decision model for Mexican Spanish (es-MX).

A decision model reads a STATE (text or JSON) and typed QUESTIONS and returns a calibrated
probability for every option in a single forward pass, without generating text.
Question types follow the System One schema: ``noul`` (yes/no), ``choice`` (one of named
options) and ``score`` (ordered levels, lowest first).
"""

__version__ = "0.1.4"
