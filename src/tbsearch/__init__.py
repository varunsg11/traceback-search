"""Traceback-aware retrieval of Python bug reports (CSCE 670 prototype).

Pipeline: crawl -> tbparse -> index -> rank (similarity + fusion) -> fixlink -> app.
evaluate runs the duplicate-pair evaluation over the same pieces.
"""
# Package layout written with help from Claude (AI assistant).
