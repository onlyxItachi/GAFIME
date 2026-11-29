"""GAFIME heterogeneous hardware benchmark and architectural characterization framework.

This package provides a reusable, standard-library-first experiment driver,
hardware and memory-architecture probe, statistical analyzer, kernel-level
telemetry collector, Google Drive checkpointing layer, and deterministic
Google Colab notebook generator.

Design invariant: importing this package MUST NOT import ``gafime``, ``numpy``,
or any GPU runtime library so fresh-process benchmark workers always measure
clean import, payload discovery, and runtime initialization boundaries.
"""

from __future__ import annotations

__all__ = ["FRAMEWORK_VERSION", "SCHEMA_VERSION"]

FRAMEWORK_VERSION = "1.0.0-prep.1"
SCHEMA_VERSION = "gafime.heterogeneous-characterization.v1"
