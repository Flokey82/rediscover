"""Rediscover Social — Ancient & Medieval Correspondence, Signed Social Graphs & Gossip Analysis.

Shares core infrastructure (`LLMRouter`, `JobManager`, EpiDoc/PGP parsing, Leiden communities)
with Rediscover while maintaining a completely separate SQLite database (`data/social.db`)
and clean secondary UI (`/social` or standalone `rediscover social-serve --port 8089`).
"""

from __future__ import annotations
