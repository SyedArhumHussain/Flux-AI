"""Labeled evaluation pairs for the L3 Semantic Cache
(`src/voice_rag/cache/semantic_cache.py` — `docs/adr/0007-multi-tier-caching.md`).

Each entry is a `(query_a, query_b, should_hit)` pair, simulating exactly
what `SemanticCache` does in production: `query_a` gets `.set()` into an
empty namespace, then `query_b` is looked up against it. `should_hit`
says whether a well-behaved cache *should* consider these semantically
equivalent enough to serve `query_a`'s cached answer for `query_b`.

`scripts/evaluate_cache_threshold.py` sweeps candidate similarity
thresholds against this dataset and reports precision/recall/F1 at each
— the empirical basis for `cache/config.py:DEFAULT_SEMANTIC_SIMILARITY_THRESHOLD`,
same methodology `agents/router.py`'s own similarity tier was tuned with
(`scripts/evaluate_router.py`).

Three categories, deliberately including the *dangerous* case a naive
"most similar wins" cache would get wrong:

- `"paraphrase"`: same question, different wording — should hit. The
  case this tier exists for.
- `"hard_negative"`: same topic/domain vocabulary, but a *different*
  specific question with a *different* correct answer — should **not**
  hit. This is the case that actually matters for correctness: a false
  hit here doesn't just waste a retrieval call (like a router false
  positive) — it serves the caller a wrong answer verbatim, which is
  exactly the fabrication CLAUDE.md rule 4 exists to prevent, just
  arriving via the cache instead of the LLM.
- `"unrelated"`: different topics entirely — should not hit, and is
  expected to be the easy case (near-zero shared vocabulary, near-zero
  hashing-embedding cosine score).

Not exhaustive — 40 pairs across three categories measures real
precision/recall/F1 numbers at a given threshold, not a production-scale
coverage claim. See the ADR's "Limits" for the same caveat
`scripts/evaluate_router.py`'s dataset already carries.
"""

from __future__ import annotations

from typing import TypedDict


class EvalPair(TypedDict):
    query_a: str
    query_b: str
    should_hit: bool
    category: str  # "paraphrase" | "hard_negative" | "unrelated"


EVAL_PAIRS: list[EvalPair] = [
    # ================= paraphrase (should hit) =================
    {
        "query_a": "What is your return policy?",
        "query_b": "What's your policy on returns?",
        "should_hit": True,
        "category": "paraphrase",
    },
    {
        "query_a": "How do I reset my password?",
        "query_b": "How can I reset my account password?",
        "should_hit": True,
        "category": "paraphrase",
    },
    {
        "query_a": "What are your business hours?",
        "query_b": "What time are you open?",
        "should_hit": True,
        "category": "paraphrase",
    },
    {
        "query_a": "Where is your store located?",
        "query_b": "Where can I find your store?",
        "should_hit": True,
        "category": "paraphrase",
    },
    {
        "query_a": "How does the warranty work?",
        "query_b": "Can you explain how your warranty works?",
        "should_hit": True,
        "category": "paraphrase",
    },
    {
        "query_a": "What payment methods do you accept?",
        "query_b": "What forms of payment can I use?",
        "should_hit": True,
        "category": "paraphrase",
    },
    {
        "query_a": "Can you explain your shipping policy?",
        "query_b": "What's your policy for shipping orders?",
        "should_hit": True,
        "category": "paraphrase",
    },
    {
        "query_a": "What is included in the premium plan?",
        "query_b": "What do I get with the premium plan?",
        "should_hit": True,
        "category": "paraphrase",
    },
    {
        "query_a": "Do you offer refunds?",
        "query_b": "Is a refund available?",
        "should_hit": True,
        "category": "paraphrase",
    },
    {
        "query_a": "How long does shipping usually take?",
        "query_b": "How long does it usually take for shipping to arrive?",
        "should_hit": True,
        "category": "paraphrase",
    },
    {
        "query_a": "What water temperature should I use to brew coffee?",
        "query_b": "What temperature of water should be used for brewing coffee?",
        "should_hit": True,
        "category": "paraphrase",
    },
    {
        "query_a": "How much coffee grounds should I use per cup?",
        "query_b": "What's the right amount of coffee grounds per cup?",
        "should_hit": True,
        "category": "paraphrase",
    },
    {
        "query_a": "Can I cancel my subscription online?",
        "query_b": "Is it possible to cancel my subscription through the website?",
        "should_hit": True,
        "category": "paraphrase",
    },
    {
        "query_a": "What happens if a package arrives damaged?",
        "query_b": "What should I do if my package shows up damaged?",
        "should_hit": True,
        "category": "paraphrase",
    },
    {
        "query_a": "Do you have a mobile app?",
        "query_b": "Is there a mobile app available?",
        "should_hit": True,
        "category": "paraphrase",
    },
    {
        "query_a": "How do I update my billing address?",
        "query_b": "How can I change my billing address?",
        "should_hit": True,
        "category": "paraphrase",
    },
    # ================= hard_negative (should NOT hit) =================
    {
        "query_a": "What is your return policy?",
        "query_b": "How long do I have to request a refund?",
        "should_hit": False,
        "category": "hard_negative",
    },
    {
        "query_a": "How do I reset my password?",
        "query_b": "How do I reset my two-factor authentication?",
        "should_hit": False,
        "category": "hard_negative",
    },
    {
        "query_a": "What are your business hours?",
        "query_b": "Are you open on public holidays?",
        "should_hit": False,
        "category": "hard_negative",
    },
    {
        "query_a": "Where is your store located?",
        "query_b": "Do you have more than one store location?",
        "should_hit": False,
        "category": "hard_negative",
    },
    {
        "query_a": "How does the warranty work?",
        "query_b": "How long does the warranty last?",
        "should_hit": False,
        "category": "hard_negative",
    },
    {
        "query_a": "What payment methods do you accept?",
        "query_b": "Is there a fee for paying by credit card?",
        "should_hit": False,
        "category": "hard_negative",
    },
    {
        "query_a": "Can you explain your shipping policy?",
        "query_b": "Do you ship internationally?",
        "should_hit": False,
        "category": "hard_negative",
    },
    {
        "query_a": "What is included in the premium plan?",
        "query_b": "How much does the premium plan cost?",
        "should_hit": False,
        "category": "hard_negative",
    },
    {
        "query_a": "Do you offer refunds?",
        "query_b": "Do you offer store credit instead of a refund?",
        "should_hit": False,
        "category": "hard_negative",
    },
    {
        "query_a": "How long does shipping usually take?",
        "query_b": "How much does shipping usually cost?",
        "should_hit": False,
        "category": "hard_negative",
    },
    {
        "query_a": "What water temperature should I use to brew coffee?",
        "query_b": "How much coffee grounds should I use per cup?",
        "should_hit": False,
        "category": "hard_negative",
    },
    {
        "query_a": "Can I cancel my subscription online?",
        "query_b": "Can I pause my subscription instead of canceling it?",
        "should_hit": False,
        "category": "hard_negative",
    },
    {
        "query_a": "What happens if a package arrives damaged?",
        "query_b": "What happens if a package never arrives at all?",
        "should_hit": False,
        "category": "hard_negative",
    },
    {
        "query_a": "How do I update my billing address?",
        "query_b": "How do I update the card on file for billing?",
        "should_hit": False,
        "category": "hard_negative",
    },
    # ================= unrelated (should NOT hit, easy case) =================
    {
        "query_a": "What is your return policy?",
        "query_b": "What water temperature should I use to brew coffee?",
        "should_hit": False,
        "category": "unrelated",
    },
    {
        "query_a": "How do I reset my password?",
        "query_b": "Where is your store located?",
        "should_hit": False,
        "category": "unrelated",
    },
    {
        "query_a": "What are your business hours?",
        "query_b": "How does the warranty work?",
        "should_hit": False,
        "category": "unrelated",
    },
    {
        "query_a": "Do you have a mobile app?",
        "query_b": "How much coffee grounds should I use per cup?",
        "should_hit": False,
        "category": "unrelated",
    },
    {
        "query_a": "What payment methods do you accept?",
        "query_b": "Can I cancel my subscription online?",
        "should_hit": False,
        "category": "unrelated",
    },
    {
        "query_a": "Can you explain your shipping policy?",
        "query_b": "How do I update my billing address?",
        "should_hit": False,
        "category": "unrelated",
    },
    {
        "query_a": "What is included in the premium plan?",
        "query_b": "What happens if a package arrives damaged?",
        "should_hit": False,
        "category": "unrelated",
    },
    {
        "query_a": "Do you offer refunds?",
        "query_b": "What water temperature should I use to brew coffee?",
        "should_hit": False,
        "category": "unrelated",
    },
    {
        "query_a": "How long does shipping usually take?",
        "query_b": "Where is your store located?",
        "should_hit": False,
        "category": "unrelated",
    },
    {
        "query_a": "How does the warranty work?",
        "query_b": "Do you have a mobile app?",
        "should_hit": False,
        "category": "unrelated",
    },
]
