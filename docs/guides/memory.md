# Memory System Guide

Under the RL engine there's a small SQLite-backed memory: store a response that scored well, and later prompts can recall it instead of generating from scratch. This page is about using that piece directly, through `MemoryDB`. If you only use `RLEngine`, you don't need any of this — it handles storage and recall for you.

## MemoryDB

```python
from llmforge.rl import MemoryDB

# Initialize memory database
memory = MemoryDB("llmforge_memory.db")
```

Three methods do most of the work.

`store()` saves a response along with the prompt, the strategy that produced it, and its quality score:

```python
memory.store(
    prompt="What is Python?",
    response="Python is a high-level programming language...",
    strategy="refine",
    quality_score=0.8
)
```

`recall()` finds similar prompts:

```python
results = memory.recall("learn python", limit=5)

for result in results:
    print(result)
```

And `get_best()` gets the best known response for a prompt:

```python
best = memory.get_best("python tutorial")
if best:
    print(best)
```

## How matching works

It's keyword matching. Nothing fancier than that, and it's worth knowing before you rely on it: two prompts that mean the same thing but share no keywords won't match.

```python
from llmforge.rl import MemoryDB

memory = MemoryDB()

# Extract keywords from text
keywords = memory._extract_keywords("How do I learn Python programming?")
print(keywords)  # ['learn', 'python', 'programming']
```

Common words are filtered out as stopwords first:

```
the, a, an, is, are, was, were, to, of, in,
for, on, with, at, by, from, as, and, or, but,
what, how, why, when, where, who
```

Yes, `_extract_keywords` is a private method and we're showing it here anyway. It's the clearest way to see what the matcher actually sees. Don't build on it, though — private means we can change it without notice.

## Quality scoring

`QualityScorer` scores a response:

```python
from llmforge.rl import QualityScorer

scorer = QualityScorer()

# Score a response
score = scorer.score("This is a well-written response.")
print(score)  # 0.5 - 1.0
```

The criteria are simple heuristics, each worth +0.1:

| Criterion | Score |
|-----------|-------|
| Length 50-300 chars | +0.1 |
| Ends with punctuation | +0.1 |
| No filler words | +0.1 |
| Has structure markers | +0.1 |

A response can be wrong and still score well here — length and punctuation aren't correctness. Treat the score as a rough filter, not a judgement.

## Database schema

One table, one index:

```sql
CREATE TABLE memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt TEXT NOT NULL,
    response TEXT NOT NULL,
    strategy TEXT,
    quality_score REAL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_prompt ON memories(prompt);
```

Since it's plain SQLite, you can open the file and look at what's been stored. That's often the fastest way to understand why a recall hit — or didn't.
