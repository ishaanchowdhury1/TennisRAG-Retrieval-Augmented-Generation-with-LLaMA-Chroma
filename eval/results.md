# Evaluation Results

- Knowledge base: `20` sections (`tennis_details.md`)
- Total questions: `44` (33 answerable, 11 unanswerable)
- Dev split: `22` (16 answerable, 6 unanswerable)
- Test split: `22` (17 answerable, 5 unanswerable)
- Refusal thresholds tuned on **dev only** (minimizing total errors, ties broken at plateau midpoint): dense `<= 1.12` (L2 distance), BM25 `>= 5.50`.

## Retrieval accuracy (answerable questions, before refusal)

| Method | Dev hit@1 | Dev hit@3 | Test hit@1 | Test hit@3 | All hit@1 | All hit@3 |
|--------|-----------|-----------|------------|------------|-----------|-----------|
| Dense (MiniLM + Chroma) | 13/16 (81.2%) | 15/16 (93.8%) | 13/17 (76.5%) | 16/17 (94.1%) | 26/33 (78.8%) | 31/33 (93.9%) |
| BM25 (rank-bm25) | 12/16 (75.0%) | 14/16 (87.5%) | 10/17 (58.8%) | 16/17 (94.1%) | 22/33 (66.7%) | 30/33 (90.9%) |
| Hybrid (RRF, k=60) | 11/16 (68.8%) | 16/16 (100.0%) | 13/17 (76.5%) | 16/17 (94.1%) | 24/33 (72.7%) | 32/33 (97.0%) |

## Refusal evaluation (frozen dev threshold applied to test)

| Method | Rule (tuned on dev) | Dev wrong refusals | Dev wrong answers | Test wrong refusals | Test wrong answers | Test total errors |
|--------|---------------------|--------------------|-------------------|---------------------|--------------------|-------------------|
| Dense (MiniLM + Chroma) | score <= 1.12 | 2/16 | 0/6 | 4/17 | 2/5 | 6/22 |
| BM25 (rank-bm25) | score >= 5.50 | 0/16 | 2/6 | 0/17 | 4/5 | 4/22 |
| Hybrid (RRF, k=60) | dense gate <= 1.12 | 2/16 | 0/6 | 4/17 | 2/5 | 6/22 |

Note on Hybrid refusal: RRF scores depend only on rank order, not on absolute relevance, so a raw RRF threshold cannot separate in-domain from out-of-domain questions. In the table above, Hybrid reuses the dev-tuned dense distance gate to decide whether to refuse and uses RRF to rank chunks when accepted.

## Test-set failure details

### Dense (MiniLM + Chroma) — test hit@1 misses (4)
- `t02`: "What must a player do right after reaching advantage to take the game?" — expected **How scoring works in a game**, got **Serving rules**
- `t07`: "What is the name of the high arching stroke hit over a player at the net?" — expected **Basic shots**, got **Grips and spin**
- `t09`: "Can teammates trade places on court during a rally, and are the tramlines in?" — expected **Doubles rules**, got **Rally faults and lets**
- `t12`: "What phrase describes sweeping all four majors in one calendar year?" — expected **Grand Slam tournaments**, got **Tournament categories and season structure**

### BM25 (rank-bm25) — test hit@1 misses (7)
- `t01`: "What are the length and singles width of a standard tennis playing area?" — expected **The court**, got **Playing surfaces**
- `t02`: "What must a player do right after reaching advantage to take the game?" — expected **How scoring works in a game**, got **Serving rules**
- `t03`: "After how many points do competitors switch sides in a tiebreaker?" — expected **Tiebreak rules**, got **How scoring works in a game**
- `t07`: "What is the name of the high arching stroke hit over a player at the net?" — expected **Basic shots**, got **What is tennis?**
- `t09`: "Can teammates trade places on court during a rally, and are the tramlines in?" — expected **Doubles rules**, got **Rally faults and lets**
- `t10`: "Which ground type makes the ball move fastest and stay low?" — expected **Playing surfaces**, got **Doubles rules**
- `t12`: "What phrase describes sweeping all four majors in one calendar year?" — expected **Grand Slam tournaments**, got **Notable Open Era records**

### Hybrid (RRF, k=60) — test hit@1 misses (4)
- `t01`: "What are the length and singles width of a standard tennis playing area?" — expected **The court**, got **Playing surfaces**
- `t02`: "What must a player do right after reaching advantage to take the game?" — expected **How scoring works in a game**, got **Serving rules**
- `t07`: "What is the name of the high arching stroke hit over a player at the net?" — expected **Basic shots**, got **Rally faults and lets**
- `t09`: "Can teammates trade places on court during a rally, and are the tramlines in?" — expected **Doubles rules**, got **Rally faults and lets**

### Dense — test refusal errors
- Wrongly refused (4):
  - `t08` (score=1.157): "Why does backspin or sllice stay lower on grass courts?"
  - `t12` (score=1.224): "What phrase describes sweeping all four majors in one calendar year?"
  - `t13` (score=1.397): "Which major is the oldest and when did Wimbeldon start?"
  - `t14` (score=1.152): "Why do ranking points disappear after 52 weeks?"
- Wrongly answered (2):
  - `t21` (score=1.012): "How does a three-point shot work in basketball?"
  - `t22` (score=1.047): "How much prize money does the Wimbledon singles winner take home this year?"

### BM25 — test refusal errors
- Wrongly refused (0):
  - None
- Wrongly answered (4):
  - `t18` (score=9.148): "Who scored the winning goal in the 2022 Champions League final?"
  - `t19` (score=6.086): "How many overs are bowled in a One Day International cricket match?"
  - `t20` (score=5.787): "What is the capital city of Australia?"
  - `t21` (score=6.669): "How does a three-point shot work in basketball?"

> Honest note: this question set is small and hand-written for this repo, so differences of one or two questions are within noise and should not be read as a general benchmark result.
