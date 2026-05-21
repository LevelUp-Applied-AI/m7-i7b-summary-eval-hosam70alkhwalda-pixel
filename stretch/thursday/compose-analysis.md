# Summarize-then-QA — Trade-Off Analysis Memo

## 1. Test Set Design

- **Total questions:** 20
- **Article types chosen:** Mix of short (≤300 words), medium (300–600 words), and long (600+ words) articles. The corpus spans celebrity biographies (Pavarotti, Polanski, ODB), tech how-to pieces (Internet Explorer alternatives, Google Docs, Gogo Wi-Fi, Internet fraud), and entertainment/film articles (Apocalypse Now, Oscars, Chanel No. 5). Short and medium articles were included to test summarization faithfulness when the original context is already compact; long articles were included to stress-test chunking in Strategy A.
- **Question type distribution:**
  - Factual/numeric (dates, dollar amounts, counts): Q001, Q002, Q003, Q006, Q012, Q013, Q014, Q015, Q016, Q017 — **10 questions (50%)**
  - Entity-attribution (who did/said what): Q008, Q010, Q018, Q019, Q020 — **5 questions (25%)**
  - Causal/descriptive (how/why): Q007, Q011 — **2 questions (10%)**
  - Top-of-document: Q001, Q004, Q005 — **3 questions (15%)**
- **Why these choices:** The distribution ensures coverage of both shallow retrieval tasks (numeric facts near the article opening) and deeper retrieval tasks (specific figures buried in body paragraphs). Including entertainment and technology domains avoids domain-specific bias and tests the summarizer's generalization. The 50 % numeric proportion is intentional: precise figures are hardest to preserve through abstractive summarization, making them ideal stress-tests for faithfulness loss in Strategy B.

---

## 2. Strategy A Results — QA on the Full Article (with Chunking)

- **Aggregate EM:** 0.60 | **Aggregate F1:** 0.7067

**Where Strategy A wins:**

- **Q006** (EM=1, F1=1.0) — "How many takes would Coppola sometimes do?" The answer ("45") is a specific numeric value embedded deep in the *Apocalypse Now* article. By chunking the full article, Strategy A retained the exact sentence containing this figure, allowing DistilBERT to locate it precisely.
- **Q007** (EM=1, F1=1.0) — "How long were the cast and crew on location?" Again a precise factual detail deep in the article body ("nine or 10 months"). Full-article chunking preserved the surrounding context, which was critical for the model to anchor the span.
- **Q013 / Q014** (both EM=1, F1=1.0) — Internet fraud complaint counts and average loss figures. These numeric statistics appear mid-article and would be easily lost in summarization, but survived intact in Strategy A's chunked passage retrieval.

**Where Strategy A loses:**

- **Q009** (EM=0, F1=0.0) — "How old was Polanski when the incident occurred?" The gold answer is "43", but Strategy A predicted "76" (his current age at time of article). This is a classic distractor-entity problem: the full article mentions multiple ages (43 at the time of the incident; 76 at the time of arrest), and the chunking process surfaced the wrong chunk containing the more recent age, misleading the QA model.
- **Q010** (EM=0, F1=0.0) — "What was the real name of Ol' Dirty Bastard?" Strategy A predicted "Meth" instead of "Russell Jones". The chunk retrieved likely contained a reference to Method Man or other Wu-Tang members mentioned nearby, producing a distractor entity error.

---

## 3. Strategy B Results — QA on the Summary

- **Aggregate EM:** 0.00 | **Aggregate F1:** 0.0396

**Where Strategy B wins:**

- **Q018** (EM=0, F1=0.6667) — "What rating does the American Medical Association Alliance call for on smoking scenes?" Both strategies returned "R" but neither achieved exact match due to the gold format "R rating". Strategy B's F1 of 0.6667 matches Strategy A here, suggesting that for high-level policy/recommendation statements that naturally appear in article leads, the summarizer does preserve the essential claim.
- **Q005** (EM=0, F1=0.0) — Marginal case: even though Strategy B scored 0 here, its prediction "If you use more than one computer" reflects that the summarizer did capture the *context* around Google Docs, indicating partial retention of top-of-document recommendations.

**Where Strategy B loses:**

- **Q001** (EM=0, F1=0.0) — The summary replaced "four" (the age Pavarotti began dreaming of singing) with "20th-century", an abstraction that loses the specific numeric detail entirely.
- **Q006 / Q007 / Q013 / Q014 / Q015 / Q016** (all EM=0, F1=0.0) — Every question requiring a precise number from the article body received a wrong or irrelevant prediction from Strategy B. The abstractive summarizer consistently dropped specific figures in favor of vague phrases or topic-level content.

---

## 4. Faithfulness Analysis (Strategy B)

**Example: Q002 — Pavarotti's 1995 Concert for Bosnia**

> **Article (excerpt):** "...his 1995 Concert for Bosnia raised $8.5 million for war victims in the former Yugoslavia..."

> **Summary (DistilBART output):** "...Pavarotti raised millions of dollars through his charity concerts..."

> **Question:** How much money did Pavarotti's 1995 Concert for Bosnia raise?
> **Strategy B prediction:** millions of dollars
> **Gold:** $8.5 million

**What was lost in summarization:** The abstractive summarizer collapsed the exact figure "$8.5 million" into the vague phrase "millions of dollars", which is semantically plausible but factually imprecise. The QA model then correctly extracted the only number-like span from the summary ("millions of dollars"), but this span does not match the gold answer under either EM or F1, illustrating that faithfulness loss at the summarization stage directly causes downstream QA failure even when the QA model itself behaves correctly.

---

## 5. Recommendation

| Use Strategy A when… | Use Strategy B when… |
|---|---|
| The article exceeds ~400 words AND the question targets a specific numeric value, named entity, or deep-in-document fact | The article is ≤300 words OR the question is high-level and targets the article's main thesis/top-of-document claim |
| Precision is paramount (EM threshold requirement > 0.5) — Strategy A achieved EM=0.60 vs. Strategy B's EM=0.00 | Compute budget is severely constrained and approximate answers (F1 ~0.04–0.07) are acceptable for exploratory tasks |
| The domain contains many precise figures (financial, statistical, biographical dates) | Questions are of the "what is this article about" type rather than "what specific value is mentioned" |

**Justification:** Strategy A's EM of 0.60 and F1 of 0.7067 vastly outperform Strategy B's EM of 0.00 and F1 of 0.0396 across this 20-question benchmark, confirming that abstractive summarization (DistilBART CNN-6-6) introduces severe faithfulness loss for precise factual QA. The one scenario where Strategy B remains defensible is when articles are short enough that the summary retains the main claims intact and only coarse retrieval is needed — but even then, Strategy A's chunking overhead on short articles is negligible, making Strategy A the safer default in nearly all production settings.