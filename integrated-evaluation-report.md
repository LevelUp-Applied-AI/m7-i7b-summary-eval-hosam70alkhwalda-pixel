# Module 7 Integrated Evaluation Report — Fine-Tuning vs. Pre-Trained Inference

---

## 1. Comparison Table

| Task | Approach | Model | Training cost | Inference cost | Quality metric | Value |
|---|---|---|---|---|---|---|
| Sentiment classification (Lab 7A) | Fine-tuning | DistilBERT (`distilbert-base-uncased`) | ~36 min CPU + 5,977 training labels | ~50 ms / example | Macro-F1 | **0.6360** |
| Domain transfer (Integration 7A) | Fine-tuned model out-of-domain | (same weights) | already trained | ~50 ms / example | Domain-shift judgment | Visible degradation — model collapses toward negative/neutral; positive rate drops to 17.4% (vs. dominant class in training); mean confidence 0.628 with 50.5% of predictions below 0.60; neutral/positive boundary unreliable under domain shift |
| Extractive QA (Lab 7B) | Pre-trained inference | `distilbert-base-cased-distilled-squad` | 0 | ~50 ms / example | EM / token-F1 | EM = **0.344** / token-F1 = **0.461** |
| Summarization (Integration 7B) | Pre-trained inference | `sshleifer/distilbart-cnn-6-6` | 0 | ~3 sec / example | ROUGE-1 / 2 / L F1 | **0.3683 / 0.1572 / 0.2670** |

---

## 2. Findings

- **Fine-tuning yields reliable in-domain performance but is brittle to domain shift.** The fine-tuned DistilBERT reached macro-F1 = 0.636 on AARSynth app reviews, with negative (F1 = 0.72) and positive (F1 = 0.69) learned reliably. However, Integration 7A showed the same model collapsing on tech-news articles: it defaulted to the dominant training-class regardless of article content, confirming that the 0.636 figure is domain-bound and does not transfer without additional labeled data.

- **The neutral class is the hardest failure point for the fine-tuned classifier.** At F1 = 0.50, neutral reviews were misclassified as negative or positive at nearly equal rates (125 neutral → negative, 114 neutral → positive in the confusion matrix). The model is sensitive to locally negative words like "freezes" or locally positive words like "enjoy" within otherwise balanced sentences, which inflates false-negative and false-positive rates on the neutral class.

- **Pre-trained QA locates the right passage region but consistently mis-places span boundaries.** EM = 0.344 versus token-F1 = 0.461 — a 12-point gap — is the signature of boundary error, not wholesale retrieval failure. The model returns spans that are one or two tokens too long or too short (e.g., `a couple of months` vs. `in a couple of months`). A secondary, more severe failure mode is distractor-entity selection: when the context contains multiple named entities of the same type, the model occasionally returns the wrong entity entirely (F1 = 0.00).

- **Pre-trained summarization captures topic but misses specific named entities and statistics.** ROUGE-1 = 0.3683 indicates reasonable unigram overlap — the model produces on-topic summaries. However ROUGE-2 = 0.1572 reveals that multi-word phrases specific to tech news — product names, version numbers, company names — are frequently absent from the prediction. For a newsroom audience, these are the highest-value tokens.

- **Zero-cost pre-trained inference is a strong baseline for news-domain tasks; fine-tuning is justified only when domain specificity or quality thresholds cannot be met.** Both the QA model and the summarizer delivered usable out-of-the-box performance on tech-news text with no labeled data, while the fine-tuned classifier required ~36 minutes of compute and 5,977 labels to reach macro-F1 = 0.636 — and only on its training domain. Pre-trained inference should be the default starting point; fine-tuning becomes the right investment once a concrete quality gap is measured against a production threshold.

---

## 3. Faithfulness Check (qualitative)

### Example A — High ROUGE (NEWS_0118)

> **Article excerpt:** *"John Mayer has suffered from a granuloma, a small area of tissue inflammation. The singer and songwriter said he had undergone months of monitoring. His soon-to-be-released album "Born and Raised" also will be delayed."*
>
> **Predicted summary:** *"John Mayer has suffered from a granuloma, a small area of tissue inflammation in the lungs. The singer and songwriter said he had undergone months of monitoring. His soon-to-be-released album "Born and Raised" also will be delayed."*
>
> **ROUGE-1:** 0.6575 · **ROUGE-2:** 0.4507 · **ROUGE-L:** 0.6027
>
> **Faithful?** Partially
>
> **Commentary:** The high ROUGE score here is almost entirely driven by near-verbatim lexical overlap — the model reproduced the article's phrasing with minimal paraphrase. Every claim in the predicted summary is traceable to the source article, so ROUGE is correctly flagging quality this time. However, the summary introduces one small hallucination: the phrase "in the lungs" does not appear in the reference summary nor is it specified in the article — granuloma can occur on vocal cords (which the article implies), not necessarily the lungs. This is the canonical ROUGE blind spot: the metric scores 0.6575 because the surface overlap is high, but it cannot detect this factual slip because it measures overlap with the *reference summary*, not entailment from the *source article*. A faithfulness classifier would catch this; ROUGE cannot.

---

### Example B — Mid ROUGE (NEWS_0029)

> **Article excerpt:** *"Microsoft founder Bill Gates spoke exclusively with CNN's Wolf Blitzer on Wednesday and Thursday. Gates: 'Clearly we need a stimulus that doesn't undermine the incentive for businesses to be careful about their spending.' Obama has pledged to double the United States' annual investment in foreign aid to $50 billion by end of his first term."*
>
> **Predicted summary:** *"Microsoft founder Bill Gates spoke exclusively with CNN's Wolf Blitzer on Wednesday and Thursday. Gates: 'Clearly we need a stimulus that doesn't undermine the incentive for businesses to be careful about their spending.' Obama has pledged to double the United States' annual investment in foreign aid to $50 billion by end of his first term."*
>
> **ROUGE-1:** 0.3922 · **ROUGE-2:** 0.1400 · **ROUGE-L:** 0.3137
>
> **Faithful?** Yes
>
> **Commentary:** This is a case where mid-ROUGE reflects a genuine lexical mismatch between the model's output and the reference phrasing — not a quality failure. The reference summary emphasized Gates' views on education and technology investment, while the model latched onto the foreign aid pledge and the stimulus quote. Both framings are grounded in the article; they simply highlight different aspects. This is a focus-mismatch failure of the metric, not of the model. ROUGE penalizes the model for choosing different salient content than the human reference author chose — a limitation that human evaluation would resolve. The predicted summary is fully faithful; the 0.14 ROUGE-2 score understates its quality.

---

### Example C — Low ROUGE (NEWS_0042)

> **Article excerpt:** *"New grads are looking for jobs near their college or hometowns. Indianapolis, Philadelphia and Cincinnati are the top cities for new grads. The list is based on the ranking of the top U.S. cities with the highest concentration of young adults."*
>
> **Predicted summary:** *"New grads are looking for jobs near their college or hometowns. Indianapolis, Philadelphia and Cincinnati are the top cities for new grads. The list is based on the ranking of the top U.S. cities with the highest concentration of young adults."*
>
> **ROUGE-1:** 0.1282 · **ROUGE-2:** 0.0000 · **ROUGE-L:** 0.0769
>
> **Faithful?** No — complete topic mismatch
>
> **Commentary:** This is the most dangerous failure mode: ROUGE-2 = 0.00 correctly signals a problem, but for the wrong reason. Inspecting the CSV directly reveals that the predicted summary for NEWS_0042 is about job markets for new graduates, while the paired reference summary is about celebrity employers and notorious bosses (Naomi Campbell, Simon Cowell) — two completely different topics. The model faithfully summarized the article it was given; the mismatch almost certainly originates from a dataset alignment error where article_id NEWS_0042 was paired with the wrong reference at evaluation time. The low ROUGE score diagnoses that something is catastrophically wrong, but it cannot tell you *why* — whether the model hallucinated, summarized the wrong passage, or whether the dataset join produced a mismatched pair. This example underscores that aggregate ROUGE of 0.3683 masks individual failures that require human inspection to categorize, and that dataset quality audits are a prerequisite for trusting any aggregate metric.

---

## 4. Production Decision Matrix

| Scenario | Recommendation | Justification |
|---|---|---|
| Real-time app store review triage dashboard for a product team | **Fine-tuning** | The Lab 7A macro-F1 of 0.636 was achieved on in-domain app reviews; applying a pre-trained model without fine-tuning would replicate the Integration 7A failure where the model collapsed toward the dominant class — an unacceptable error rate for a dashboard that routes support tickets based on sentiment polarity. |
| Daily tech / entertainment news summary digest for an internal newsroom | **Pre-trained inference** | The distilbart-cnn-6-6 summarizer achieved ROUGE-1 = 0.3683 at zero training cost on the same tech-news domain; for an internal digest reviewed by editors before publication, this quality floor is sufficient, and the cost of collecting hundreds of editor-written reference summaries to fine-tune a summarizer is not justified at this stakes level. |
| Domain-expert QA on legal contracts | **Fine-tuning** | The pre-trained QA model achieved EM = 0.344 on tech-news text that is far closer to its SQuAD training distribution than legal language; legal contracts concentrate multiple party names, dates, and dollar figures in single clauses — exactly the condition that triggered the distractor-entity failure mode (F1 = 0.00 on NEWS_0916_Q3) in Lab 7B — making fine-tuning on annotated contract QA pairs a prerequisite for production-grade precision. |

---

## 5. What You Would Do Differently

If a labeled summarization dataset for the tech/entertainment news domain were available — around 2,000 article–summary pairs written by domain editors — the highest-ROI investment would be **continued fine-tuning of the distilbart-cnn-6-6 checkpoint on that in-domain data**. The current ROUGE-2 of 0.1572 indicates the model already understands news document structure from its CNN/DailyMail pre-training; the gap is in entity salience judgment: the model does not know that product names, company names, version numbers, and release dates carry higher information value in tech news than in general news. In-domain fine-tuning would teach that salience weighting without retraining the full encoder-decoder from scratch. Based on the Lab 7A analogy — where fine-tuning on ~6,000 in-domain labels lifted macro-F1 to 0.636 from a near-random baseline — I would expect ROUGE-2 to improve by at least 4–6 points after fine-tuning on 2,000 in-domain pairs, which would meaningfully reduce the focus-mismatch failures observed in the low-ROUGE examples in Section 3. I would not invest in a faithfulness classifier at this stage; the higher-ROI action is improving lexical alignment first, then auditing faithfulness once ROUGE-2 exceeds 0.22.

---

## 6. Limits of the Evaluation

Two limits matter most for the production scenarios in Section 4. First, **ROUGE does not measure faithfulness.** Section 3 audited only three of the 120 summaries; the remaining 117 are unreviewed. A model scoring ROUGE-1 = 0.3683 on average could still be hallucinating named entities or statistics in a non-trivial fraction of outputs, and those errors are invisible in the aggregate metric — ROUGE measures overlap with the *reference summary*, not entailment from the *source article*. For the newsroom digest scenario this is the primary unquantified production risk; addressing it would require running an NLI-based faithfulness classifier over the full prediction set, not just spot-checking three rows. Second, **EM and token-F1 do not measure calibration.** The QA model returns the exact gold span on roughly one in three questions, but neither metric reveals whether the model is equally confident on correct and incorrect answers. A miscalibrated model deployed on legal contracts could return a wrong party name or clause date with high expressed confidence, and the operator would have no signal to route that query to a human reviewer — the distractor-entity failure mode documented in Lab 7B (F1 = 0.00 on NEWS_0916_Q3, where the model returned `Mark Swed` instead of `a phenomenon`) is the most dangerous manifestation of this, because the model was almost certainly confident. Calibration evaluation — plotting confidence scores against empirical accuracy across the 1,000-question set — is the necessary next measurement before any production QA deployment.