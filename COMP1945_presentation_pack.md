# COMP1945 Fake News Detection Presentation Pack

Prepared for: Melvin Man  
Purpose: Copy-ready material for presentation slides, script, Kahoot, and Q&A.

## 1. Presentation Positioning

This presentation should frame the technical work as a practical AI prototype:

- Dataset preprocessing was completed using Python and pandas.
- The LIAR and Kaggle fake-news datasets were merged into a binary REAL/FAKE dataset.
- A TF-IDF + Logistic Regression baseline was trained and evaluated.
- A standalone AI-style demo was built for classroom interaction.
- The prototype now includes recent-style examples to address instructor feedback about connecting older datasets to real-world news.

Avoid spending too much time on general theory. Use theory only to explain why the implementation choices make sense.

## 2. Instructor Feedback Response

Instructor feedback:

> The data from two sets seems comprehensive. Fake News Detection is well motivated and framed. Given that the proposed model is trained on older online datasets, try to connect the project more directly to real life by testing your model on a small sample of recent news headlines/articles from current platforms, and analysing apparent trends such as which time periods or topics tend to contain more fake news.

How the updated project responds:

- Added recent-style demo cases covering public health, AI, climate, technology, finance, scams, and public safety.
- Kept dataset-style examples to show continuity with the training data.
- Added topic/time-period labels in the demo UI.
- Added risk-signal explanations such as miracle-cure framing, conspiracy framing, urgency/giveaway scam patterns, and exaggerated real-risk claims.
- Added a presentation talking point: older datasets are useful for training a baseline, but real-world deployment requires regular testing on newer headlines.

## 3. Suggested 10-Minute Run-Of-Show

Minute 0-1: Problem

- Fake news spreads quickly and manual fact-checking cannot scale.
- Our goal is to build a first-stage AI detector that flags suspicious news text.

Minute 1-2: Dataset

- LIAR: short political statements with six truthfulness labels.
- Kaggle: longer real/fake news articles.
- Combined dataset: 51,869 rows after cleaning and deduplication.

Minute 2-3: Baseline Model

- TF-IDF converts news text into numerical word/phrase features.
- Logistic Regression provides a fast, interpretable baseline.
- Results: Accuracy 0.8971, macro F1 0.8963.

Minute 3-4: Instructor Feedback / Real-World Connection

- Training data is older, so we added recent-style test cases.
- These cases cover current topics like AI-generated content, crypto scams, QR phishing, climate, and public health misinformation.

Minute 4-8: Interactive Demo + Kahoot

- Launch Kahoot on one screen.
- Launch `fake-news-detector.html` on another screen.
- Audience votes on Kahoot.
- Demo screen shows AI-style analysis/loading and reveals REAL/FAKE verdict.
- Use 4-6 questions live depending on time.

Minute 8-9: Trends / Insights

- Fake examples often use urgent language, anonymous authority, miracle cures, conspiracy framing, or exaggerated risk.
- Real examples tend to be more specific, sourced, moderate, and less sensational.
- Public health, politics, finance scams, and technology are high-risk areas.

Minute 9-10: Limitations / Next Steps

- Text-only classification is not final fact-checking.
- Future work: add source credibility, evidence retrieval, current news monitoring, and larger real-time evaluation.

## 4. Kahoot-Ready Questions

Use two answer choices for each question:

- REAL
- FAKE

Recommended Kahoot timer: 20 seconds for short headline questions, 30 seconds for longer article-style questions.

| # | Question | Correct Answer |
| --- | --- | --- |
| 1 | Wellness influencer claims a 7-day juice fast permanently cures type-2 diabetes, no medication needed. | FAKE |
| 2 | NASA reports that the James Webb Space Telescope observed extremely distant early galaxies. | REAL |
| 3 | New study proves 5G towers cause autism in children, according to anonymous scientists. | FAKE |
| 4 | The World Health Organization said on Monday that it had updated its guidance on antimicrobial resistance, citing rising drug-resistant infections in hospitals. | REAL |
| 5 | Leaked memo shows governments have secretly added mind-control chemicals to tap water for decades. | FAKE |
| 6 | Global climate agencies report that recent years rank among the warmest on record. | REAL |
| 7 | Central bank confirms everyone will receive free cryptocurrency if they register today. | FAKE |
| 8 | Universities are adding AI usage statements to some coursework policies. | REAL |
| 9 | Officials said the budget debate would continue next week as lawmakers negotiated spending priorities. | REAL |
| 10 | A shocking secret document proves the election was controlled by celebrity hackers using hidden satellite codes. | FAKE |
| 11 | Major tech firms are investing in tools to label or detect AI-generated content. | REAL |
| 12 | Police warn that scanning any QR code instantly drains your entire bank account. | FAKE |

Best 6-question live set:

1. Q1 public health cure claim
2. Q3 5G/autism claim
3. Q6 climate agencies claim
4. Q7 free cryptocurrency claim
5. Q11 AI-generated content tools
6. Q12 QR code bank-drain claim

This mix is short, interactive, and clearly linked to recent real-world misinformation patterns.

## 5. Slide Content To Add

### Slide: Technical Work Completed

- Built Python data preprocessing pipeline.
- Cleaned and merged LIAR + Kaggle fake-news datasets.
- Converted LIAR six-class labels into REAL/FAKE binary labels.
- Trained TF-IDF + Logistic Regression baseline.
- Built interactive AI-style fake-news detection demo.

### Slide: Dataset And Model Results

- Total rows after preprocessing: 51,869.
- FAKE rows: 23,549.
- REAL rows: 28,320.
- Model: TF-IDF + Logistic Regression.
- Accuracy: 89.71%.
- Macro F1: 89.63%.

### Slide: Real-World Testing Update

- Added recent-style examples beyond older training datasets.
- Topics tested: public health, climate, AI, technology, finance scams, public safety, politics.
- The demo highlights risk signals such as urgency, anonymous sources, miracle cures, and conspiracy framing.

### Slide: Demo Workflow

- User reads headline/article snippet.
- Audience votes REAL or FAKE.
- AI scanner analyzes text signals.
- Demo reveals verdict, confidence, and reasoning.
- This simulates how a real first-stage misinformation warning tool could work.

### Slide: Limitations

- Text-only model cannot fully verify facts.
- Older datasets may not capture new misinformation trends.
- Some claims require external evidence and source checking.
- Binary labels simplify nuanced truthfulness.
- Future work: retrieval, source credibility scoring, and continuous testing on recent news.

## 6. Section 4 Script

For our current progress, I focused on turning the project from a proposed AI solution into a working technical prototype.

First, I built the data preprocessing pipeline in Python. It processes the LIAR dataset and the Kaggle fake-news dataset, maps the labels into REAL and FAKE, removes missing or duplicate text, and exports a combined dataset for training. After preprocessing, the combined dataset contains 51,869 examples.

Second, I implemented the classical baseline model from our progress report: TF-IDF with Logistic Regression. TF-IDF converts news text into numerical word and phrase features, and Logistic Regression gives us a fast and interpretable classifier. On the held-out test set, the baseline achieved 89.71% accuracy and 89.63% macro F1-score.

Third, I responded to the instructor's feedback about real-world connection. Since LIAR and Kaggle are older online datasets, I added a small recent-style testing set for the demo. These examples include public health misinformation, AI-generated content, climate claims, crypto scams, QR phishing, and technology rumors. This lets us show not only model performance, but also how misinformation appears in real-world contexts.

Finally, I built an interactive AI-style demo. The audience can vote REAL or FAKE, and the demo shows an AI analysis flow with risk signals, confidence, and reasoning. This makes the presentation more interactive and demonstrates how an end user would interact with a fake-news warning system.

Our next step would be to connect the model to live news sources and add evidence retrieval, because a text-only model should be used as an early warning tool rather than a final fact-checker.

## 7. Q&A Answers

Q: Why use TF-IDF + Logistic Regression instead of only an LLM?

A: TF-IDF + Logistic Regression is fast, interpretable, and gives measurable baseline metrics. It is a good first benchmark before using heavier transformer or LLM-based systems.

Q: Why add recent-style examples?

A: The instructor pointed out that the datasets are older. The recent-style examples help connect the model to current misinformation patterns, such as AI content, crypto scams, QR phishing, and health misinformation.

Q: Is the system a final fact-checker?

A: No. It is a preliminary fake-news detection prototype. It can flag suspicious text, but real fact-checking should also use source credibility, evidence retrieval, and human review.

Q: Which topics seem risky?

A: In our examples and dataset framing, public health, politics, finance scams, technology rumors, and conspiracy claims are especially risky because they often use urgency, fear, or vague authority.

Q: What did you personally implement?

A: I implemented the preprocessing pipeline, baseline model training, metrics export, dataset documentation, and the interactive demo interface.

## 8. Actual Work You Can Show

Open these during presentation if needed:

- `fake-news-detector/frontend/fake-news-detector.html`
- `fake-news-detector/data_pipeline.py`
- `fake-news-detector/train_baseline.py`
- `fake-news-detector/data/dataset_summary.json`
- `fake-news-detector/models/baseline_metrics.json`
- `fake-news-detector/DATASET_README.txt`
- `COMP1945_project_work_log.md`
- GitHub repository: `https://github.com/M-man2591/comp1945-fake-news-detector`

Best evidence order:

1. Show GitHub README.
2. Show `data_pipeline.py`.
3. Show `baseline_metrics.json`.
4. Show the live demo UI.
5. Show `COMP1945_project_work_log.md` if asked about contribution or process.
