# COMP1945 Fake News Detection - Work Log

Prepared by: Man Lok Fan Melvin  
Course: COMP1945 AI for Everyone: From Data to Applications  
Project topic: Fake News Detection using NLP and an interactive AI prototype  
Last updated: 25 April 2026

## 1. Course Requirement Alignment

The official COMP1945 project brief states that the group project should apply AI concepts to
a real-world problem and propose an AI-based solution. The presentation should be about
10 minutes, and a live demo is welcomed but not required. The brief also states that a working
model is not required for this course, but a preliminary model can be treated as a bonus.

The final deliverables due on May 9 include:

- Final report PDF, expected length 7-8 pages.
- Presentation slides PDF.
- Sample dataset link on the first page of the final report.
- Dataset folder with a README file explaining sources, fields, preprocessing, limitations, and reuse.

Our submitted progress report selected fake-news detection as the problem and proposed:

- A classical NLP baseline using TF-IDF + Logistic Regression.
- A deep learning / transformer-style approach for richer language understanding.
- A comparison using Accuracy, Precision, Recall, and F1-score.
- A next-step plan to produce cleaned CSV files, implement the baseline model, and run initial evaluation.

## 2. Technical Work Completed

### 2.1 Presentation-Safe Interactive Demo

Created a standalone browser demo:

- File: `fake-news-detector/frontend/fake-news-detector.html`
- Style: dark LLM-style analysis interface for presentation.
- Function: shows 12 short headline/article examples, starts an audience voting window, runs an
  animated analysis sequence, then reveals the AI-style verdict, confidence, risk signal, and reasoning.
- Presentation design: the interface is suitable to run beside a Kahoot game, so the audience can
  vote externally while the demo screen shows the analysis flow.

The demo uses the same five examples stored in:

- `fake-news-detector/inference/demo_cache.json`

The demo examples include recent-style and dataset-style cases across public health, science,
technology, finance, climate, AI, politics, public safety, and conspiracy claims.

Suggested presentation wording:

> The demo shows the user experience of a fake-news scanner: headline input, AI-style analysis,
> risk-signal detection, confidence scoring, and a REAL/FAKE verdict.

### 2.2 Data Preprocessing Pipeline

Created a Python/pandas preprocessing script:

- File: `fake-news-detector/data_pipeline.py`
- Expected raw input folder: `fake-news-detector/data/raw/`
- Expected LIAR files: `train.tsv`, `valid.tsv`, `test.tsv`
- Expected Kaggle files: `True.csv`, `Fake.csv`

The script performs:

- LIAR column standardization.
- LIAR 6-class to binary label mapping.
- Kaggle true/fake file labeling.
- Text normalization.
- Missing/empty text removal.
- Duplicate removal.
- Combined dataset export.
- Dataset summary export.

LIAR label mapping:

- FAKE: `pants-fire`, `false`, `barely-true`
- REAL: `half-true`, `mostly-true`, `true`

Expected outputs after raw data is placed locally:

- `fake-news-detector/data/cleaned_liar.csv`
- `fake-news-detector/data/cleaned_kaggle.csv`
- `fake-news-detector/data/combined_dataset.csv`
- `fake-news-detector/data/dataset_summary.json`

Actual local run on 25 April 2026:

- LIAR input folder: `Project/LIAR-DATASET`
- Kaggle input folder: `Project/Fake News Detection Datasets`
- Combined rows: 51,869
- Class balance: 23,549 FAKE / 28,320 REAL
- Source balance: 39,100 Kaggle rows and 12,769 LIAR rows
- Mean text length: 313.86 words
- Median text length: 293 words

Report wording:

> We converted LIAR's six truthfulness categories into a binary classification task to match the
> project objective. Although this simplifies nuanced labels, it makes the task suitable for a
> first-stage fake-news detector and allows comparison with the binary Kaggle dataset.

### 2.3 Classical Baseline Model

Created a scikit-learn baseline training script:

- File: `fake-news-detector/train_baseline.py`
- Model: TF-IDF vectorizer + Logistic Regression classifier.
- Split: stratified train/test split with `random_state=42`.
- Metrics: Accuracy, macro Precision, macro Recall, macro F1, and full classification report.

Expected outputs after `combined_dataset.csv` exists:

- `fake-news-detector/models/baseline_pipeline.pkl`
- `fake-news-detector/models/baseline_model.pkl`
- `fake-news-detector/models/tfidf_vectorizer.pkl`
- `fake-news-detector/models/baseline_metrics.json`

Actual baseline results from the 25 April 2026 run:

- Dataset rows: 51,869
- Train rows: 41,495
- Test rows: 10,374
- Accuracy: 0.8971
- Macro Precision: 0.8959
- Macro Recall: 0.8969
- Macro F1: 0.8963
- FAKE F1-score: 0.8876
- REAL F1-score: 0.9051

Slide wording:

> TF-IDF converts text into weighted word and phrase features, while Logistic Regression provides
> a fast and interpretable baseline. This is appropriate for a course project because it is simple,
> reproducible, and gives measurable metrics before moving to larger transformer models.

### 2.4 Dataset Documentation

Created a dataset documentation file:

- File: `fake-news-detector/DATASET_README.txt`

It documents:

- Dataset sources.
- Expected file structure.
- Generated output files.
- Column meanings.
- Label definitions.
- Preprocessing steps.
- Known limitations and dataset bias.
- Future scalability and reuse.
- Suggested LIAR citation.

This directly supports the COMP1945 sample dataset requirement.

### 2.5 Project README

Created a technical README:

- File: `fake-news-detector/README.md`

It explains:

- How to open the demo.
- How to run preprocessing.
- How to train the baseline.
- What outputs are generated.
- What to say if asked about cached inference.
- Key limitations.

### 2.6 Instructor Feedback Response

The instructor's feedback said the two datasets are comprehensive, but the project should connect
older datasets more directly to real life by testing recent news examples and analyzing trends.

Updates made in response:

- Added 12 short demo cases instead of 5.
- Added recent-style examples related to public health, AI-generated content, climate claims,
  finance/crypto scams, QR phishing, technology rumors, politics, and public safety.
- Added `topic`, `time_period`, and `risk_signal` fields to each demo case.
- Updated the HTML demo to show topic/time-period chips and risk-signal analysis.
- Prepared a presentation pack with Kahoot-ready questions, slide bullets, Q&A answers, and a
  10-minute run-of-show.

Trend framing for presentation:

- High-risk misinformation topics include public health, politics, finance scams, technology rumors,
  public safety, and conspiracy claims.
- Fake examples often use urgency, miracle-cure language, anonymous authority, sensational wording,
  or exaggerated causal claims.
- Real examples tend to use moderate wording, official events, verifiable institutions, and cautious
  reporting language.
- Older datasets are useful for baseline training, but real-world systems need continuous testing on
  current headlines and articles.

## 3. Design Decisions

### Why Python Instead Of KNIME

Python was used because the submitted progress report promised cleaned CSV files, a TF-IDF +
Logistic Regression baseline, and model evaluation. Python with pandas and scikit-learn is more
direct for reproducible preprocessing, training, metrics export, and report evidence.

Suggested wording:

> KNIME could be useful for visual preprocessing, but Python gave us a more reproducible workflow:
> the same scripts can clean the data, train the model, export metrics, and be rerun before final
> submission.

### Why Cached Demo Responses

Live model inference can fail during a classroom presentation because of Wi-Fi, rate limits, API
tokens, or model cold-start latency. The demo is therefore designed as a robust presentation UI
showing the intended user experience and analysis flow.

Suggested Q&A answer:

> In a deployed system, the same interface would call a model service and evidence retrieval layer.
> For this presentation, the demo focuses on showing the intended user workflow and risk signals.

### Why TF-IDF + Logistic Regression

TF-IDF + Logistic Regression is a strong first baseline for text classification because it is fast,
interpretable, and easy to evaluate. It also matches the progress report and gives measurable
results for comparison with deeper models.

### Why A Transformer/LLM Direction Still Makes Sense

Fake news can involve subtle wording, misleading context, or claims that require reasoning.
Transformer-style models and instruction-tuned LLMs are better suited than bag-of-words models
for capturing context, although full fine-tuning is beyond the scope of this course project.

## 4. Suggested Presentation Section 4 Script

> For our current progress, I focused on turning the proposed solution into a preliminary working
> prototype. First, I prepared a Python data pipeline that can clean the LIAR and Kaggle fake-news
> datasets, map the labels into REAL and FAKE, remove missing text and duplicates, and export a
> combined CSV for training.
>
> Second, I implemented the classical baseline we proposed in the progress report: TF-IDF with
> Logistic Regression. This gives us a measurable baseline using accuracy, precision, recall, and
> F1-score. It is not the most advanced model, but it is fast, interpretable, and suitable as a
> first benchmark.
>
> Third, I built a presentation-safe interactive demo. The audience can guess whether a statement
> is real or fake, then the prototype shows an AI-style analysis flow and reveals the verdict,
> confidence, topic, risk signal, and reasoning.
>
> I also added recent-style examples in response to the instructor's feedback, because the original
> training datasets are older. These examples help connect the prototype to current misinformation
> patterns such as health misinformation, AI-generated content, finance scams, QR phishing, and
> technology rumors.

## 5. Suggested PowerPoint Bullets

Slide: Current Progress

- Built a Python preprocessing pipeline for LIAR + Kaggle fake-news datasets.
- Mapped LIAR's six truthfulness labels into binary REAL/FAKE classes.
- Implemented TF-IDF + Logistic Regression baseline script.
- Built a standalone Kahoot-style fake-news detector demo.
- Prepared dataset README and project documentation for final submission.

Slide: Demo Design

- Audience sees a news statement and votes REAL or FAKE.
- Prototype reveals AI verdict, confidence, and short reasoning.
- Cached responses avoid Wi-Fi/API failures during live presentation.
- Demonstrates the intended end-user workflow.

Slide: Evaluation Plan

- Use stratified train/test split.
- Report Accuracy, Precision, Recall, and F1-score.
- Current baseline: Accuracy 0.8971, macro Precision 0.8959, macro Recall 0.8969, macro F1 0.8963.
- Compare classical baseline with transformer/LLM-style approach qualitatively.
- Discuss limitations: data bias, binary label simplification, and lack of real-time evidence retrieval.

Slide: Next Steps

- Place raw datasets in `data/raw/`.
- Run `data_pipeline.py` to generate cleaned CSV and summary.
- Run `train_baseline.py` to generate baseline metrics.
- Add metrics and dataset link to the final report.
- Extend the prototype with live inference if time/API access permits.

## 6. Suggested Final Report Paragraphs

### Dataset Description

The project uses two complementary datasets. The LIAR dataset contains short political
statements from PolitiFact with six fine-grained truthfulness labels. For this project, the labels
are mapped into a binary classification task: `pants-fire`, `false`, and `barely-true` are treated
as FAKE, while `half-true`, `mostly-true`, and `true` are treated as REAL. The Kaggle Fake News
Detection dataset provides longer articles separated into real and fake files. Combining short
statements and full articles gives the project a broader text distribution.

### Model Design

The baseline model uses TF-IDF features with Logistic Regression. TF-IDF measures how important
each term or phrase is within a document compared with the full dataset, which is useful for
identifying repeated patterns in fake or real news text. Logistic Regression is chosen because it
is efficient, interpretable, and suitable for establishing a measurable benchmark before trying
more complex transformer-based models.

### Prototype Design

The prototype is a standalone interactive HTML demo. It presents news statements one by one,
allows the audience to guess whether they are real or fake, and then reveals the model-style
verdict with confidence and reasoning. For presentation reliability, the five responses are
pre-computed. This avoids common live-demo risks such as unstable network access, API rate
limits, or long inference time.

### Limitations

The system should not be treated as a final fact-checker. Text-only classification may learn
dataset-specific writing patterns instead of verifying facts. Real misinformation detection also
requires source credibility, evidence retrieval, date awareness, and human review. The binary
REAL/FAKE mapping simplifies nuanced truthfulness labels, which may hide partially true or
misleading statements.

## 7. AI Usage Statement Draft

AI coding tools were used to assist with planning, software implementation, and documentation.
They helped generate and refine the Python preprocessing pipeline, the scikit-learn baseline
training script, the standalone HTML demo, and the project work log. The final decisions on
dataset mapping, project scope, presentation strategy, and limitations were reviewed and adapted
for the COMP1945 project requirements.

## 8. Personal Contribution Summary

Melvin's technical contribution includes:

- Interpreting the official project requirements and progress report commitments.
- Designing the technical workflow for dataset preprocessing, baseline modeling, and demo.
- Implementing the standalone presentation demo.
- Implementing the Python preprocessing script.
- Implementing the TF-IDF + Logistic Regression baseline script.
- Writing dataset documentation and technical README materials.
- Preparing reusable wording for slides, presentation script, final report, and AI usage statement.

Suggested neutral wording for contribution table:

| Member | Contribution |
| --- | --- |
| Melvin Man | Technical implementation: data pipeline, baseline model script, interactive prototype demo, dataset documentation, technical report notes, Section 4 content. |
| Other group members | Presentation script and slide content for assigned non-technical sections. |

## 9. Current Validation Status

Completed locally:

- Standalone HTML demo file created.
- Data preprocessing script created.
- Baseline training script created.
- Dataset README created.
- Project README created.
- Python syntax check passed for `data_pipeline.py` and `train_baseline.py`.
- `demo_cache.json` was checked and contains five REAL/FAKE demo items.
- Required files were checked: README, requirements, data pipeline, baseline script, dataset README,
  and HTML demo.
- Local Python dependencies are available: pandas and scikit-learn.
- Imported datasets were processed successfully from `Project/LIAR-DATASET` and
  `Project/Fake News Detection Datasets`.
- `combined_dataset.csv`, `dataset_summary.json`, and `baseline_metrics.json` were generated locally.
- Baseline training completed successfully with real metrics: Accuracy 0.8971 and macro F1 0.8963.

Reproduction commands:

```bash
cd "/Users/melvin/Desktop/VS code folder/COMP1945/Project/fake-news-detector"
python data_pipeline.py --liar-dir "../LIAR-DATASET" --kaggle-dir "../Fake News Detection Datasets"
python train_baseline.py
```

Copy the values from `models/baseline_metrics.json` into the final slides and report. Do not
report any future metric values unless the script is rerun and the JSON is updated.
