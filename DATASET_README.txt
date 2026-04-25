COMP1945 Group 26 - Fake News Detection Sample Dataset README

Project topic
-------------
This dataset supports a fake-news detection project. The goal is to classify a news
statement or article as REAL or FAKE using natural language processing.

Dataset sources
---------------
1. LIAR Dataset
   - Source: https://www.kaggle.com/datasets/doanquanvietnamca/liar-dataset
   - Original source: PolitiFact statements compiled by Wang (2017).
   - Format expected by this project: TSV files such as train.tsv, valid.tsv, and test.tsv.
   - Content: short political statements with fine-grained truthfulness labels and metadata.

2. Kaggle Fake News Detection Datasets
   - Source: https://www.kaggle.com/datasets/emineyetm/fake-news-detection-datasets
   - Format expected by this project: True.csv and Fake.csv.
   - Content: full-length news articles separated into real and fake files.

Expected folder structure
-------------------------
In Melvin's local workspace, the raw files are stored outside the GitHub repository:

- LIAR folder: ../LIAR-DATASET
- Kaggle folder: ../Fake News Detection Datasets

Run the preprocessing script with:

python data_pipeline.py --liar-dir "../LIAR-DATASET" --kaggle-dir "../Fake News Detection Datasets"

Alternatively, place raw files here before running the preprocessing script without arguments:

fake-news-detector/
  data/
    raw/
      train.tsv
      valid.tsv
      test.tsv
      True.csv
      Fake.csv

Generated output files
----------------------
After running `python data_pipeline.py`, the script creates:

1. data/cleaned_liar.csv
   Cleaned LIAR rows with binary labels.

2. data/cleaned_kaggle.csv
   Cleaned Kaggle rows with binary labels.

3. data/combined_dataset.csv
   Combined modeling dataset used by the TF-IDF + Logistic Regression baseline.

4. data/dataset_summary.json
   Summary statistics including total rows, class balance, source balance, and text length.

Latest local preprocessing summary
----------------------------------
The April 25 local run produced:

- Total rows: 51,869
- FAKE rows: 23,549
- REAL rows: 28,320
- Kaggle Fake News rows: 39,100
- LIAR rows: 12,769
- Mean text length: 313.86 words
- Median text length: 293 words

Column definitions
------------------
The combined modeling file keeps these core columns where available:

- text: The statement or article text used as model input.
- label: Binary target label. Values are REAL or FAKE.
- source: Dataset source, either LIAR or Kaggle Fake News.
- label_raw: Original LIAR fine-grained truthfulness label, if available.
- dataset_split: Original LIAR split name, if available.
- title: Kaggle article title, if available.
- subject: Topic or subject field, if available.
- date: Kaggle article date, if available.

Label mapping
-------------
LIAR contains six truthfulness labels. For binary classification, this project maps them as:

- FAKE: pants-fire, false, barely-true
- REAL: half-true, mostly-true, true

The Kaggle files are already binary by file source:

- True.csv -> REAL
- Fake.csv -> FAKE

Preprocessing steps
-------------------
The preprocessing script uses pandas and performs these steps:

1. Load LIAR TSV files and assign standard column names.
2. Normalize LIAR labels and map six classes into binary REAL/FAKE labels.
3. Load Kaggle True.csv and Fake.csv, then add the binary labels.
4. Combine Kaggle title and article body into one text field.
5. Normalize whitespace in all text fields.
6. Drop rows with missing or empty text.
7. Drop rows with labels outside the REAL/FAKE mapping.
8. Remove duplicate text-label pairs.
9. Export cleaned per-source CSV files and a combined CSV file.
10. Export summary statistics for the final report and slides.

Known limitations and bias
--------------------------
- LIAR focuses heavily on political statements from PolitiFact, so its topic distribution is
  not representative of all misinformation online.
- The binary mapping simplifies nuanced truthfulness labels. For example, "half-true" is
  treated as REAL, even though it may still contain missing context.
- Kaggle article data may contain source, time-period, and writing-style artifacts that a
  model can exploit instead of learning genuine factuality.
- Real-world fake-news detection usually requires external evidence retrieval and source
  verification. Text-only classification should be treated as an early warning signal, not
  as a final fact-checking decision.
- The datasets are historical and may not reflect new misinformation topics, such as new
  elections, public health events, wars, or emerging technologies.

Scalability and reuse
---------------------
The dataset can be extended by:

- Adding more LIAR-style fact-checking datasets.
- Adding newer full-text articles from verified fact-checking sources.
- Keeping the same `text` and `label` schema so the baseline script can be reused.
- Adding metadata columns such as URL, publisher, date, fact-check source, topic, and
  evidence link.
- Re-running `data_pipeline.py` after placing new raw files in data/raw.

Suggested citation
------------------
Wang, W. Y. (2017). "Liar, Liar Pants on Fire": A New Benchmark Dataset for Fake News
Detection. Proceedings of the 55th Annual Meeting of the Association for Computational
Linguistics.

AI/tool usage note
------------------
Python and AI coding tools were used to help create the preprocessing pipeline, baseline
training script, and documentation. The dataset sources and preprocessing decisions should
still be reviewed by the project team before final submission.

Recent-style demo extension
---------------------------
The instructor suggested connecting older datasets to current real-world contexts. To support
the presentation, the demo includes a small set of recent-style headline/article examples across
public health, climate, AI, finance scams, technology rumors, politics, and public safety.

These examples are not part of the training dataset. They are used as presentation test cases to
illustrate how the trained baseline and future LLM/evidence-retrieval layers could be evaluated
on newer misinformation patterns.
