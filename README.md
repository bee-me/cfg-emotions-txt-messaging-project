
# Emotion Classification for Context-Aware Content Recommendation

## Project Overview

This project explores a supervised machine learning multiclass text classification pipeline using a labelled natural language processing (NLP) dataset. The aim is to investigate whether text messages can be classified by emotion to support future context-aware content recommendation or AI-generated content.

The project is being developed as part of the Code First Girls Machine Learning course and follows a structured machine learning workflow from data preparation through to model development and evaluation.

---

## Why This Project?

Emoji already let us add a quick feeling to a text message. This project explores whether AI could do something similar with music. The idea (nicknamed "Mumoji") is a messaging feature that picks up on the emotion and key words in a message and suggests a matching song snippet.

Before building anything like that, it's worth asking a simpler question first: can machine learning actually tell what emotion a message expresses, reliably enough to trust it with something like music recommendation? This project is the first step in answering that, using an existing labelled dataset to test whether emotion classification is accurate enough to be useful, not to invent a new classification method.

Research hypothesis: for an optional recommendation feature like Mumoji, where users can simply ignore an unsuitable suggestion, a lightweight keyword-based approach (TF-IDF with Logistic Regression) may provide sufficiently useful results without the computational cost of more complex contextual models. Because suggestions are optional rather than automatic, the cost of an occasional wrong recommendation is low.

---

## Objectives

- Explore and understand a labelled NLP dataset.
- Clean and prepare text data for machine learning.
- Perform exploratory data analysis (EDA) to understand the dataset.
- Train and evaluate multiple machine learning classification models.
- Compare model performance and identify the most suitable approach.
- Investigate how emotion classification could support future recommendation systems.

---

## Dataset

The project uses the dair-ai/emotion dataset from Hugging Face.

The original dataset contains text messages labelled with one of six emotion classes:

| Label | Emotion  |
| ----: | -------- |
|     0 | Sadness  |
|     1 | Joy      |
|     2 | Love     |
|     3 | Anger    |
|     4 | Fear     |
|     5 | Surprise |

Note on domain fit: the dataset is Twitter-style short text, which is a reasonable proxy for text messages but not identical in length, tone, or emoji use. This is a known limitation worth keeping in mind when interpreting results.

---

## Assignment 1 Progress

The following work has been completed:

### Dataset Preparation

- Downloaded the dataset from Hugging Face.
- Saved local working copies of the dataset.
- Examined the dataset structure and data types.
- Mapped numeric labels to readable emotion names.

### Exploratory Data Analysis

Completed exploratory analysis including:

- Class distribution analysis
- Random sample inspection
- Text length analysis
- Word count analysis
- Histograms
- Box plots
- Scatter plots
- Summary statistics

Message length and word count were found to be fairly similar across all six emotions, suggesting these simple numerical features do not separate emotions well on their own. This indicates the actual words and phrases within each message are likely more informative for classification than message length alone, pointing towards TF-IDF as the next step.

### Data Preprocessing

Completed preprocessing including:

- Missing value checks (none found)
- Duplicate record removal (686 exact duplicate text-label pairs removed, as they added no new information for training)
- Removal of messages with conflicting emotion labels (22,295 messages removed, reducing the dataset from 416,123 to 371,527 records), to keep this project a single-label classification problem for now
- Feature engineering:
  - emotion
  - text_length
  - word_count

---

## Design Considerations

- Recommendations are optional, not automatic. If a suggested song does not fit, the user simply ignores it, which lowers the real-world cost of a misclassification.
- Not all errors matter equally. Confusing adjacent emotions (e.g. joy and love) is low-stakes, since both might map to similarly toned music. Confusing very different emotions (e.g. anger and fear) would be a more jarring mismatch.
- Class imbalance is present in the dataset (surprise and love are smaller classes), which may affect reliability for less common emotions.
- A confidence threshold could be used in a real product, so low-confidence predictions do not trigger an automatic music suggestion.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Jupyter Notebook
- Scikit-learn (planned for modelling)

---

## Project Structure

mumoji-emotion-classifier/
│
├── data/
│   ├── raw/
│   ├── processed/
│
├── notebooks/
│   ├── 01_data_loading.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_model_training.ipynb
│   ├── 05_model_evaluation.ipynb
│
├── reports/
│
├── figures/
│
├── README.md
│
├── requirements.txt
│
└── .gitignore

---

## Current Status

Assignment 1 requirements complete

Completed:

- Dataset selection
- Dataset exploration
- Exploratory data analysis
- Data preprocessing

Next steps:

- Text vectorisation (TF-IDF)
- Train/test split
- Model training (Logistic Regression, Naive Bayes, Random Forest)
- Model evaluation (accuracy, precision, recall, F1, confusion matrix)
- Model comparison
- Error analysis, focused on which emotions are hardest to classify and why

---

## Future Development

Future work will compare several supervised machine learning algorithms to determine which performs best for multiclass emotion classification, with error analysis focused on which emotions are most often confused and what that means for Mumoji.

Beyond classification, the project may explore extracting key words or phrases from each message (using TF-IDF or a tool such as KeyBERT), so that predicted emotion and extracted keywords together could support either lyric matching or a structured prompt for an AI song-generation model. A pre-trained sentence-embedding model could also be explored later for zero-shot semantic matching, as an alternative to keyword-based methods.

Messages with more than one emotion label were removed from this project to keep the initial pipeline a straightforward single-label multiclass problem. These messages may be reintroduced for future work using a multilabel classification approach, potentially with a transformer-based model, since a single message can genuinely express more than one emotion at once rather than fitting neatly into a single category.
