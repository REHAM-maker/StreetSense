# StreetSense

A civic complaint arrives as free text. Someone has to read it, decide what kind of problem it
is, and send it to the right department. StreetSense does that part of the job and, more
importantly, **decides which complaints it is allowed to route on its own**.

The product is a routing decision with a measured error budget, not a label. At the threshold we
chose, the system routes **56.9%** of complaints automatically and is right on **94.3%** of them;
the other 43.1% go to a person with the model's top three suggestions, and the right answer is in
that list **86.4%** of the time.

Course project, Machine Learning 2026-2027. Team of three.

## The problem

A city complaint desk receives thousands of free-text reports a month. Sorting them by hand is
slow, inconsistent, and the same problem often gets filed five times. The desk needs two things
from a model: a suggestion for the department, and an honest statement of how often that
suggestion is wrong.

## The data

I Change My City complaints log, 2019-2022, Janaagraha (Bengaluru), published by OpenCity.
16,071 complaints, 17 columns, 8.0 MB.

- Source: https://data.opencity.in/dataset/i-change-my-city-data
- License: Creative Commons Attribution Share-Alike. Credit: Vivek Mathew, Haji Shariefullah.
- **Not included in this repository.** The complaints are real and some contain names, phone
  numbers and addresses. `data/README.md` has the three steps to download it.

After cleaning: **16,006 complaints, 17 categories, 2019-01-01 to 2022-07-31**. The 44 published
categories contained duplicates (`Street lighting` / `Streetlights`, `Water Supply` /
`Water Supply and Services`), which we merged; classes under 100 rows are pooled into one
`Rare` class so the confusion matrix stays readable.

## How to run

**Notebook (the model):** open `StreetSense_Model.ipynb` in Colab or Jupyter, put the CSV where
the first cell says (`DATA_PATH`), then Runtime > Run all. It runs in about two minutes and
prints every number quoted below.

**App (the demo):** `pip install -r requirements.txt` then `streamlit run app.py`. It needs only
`artifacts/`, not the data.

## Every model, on the same test split

Train 11,197 / validation 2,447 / test 2,362 rows, split by complaint text so that duplicates
cannot cross between them. Precision, recall and F1 are macro averages over the 17 categories.

| Model | Week | Accuracy | Precision | Recall | F1 (macro) | F1 (weighted) | Train acc. |
|---|---|---|---|---|---|---|---|
| Logistic regression | 4 | **0.800** | 0.655 | 0.590 | **0.613** | **0.791** | 0.988 |
| SVC (linear kernel) | extra | 0.782 | 0.611 | 0.599 | 0.601 | 0.777 | 0.988 |
| MultinomialNB | 7 | 0.796 | **0.687** | 0.535 | 0.566 | 0.779 | 0.868 |
| Gradient boosting (300 terms) | extra | 0.775 | 0.619 | 0.540 | 0.562 | 0.761 | 0.822 |
| Random forest (60 trees) | 6 | 0.784 | 0.682 | 0.502 | 0.540 | 0.764 | 0.989 |
| Decision tree (unlimited depth) | 6 | 0.738 | 0.540 | 0.543 | 0.538 | 0.732 | 0.989 |
| Decision tree (max_depth=30) | 6 | 0.725 | 0.568 | 0.485 | 0.506 | 0.710 | 0.837 |
| KNN (k=15, cosine, scaled) | 5 | 0.726 | 0.642 | 0.412 | 0.466 | 0.700 | 0.779 |
| GaussianNB (numeric features) | 7 | 0.320 | 0.099 | 0.099 | 0.086 | 0.249 | 0.309 |
| Majority class (baseline) | — | 0.332 | 0.020 | 0.059 | 0.029 | 0.165 | 0.316 |

Macro ROC AUC of the best model, one category against the rest: **0.933**.

Logistic regression wins on accuracy and macro-F1. SVC is close and has the best recall on the
small categories. The gap between the two Naive Bayes models is the clearest lesson in the table:
`MultinomialNB` (0.566) is built for word counts, `GaussianNB` (0.086) assumes bell-shaped
features and cannot even take a sparse matrix.

We also measured TF-IDF against the raw term counts, because the Week 2 proposal named TF-IDF:
TF-IDF scored 0.810 accuracy and 0.608 macro-F1 against 0.800 and 0.613 for counts, and the two
gave the same category on 91.2% of test complaints. The notebook prints both rows.

## The routing decision

Confidence is the model's top probability. We fixed the target first (95% accuracy on the
complaints we route), found the largest share that holds it **on the validation set** (56.3%, at a
threshold of 0.983), then refitted the same algorithm on training plus validation and applied
that threshold once to the test set:

| Share routed automatically | 100% | 90% | 80% | 70% | 60% | 50% | 40% | 30% |
|---|---|---|---|---|---|---|---|---|
| Accuracy on the routed ones | 0.798 | 0.849 | 0.896 | 0.921 | 0.937 | 0.952 | 0.961 | 0.965 |

That curve is the product. It says what a desk gets for any amount of automation it is willing
to accept, instead of one accuracy number that hides the trade-off.

The refit is the reason two figures look inconsistent on first reading: the table row is 0.800 for
the model fitted on the 11,197 training rows, and the router the app runs is refitted on training
plus validation (13,644 rows), so it scores 0.798 overall and 0.926 top-3. Same algorithm, more
data, one number each.

## What did not work

**KNN.** It is the weakest of the models that actually learn (macro-F1 0.466 against 0.613 for
logistic regression) and the slowest to run, because every prediction compares the complaint with
11,000 others. The lesson is the curse of dimensionality: with 18,093 term dimensions the nearest
neighbour of a complaint is barely nearer than a random complaint, so "close" stops meaning
"similar topic". Scaling, as week 5 teaches, fixes the arithmetic but not the geometry.

## Limitations

- One Indian city, in English. It says nothing about Egyptian complaints or Arabic text.
- The labels come from the same portal that produced the complaints, so they are the desk's own
  decisions rather than independent ground truth, and the error analysis shows some are wrong.
- Confidence is a raw model probability, not a calibrated frequency.
- Severe imbalance: the top two categories are 57% of the data, which is why macro-F1 (0.613)
  sits far below accuracy (0.798).
- 0.5% of the rows arrived with their text destroyed (`????`) and 84 rows are unusable; they are
  flagged and counted, not silently dropped.

## Repository layout

```
StreetSense_Model.ipynb   the notebook, in course week order, top to bottom
app.py                    the Streamlit demo (the optional sixth deliverable)
clean.py                  the same cleaning as a script, for the app and for reuse
streetsense.py            the notebook as a plain script (same code, easier to diff)
artifacts/                model.joblib, metadata.json, model_scores.csv (no text inside)
                          the app also finds these three next to app.py, so either layout runs
screenshot-home.png       the interface before a complaint is typed
screenshot-auto-routed.png  a confident complaint routed automatically
screenshot-needs-human.png  a confident-sounding complaint that still goes to a person
data/README.md            where to get the data; the CSV is not committed to the repo
requirements.txt          pinned versions
HOW_TO_SUBMIT.md          the submission steps in order, in Arabic
COLAB_CELLS_AR.md         the notebook rebuilt cell by cell, in Arabic, to type in Colab
EXPLANATION_AR.md         the whole project explained, in Arabic, cell by cell
PROPOSAL_REVISION.md      what to change in the Week 2 proposal, and the wording
VIDEO_SCRIPT.md           the 300-second video, with the seconds for each part
SLIDES.md                 the updated slides, slide by slide
```

## Screenshots

All three are the real interface, captured from the running app.

| File | What it shows |
|---|---|
| `screenshot-home.png` | the page as it opens: header, the complaint box, the four example chips |
| `screenshot-auto-routed.png` | a pothole complaint at 99.2% confidence, routed to a desk automatically |
| `screenshot-needs-human.png` | a street-light complaint at 94.8%, below the 98.3% bar, so it goes to a person with the top three suggestions |

The third one is the point of the project: 94.8% sounds confident, and it still is not enough to
skip a person.

## Team

Built by three students. The notebook is written so that any member can explain any cell: each
section opens with why the step exists, not only what it does.
