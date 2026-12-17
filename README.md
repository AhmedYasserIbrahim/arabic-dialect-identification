# Arabic Dialect Identification (NADI 2023, Subtask 1)

Country-level Arabic dialect identification on Twitter data: given a tweet, predict which of 18 Arab countries its dialect comes from. The system combines a fine-tuned MARBERT classifier with a per-country lexicon learned from the training data.

On the NADI 2023 Subtask 1 test set it scores **0.842 macro F1**, a result that would rank 4th on the official shared-task leaderboard.

## Task

[NADI 2023](https://nadi.dlnlp.ai/2023/) Subtask 1 is closed country-level dialect identification. Each tweet carries one of 18 labels: Algeria, Bahrain, Egypt, Iraq, Jordan, Kuwait, Lebanon, Libya, Morocco, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Tunisia, UAE and Yemen. The DEV set has 100 tweets per country (1,800 in total). The task is hard because neighbouring dialects, especially within the Gulf and the Levant, share most of their vocabulary.

## Method

1. **Classifier.** MARBERT, a BERT model pretrained on about 1 billion Arabic tweets, fine-tuned for 18-way classification.
2. **Normalisation.** Remove diacritics and tatweel, URLs, mentions, hashtags and emoji; unify alef, ya and ta marbuta variants and extended letters such as گ, ڤ and پ; and shorten character elongation to two repeats.
3. **Lexicon extraction.** Sample 1,000 normalised training tweets per country and merge each country's tweets into one pseudo-document. TF-IDF over these documents, with cross-dialect stop words removed, ranks the words most specific to each country.
4. **Adaptive lexicon size.** Countries differ in how much distinctive vocabulary they have, so a fixed lexicon size adds noise for some and misses words for others. Each country's lexicon size is set between 20 and 150 words from its type-token ratio. With this rule, 51.8% of sampled training tweets contain a word from their own country's lexicon. Two earlier selection rules, a cut-off at the first sharp drop in TF-IDF score and a per-country threshold of mean + 3.2σ, reached 37.3% and 37.7%.
5. **Fusion.** For each tweet, the lexicon produces a distribution over countries from lexicon-word counts. The final prediction interpolates it with the classifier's softmax: `p = 0.7 · p_MARBERT + 0.3 · p_lexicon`.

Notebook: [`01_marbert_lexicon_fusion.ipynb`](notebooks/01_marbert_lexicon_fusion.ipynb)

### Regional sub-models

The largest confusions were inside the Gulf and the Levant, so separate classifiers were trained for each region ([`02_regional_submodels.ipynb`](notebooks/02_regional_submodels.ipynb)):

| Model | Region | DEV accuracy | DEV macro F1 |
|---|---|---|---|
| CAMeLBERT-mix (POS-GLF) | Gulf, 5 countries | 0.790 | 0.790 |
| MARBERTv2 | Gulf, 5 countries | 0.852 | 0.853 |
| MARBERTv2 | Levant | 0.868 | 0.868 |

MARBERTv2 outperformed CAMeLBERT on the Gulf subset by 6.3 F1 points.

## Results

| Split | Accuracy | Precision | Recall | Macro F1 |
|---|---|---|---|---|
| DEV (MARBERT + lexicon) | 0.857 | 0.86 | 0.86 | 0.86 |
| Test (official scorer) | 0.841 | 0.845 | 0.840 | **0.842** |

Per-country DEV F1 ranges from 0.95 (Egypt, Sudan) and 0.94 (Morocco, Tunisia) down to 0.74 (Bahrain), 0.77 (Kuwait) and 0.78 (Jordan, Palestine). The four lowest are Gulf or Levantine countries, which matches the confusion pattern that motivated the regional models.

Every configuration tried, including the regional models, stayed at or below about 0.86 F1 on DEV. Since gains from model changes had flattened, the next step would be data-centric: cleaning mislabelled tweets and adding synthetic examples for the most confused country pairs.

## Running the notebooks

```bash
pip install -r requirements.txt
```

The NADI 2023 data is distributed by the shared-task organisers and is not included. Place `NADI2023_Subtask1_TRAIN.tsv` and `NADI2023_Subtask1_DEV.tsv` next to the notebooks. Fine-tuned checkpoints (about 600 MB each) are not stored in the repository.

## Team

Ahmed Ibrahim, Syed Fawaz and Ramy Gamal, Prince Sultan University.
