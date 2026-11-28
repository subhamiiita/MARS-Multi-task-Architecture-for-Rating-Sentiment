# MARS: Multi-task Architecture for Rating and Sentiment

PyTorch implementation of **"Multi-Task Deep Learning for Joint Rating Prediction and
Sentiment Classification in E-Commerce Recommendation Systems"** by Amrut Tallur and Ansh
Batra, *International Journal of Computer Sciences and Engineering*, 14(8), 22-28, 2026.
[doi:10.26438/ijcse.v14i8.7487](https://doi.org/10.26438/ijcse.v14i8.7487)

One model predicts both the star rating (1-5) and the sentiment (negative, neutral,
positive) of a product review.

```
user ID     -> user embedding    ─┐
product ID  -> product embedding ─┼─> fusion MLP (256 -> 128) ─┬─> rating head    -> 4·σ(x)+1
review text -> DistilBERT [CLS]  ─┘                            └─> sentiment head -> 3 classes
```

Loss: `L = λr · MSE(rating) + λs · CrossEntropy(sentiment)`, with `λr = λs = 1`.

## Setup

Python 3.9 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first training run downloads `distilbert-base-uncased` from Hugging Face.

## Data

The dataset is not included. The paper uses Amazon product reviews; place a CSV, TSV or
JSON-lines file (optionally gzipped) in `data/raw/`, then run:

```bash
python prepare_data.py --input data/raw/reviews.csv --output data/reviews.csv
```

Column names are detected for these layouts:

| Field | Recognised names |
|---|---|
| user | `user_id`, `reviewerID`, `reviews.username`, `customer_id` |
| product | `product_id`, `parent_asin`, `asin`, `asins`, `id` |
| rating | `rating`, `overall`, `reviews.rating`, `star_rating` |
| title (optional) | `title`, `summary`, `reviews.title`, `review_headline` |
| text | `text`, `reviewText`, `reviews.text`, `review_body` |

Use `--user-column`, `--product-column`, `--rating-column`, `--title-column` or
`--text-column` for other names. The script prints the statistics of Table 1, so you can
compare your file with the paper's.

Preprocessing concatenates title and body, drops reviews without a valid rating or any
text, and derives sentiment from the rating: 1-2 negative, 3 neutral, 4-5 positive.

## Usage

Train the full multi-task model:

```bash
python train.py --data data/reviews.csv --variant multitask
```

Run all baselines and ablations and write Tables 2-4 to `runs/tables.md`:

```bash
python run_experiments.py --data data/reviews.csv --seeds 42 43 44
```

Plot the loss curves (Figure 2) and the t-SNE of the fused representation (Figure 3):

```bash
python visualize.py --run-dir runs/multitask/seed42 --data data/reviews.csv
```

Predict for a single review:

```bash
python predict.py --run-dir runs/multitask/seed42 --text "Great tablet, my kids love it"
```

`--limit 500 --epochs 1` gives a quick trial run. `python train.py --help` lists all options.

### Variants

| `--variant` | Paper name | Inputs | Tasks |
|---|---|---|---|
| `multitask` | Multi-Task (Ours) | user, product, text | rating, sentiment |
| `mf` | Matrix Factorization | user, product | rating |
| `distilbert_rating` | DistilBERT (Rating) | text | rating |
| `distilbert_sentiment` | DistilBERT (Sentiment) | text | sentiment |
| `st_rating` | ST-Rating | user, product, text | rating |
| `st_sentiment` | ST-Sentiment | user, product, text | sentiment |
| `no_user` | w/o user embeddings | product, text | rating, sentiment |
| `no_product` | w/o product embeddings | user, text | rating, sentiment |
| `no_text` | w/o text encoder | user, product | rating, sentiment |
| `no_fusion` | w/o fusion layer | user, product, text | rating, sentiment |

## Implementation choices

Taken from the paper: DistilBERT, 128-token limit, fusion sizes 256 and 128, AdamW,
learning rate 2e-5, weight decay 0.01, batch size 16, gradient clipping at 1.0, equal task
weights, 3 epochs, early stopping on validation RMSE, and a stratified 80/20 split.

The paper does not specify the following, so these are choices made here:

| Setting | Value | Note |
|---|---|---|
| ID embedding size `d` | 128 | gives 67.5M parameters for the multi-task model, as in Table 2 |
| Task head hidden size | 64 | consistent with the same count |
| MF factor size | 64 | gives 0.4M parameters, as in Table 2 |
| MF training | lr 5e-3, up to 30 epochs, patience 3 | includes global mean, user and product biases |
| Dropout | 0.1 | |
| Validation set | 10% of the training split | |
| Early-stopping patience | 1 | sentiment-only models monitor validation cross-entropy |
| Unknown IDs | fixed zero vector | applies to IDs absent from the training split |
| Text-only baselines | `[CLS]` -> task head | no fusion layer |
| Without fusion | concatenated inputs -> task heads | |

Notes:

- The single-task models built here have about 67.5M parameters, since removing one small
  head changes the count very little. Table 2 lists 67.2M.
- The paper does not say how the overall F1-score is averaged, so both macro and weighted
  F1 are reported.
- The learning rate of 2e-5 applies to all neural parameters. It is low for newly
  initialised embeddings and heads, particularly in `no_text`. `--head-lr 1e-3` sets a
  separate rate for everything outside the encoder; report it if you use it.

## Results reported in the paper

These numbers are copied from the paper. They have **not** been reproduced with this code.

| Model | RMSE | MAE | Accuracy | F1 | Params (M) |
|---|---|---|---|---|---|
| MF | 1.24 | 0.98 | - | - | 0.4 |
| DistilBERT (Rating) | 0.93 | 0.74 | - | - | 66.4 |
| DistilBERT (Sentiment) | - | - | 83.2% | 0.812 | 66.4 |
| ST-Rating | 0.92 | 0.73 | - | - | 67.2 |
| ST-Sentiment | - | - | 84.1% | 0.823 | 67.2 |
| Multi-Task | 0.91 | 0.72 | 84.5% | 0.831 | 67.5 |

Your results will depend on the exact data file, split and random seed.

## Tests

The tests run offline, using a tiny randomly initialised DistilBERT and synthetic reviews.

```bash
python -m unittest discover -s tests -v
```

## Project layout

```
mars/                 config, data, model, metrics, training engine, report tables
prepare_data.py       raw reviews -> cleaned CSV
train.py              train and test one variant
run_experiments.py    Tables 2-4
visualize.py          Figures 2 and 3
predict.py            inference on one review
tests/                unit and end-to-end tests
```

## Citation

```bibtex
@article{tallur2026multitask,
  title   = {Multi-Task Deep Learning for Joint Rating Prediction and Sentiment
             Classification in E-Commerce Recommendation Systems},
  author  = {Tallur, Amrut and Batra, Ansh},
  journal = {International Journal of Computer Sciences and Engineering},
  volume  = {14},
  number  = {8},
  pages   = {22--28},
  year    = {2026},
  doi     = {10.26438/ijcse.v14i8.7487}
}
```
