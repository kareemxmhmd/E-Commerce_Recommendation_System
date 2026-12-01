# E-Commerce Recommendation System

A clean, lightweight, end-to-end product recommendation system built with **Pandas**, **Scikit-learn**, **Keras (`Sequential` Dense Neural Network)**, and **FastAPI**.

---

## 1. The Why (Business Problem)

Increase click-through rate (**CTR**) and user engagement across an e-commerce catalog of **4,000 items** and **8,000 users** by recommending the most relevant **in-stock (`stock > 0`)** products for each user—including unseen **cold-start users**—through a simple FastAPI service ready to integrate with any web or mobile backend.

---

## 2. High-Level Architecture

The pipeline is structured into four straightforward stages:

1. **Data Preparation (`src/data.py`)**
   - Loads `users.parquet` (8,000 rows), `items.parquet` (4,000 rows), and `impressions.parquet` (718,850 raw rows; sampled up to `200,000` by default for fast training) with **Pandas**.
   - Performs a stratified `80/20` train/test split and computes `item_click_rate` and `user_click_rate` strictly from the training split.
   - Encodes categorical features (`city`, `device`, `language`, `category_id`, `brand`) using `OneHotEncoder(handle_unknown="ignore")` and scales numerical features (`price`, `stock`, `item_click_rate`, `user_click_rate`) using `StandardScaler` inside a Scikit-learn `ColumnTransformer`.

2. **Neural Network Model (`src/model.py`)**
   - A simple **Keras `Sequential`** MLP using `Dense` layers to predict click probability:
     ```text
     Input -> Dense(64, relu) -> Dropout(0.2) -> Dense(32, relu) -> Dense(1, sigmoid)
     ```
   - Compiled with `Adam(learning_rate=1e-3)` and `binary_crossentropy`.

3. **Training & Artifacts (`src/train.py`)**
   - Trains the Keras model, evaluates it on the held-out test set, and saves:
     - `artifacts/model.keras`
     - `artifacts/preprocessor.joblib`
     - `artifacts/stats.joblib`
     - `artifacts/metrics.json`

4. **Serving & Deployment (`src/predict.py`, `api/main.py`, `Dockerfile`)**
   - `Recommender` loads the saved artifacts, filters out-of-stock items (`stock > 0`), and ranks candidates via `model.predict()`.
   - **FastAPI** exposes CORS-enabled REST endpoints (`/`, `/health`, `/recommend`, `/recommend/{user_id}`, `/predict`) and is packaged with a lightweight `Dockerfile`.

---

## 3. Trade-offs & Design Decisions

| Decision | Alternative Rejected | Rationale & Trade-off |
| :--- | :--- | :--- |
| **Keras `Sequential` (`Dense` layers) + `OneHotEncoder`** | Two-Tower architecture + Embeddings + IPW Position Debiasing | Keeps the model simple, readable, and easy to maintain, at the cost of not learning dedicated ID embeddings or correcting display position bias. |
| **Pandas + Scikit-learn outside the model** | Polars + custom serializable Keras preprocessing layers | Uses widely understood ML tooling and simplifies debugging, while requiring `preprocessor.joblib` alongside `model.keras` at inference time. |
| **Train-split `user_click_rate` & `item_click_rate` features** | Raw IDs only or real-time interaction streams | Provides behavioral signal without ID embeddings, though computing CTR across the full training split before Keras's `validation_split` can inflate validation AUC relative to test AUC. |
| **Full in-stock catalog scoring per request** | Two-stage retrieval (ANN/FAISS) + re-ranking | Simple and exact for ~3,676 in-stock items, but would require a candidate-generation stage as the catalog grows to hundreds of thousands of items. |
| **No MLflow / Prometheus / Drift stack** | Full MLOps tracking & observability platform | Minimizes dependencies and operational overhead for a lightweight service, trading off experiment tracking and production monitoring. |

---

## 4. Impact & Limitations

### Impact
- Clean, modular codebase (`4` core Python modules in `src/` + `api/main.py` + `Dockerfile`).
- Test-split evaluation (on 20% of a `200,000`-row sample, 5 epochs):
  - **Accuracy**: `0.8595`
  - **Loss**: `0.4267`
  - **ROC-AUC**: `0.5833`
- Verified with `10` unit and integration tests across `tests/` (`python -m unittest discover -s tests -p "test_*.py" -v` — all passing in `2.763s`).
- Handles **cold-start users** gracefully via `handle_unknown="ignore"` and `global_ctr` fallback.

### Limitations
1. **Validation vs. Test AUC Gap**: Training validation ROC-AUC reached `~0.755` compared to `0.5833` on the test split because CTR aggregates were computed over the full training split prior to Keras's `validation_split`, and random splitting does not enforce chronological order.
2. **Seen-Item Filtering**: Recommendations currently filter only `stock > 0` and do not exclude items a user previously viewed or purchased.
3. **Catalog Scalability**: Scoring every in-stock item on each request works well for a few thousand items, but larger catalogs would need candidate retrieval or caching.
4. **Static In-Memory State**: User/item tables and CTR stats are loaded at startup; live user interactions are not reflected until retraining.

---