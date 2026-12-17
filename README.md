# Smart Retail AI

An end-to-end retail decision-support application that combines sales analytics, machine learning, inventory planning, retrieval-augmented generation (RAG), and natural language processing. It helps a store manager understand sales trends, anticipate demand, plan stock replenishment, search internal policies, and analyze customer feedback through a single dashboard.

> **Dataset:** The application uses synthetic retail data for 12 products, containing 8,760 daily sales records. Forecasts and recommendations demonstrate the system's functionality and are not validated for real-world purchasing decisions.

## Features

| Module | Functionality |
| --- | --- |
| Sales dashboard | Displays key retail metrics, revenue, sales trends, and low-stock indicators. |
| Demand forecasting | Compares XGBoost and LightGBM models and predicts product-level demand for 1–30 days. Includes SHAP-based explanations for next-day forecasts. |
| Inventory optimization | Estimates demand during supplier lead time and recommends replenishment quantities using current inventory and safety stock. |
| AI retail assistant | Uses Gemini function calling to retrieve inventory information, sales rankings, forecasts, and relevant policy documents. |
| Knowledge base (RAG) | Indexes PDF, DOCX, TXT, and Markdown documents and retrieves relevant passages using semantic similarity. |
| Review analysis | Classifies customer feedback as positive or negative using a pretrained DistilBERT sentiment model. |

## Technology stack

| Layer | Technologies |
| --- | --- |
| Frontend | Streamlit |
| Backend API | Python, FastAPI, Uvicorn |
| Database | PostgreSQL, pgvector, SQLAlchemy |
| Forecasting | XGBoost, LightGBM, pandas, scikit-learn, SHAP |
| Generative AI | Google Gemini SDK, function calling |
| Semantic search | Sentence Transformers (all-MiniLM-L6-v2), pgvector |
| Sentiment analysis | Hugging Face Transformers, DistilBERT, PyTorch |
| Infrastructure and testing | Docker Compose, pytest |

## System architecture and workflow

```mermaid
flowchart TD
    seed["Synthetic retail data"] --> db[("PostgreSQL + pgvector")]
    db --> feat["Feature engineering"]
    feat --> train["Train XGBoost and LightGBM"]
    train --> eval["Chronological validation: MAE, RMSE, WAPE"]
    eval --> model["Saved forecasting model"]

    user["Store manager"] --> ui["Streamlit dashboard"]
    ui <--> api["FastAPI backend"]

    api --> db
    api --> fc["Demand forecast service"]
    model --> fc
    fc --> inv["Reorder recommendations"]
    db --> inv

    api --> rag["Document indexing and retrieval"]
    rag <--> db

    api <--> agent["Gemini retail assistant"]
    agent --> tools["Allow-listed read-only tools"]
    tools --> db
    tools --> fc
    tools --> rag

    api --> nlp["DistilBERT sentiment analysis"]
```

### End-to-end data flow

1. **Data ingestion:** Generate historical sales, product catalog, and inventory records, then store them in PostgreSQL.
2. **Feature engineering:** Transform historical sales into model inputs, including lagged sales (1, 7, 14, and 28 days), rolling averages, and calendar features.
3. **Model training:** Train XGBoost and LightGBM on historical observations. Evaluate both on the latest 30 calendar days and select the model with the lowest MAE.
4. **Forecasting:** Load the selected model and predict daily demand recursively for the requested product and forecast horizon.
5. **Inventory planning:** Combine forecast demand over the supplier lead time with safety stock and available inventory to determine replenishment requirements.
6. **Knowledge retrieval:** Extract text from uploaded documents, split it into chunks, generate 384-dimensional embeddings, and store them in pgvector. Retrieve relevant chunks by cosine distance.
7. **AI assistance:** Gemini selects approved backend functions based on the manager's question. The backend executes the functions and returns the resulting data so the model can formulate a grounded answer.
8. **Review analysis:** Pass customer review text to a pretrained DistilBERT classifier to estimate sentiment and confidence.

The FastAPI backend exposes these services through REST endpoints. Streamlit provides the interface for querying and visualizing their results.

## Demand forecasting and evaluation

The forecasting task is formulated as supervised regression using a global model trained across the 12 demo products. A chronological split is used instead of a random train/test split to respect temporal ordering.

Results from a local training run on the synthetic dataset:

| Model | MAE (units) ↓ | RMSE (units) ↓ | WAPE (%) ↓ |
| --- | ---: | ---: | ---: |
| XGBoost | 3.0527 | 4.3463 | 11.7097 |
| LightGBM | **3.0523** | **4.2991** | **11.7085** |

LightGBM was selected by the training pipeline because it achieved the lowest MAE in this run. The difference between the two models is small; these results should not be interpreted as evidence of superiority on real retail data.

- **MAE:** Average absolute difference between actual and predicted sales.
- **RMSE:** Measures prediction error while giving larger errors greater weight.
- **WAPE:** Total absolute error expressed as a percentage of total actual demand.

An optional PatchTST time-series Transformer experiment is available for further comparison; it is not used by the live forecast endpoint.

## Inventory optimization

The system calculates reorder requirements using forecast demand, lead time, safety stock, and current stock:

```text
Reorder point = Forecast demand during lead time + Safety stock

Recommended order quantity = max(0, Reorder point - Current stock)
```

If inventory falls below the reorder point, the system recommends replenishment. These recommendations are intended as decision support and do not place orders automatically.

## Knowledge base and AI assistant

The retrieval-augmented generation pipeline works as follows:

```mermaid
flowchart LR
    doc["Upload document"] --> chunk["Extract and chunk text"]
    chunk --> emb["Generate embeddings"]
    emb --> store[("pgvector")]
    q["User question"] --> qe["Embed query"]
    qe --> search["Similarity search"]
    store --> search
    search --> context["Relevant document chunks"]
    context --> llm["Gemini"]
    llm --> answer["Grounded response"]
```

The Gemini assistant also retrieves structured retail facts through four allow-listed functions:

- `get_inventory` — retrieve stock levels, lead times, and safety stock.
- `forecast_demand` — request product demand forecasts.
- `get_top_selling_products` — retrieve products ranked by units sold.
- `search_policy_docs` — retrieve relevant passages from indexed documents.

The Knowledge Base tab can be used for document search without a Gemini API key. Gemini is required to generate conversational assistant responses.

## Getting started

### Prerequisites

- Python 3.11
- Docker Desktop with Docker Compose
- Git
- Internet access for the initial dependency and pretrained-model downloads
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) (required only for the AI assistant)

The current version has been tested locally on an Apple Silicon MacBook Air. Windows instructions are included, but the latest revision has not been retested on Windows.

### 1. Clone the repository

```bash
git clone https://github.com/yashgjrn/Smart-Retail-AI.git
cd Smart-Retail-AI
```

### 2. Create and activate a virtual environment

**macOS (Terminal)**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies on either operating system:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Configure the environment

Create a local environment file using the supplied template.

**macOS**

```bash
cp .env.example .env
```

**Windows (PowerShell)**

```powershell
Copy-Item .env.example .env
```

Open `.env`, configure `GEMINI_API_KEY` if using the AI assistant, and select a Gemini model supported by your API key through `GEMINI_MODEL`. Keep the default database configuration when using the included Docker Compose setup.

Never commit `.env` or API keys to version control.

### 4. Start the database

Open Docker Desktop and run:

```bash
docker compose up -d db
docker compose ps
```

Wait for the PostgreSQL container to report a healthy status. The included database image supports the pgvector extension.

### 5. Seed the database and train the models

Run from the project root with the virtual environment activated:

```bash
python -m backend.seed
python -m backend.scripts.train_models
```

This creates the demo records, trains both forecasting models, evaluates their performance, and saves the model artifacts locally under `artifacts/`.

### 6. Start the FastAPI backend

In the first terminal, with the virtual environment activated:

```bash
python -m uvicorn backend.main:app
```

- Backend: http://127.0.0.1:8000
- Interactive API documentation: http://127.0.0.1:8000/docs
- Health endpoint: http://127.0.0.1:8000/health

Keep the backend terminal running.

### 7. Start the Streamlit frontend

Open a second terminal in the project directory, activate the virtual environment as described in Step 2, and run:

```bash
streamlit run frontend/app.py
```

Open http://localhost:8501 to use the application.

For subsequent sessions, start Docker Desktop, the database container, the backend, and the frontend. Seeding and training are only necessary when initializing or refreshing the database and models.

## Try the application

- **Overview:** Explore the store's sales, revenue, and product metrics.
- **Demand Forecast:** Select Whole Milk 1L and generate a seven-day forecast.
- **Inventory:** Refresh the reorder recommendations and compare current stock with each product's reorder point.
- **Knowledge Base:** Upload `data/demo_docs/inventory_policy.txt`, index it, and search for the store's reorder policy.
- **AI Assistant:** Ask "Which products sold the most units over the last 30 days?" or "What is the expected demand for Whole Milk 1L over the next seven days?"
- **Review Analysis:** Enter a positive or negative customer review and inspect the predicted sentiment.

## API overview

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Check backend status |
| GET | `/api/products` | List products |
| GET | `/api/dashboard/summary` | Retail dashboard metrics |
| GET | `/api/sales/trend?days=30` | Sales trend |
| GET | `/api/forecast?days=7&product_id=1` | Generate demand forecast |
| GET | `/api/forecast/explain?product_id=1` | Explain next-day prediction with SHAP |
| GET | `/api/inventory/recommendations` | Get inventory recommendations |
| POST | `/api/documents/upload` | Index a document |
| POST | `/api/documents/search` | Retrieve relevant document chunks |
| POST | `/api/chat` | Ask the AI assistant |
| POST | `/api/reviews/analyze` | Classify review sentiment |

## Project structure

```text
Smart-Retail-AI/
├── backend/                   # API, database models and business logic
│   ├── services/              # Forecasting, RAG, AI and NLP services
│   ├── scripts/               # Model training scripts
│   ├── config.py              # Application configuration
│   ├── main.py                # FastAPI entry point
│   └── seed.py                # Synthetic retail data generation
├── frontend/
│   └── app.py                 # Streamlit dashboard
├── data/
│   └── demo_docs/             # Sample policy documents
├── tests/                     # Automated tests
├── .env.example               # Environment configuration template
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Testing

With the virtual environment activated, run:

```bash
python -m pytest tests/ -q
```

Both existing automated tests passed during local validation. The dashboard modules were also manually tested. This is a functional demonstration, not a comprehensive production acceptance test.

## Limitations and future improvements

- **Synthetic data:** Validate the pipeline on real transaction data and incorporate promotions, holidays, stockouts, and supplier constraints.
- **Recursive forecasts:** Errors may accumulate over longer horizons. Compare direct multi-horizon models and add prediction intervals.
- **Inventory model:** Include open purchase orders, variable lead times, service-level targets, and ordering costs for more realistic replenishment decisions.
- **AI assistant:** Function calling and document-based retrieval reduce hallucinations but do not eliminate them. Add systematic grounding and retrieval evaluations.
- **Sentiment analysis:** The binary classifier does not distinguish mixed opinions about different aspects of a purchase. Aspect-based sentiment analysis would provide more actionable feedback.
- **Deployment:** Add authentication, broader automated testing, monitoring, and continuous integration before real-world use.
