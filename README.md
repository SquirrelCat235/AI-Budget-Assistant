# AI Financial Assistant

An AI-powered financial analytics and budgeting application that combines machine learning, retrieval-augmented generation (RAG), and interactive visualizations to analyze spending patterns, forecast expenses, and provide personalized financial insights.


## Features
- **Interactive Financial Dashboard**: Dynamic spending analysis, category breakdowns, and temporal trends powered by Streamlit & Plotly.
- **Predictive Expense Forecasting**: Multi-model forecasting including Linear Regression, PyTorch LSTM, Ridge, and Gradient Boosting.
- **Agentic AI Financial Assistant**: RAG-powered chatbot with Gemini LLM integration for personal finance guidance.
- **Vector Database Retrieval (FAISS)**: Fast semantic search over financial knowledge bases.
- **Data Quality & Validation Pipeline**: Automatic column auto-mapping, anomaly detection, and validation reporting.

## 📊 Dataset

The default **BudgetWise Personal Finance Dataset** is included out-of-the-box in this repository at `data/budgetwise_finance_dataset.csv`.

**Source:** This project uses the dataset from Kaggle.
- 🔗 **Kaggle Dataset:** [BudgetWise Personal Finance Dataset](https://www.kaggle.com/datasets/mohammedarfathr/budgetwise-personal-finance-dataset)

**License:** CC0 (Public Domain)

*Note: You can also upload any custom transaction CSV file directly through the application sidebar.*

## 🚀 Getting Started

1. **Clone the repository**:
   ```bash
   git clone https://github.com/SquirrelCat235/AI-Budget-Assistant
   cd AI-Budget-Assistant
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python -m venv .venv
   # On Windows PowerShell:
   .\.venv\Scripts\activate
   # On Linux/macOS:
   source .venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up the dataset**:
   Download the dataset from Kaggle as described in [Dataset Setup](#-dataset-setup) and place it at `data/budgetwise_finance_dataset.csv`.

5. **Run the application**:
   ```bash
   streamlit run app.py
   ```
