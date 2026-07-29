import pandas as pd
from typing import Any, Dict

# Import forecasting utilities lazily to avoid circular imports in Streamlit
def expense_summary(df: pd.DataFrame) -> str:
    """Summarize total spending and top category."""
    total = df['Amount'].sum()
    top_cat = df.groupby('Category')['Amount'].sum().idxmax()
    top_amount = df.groupby('Category')['Amount'].sum().max()
    return f"Total spent: ₹{total:,.2f}. Highest category: {top_cat} (₹{top_amount:,.2f})."

def run_forecast(df: pd.DataFrame, model_type: str) -> str:
    """Execute the selected forecasting model and return a short description."""
    # Import inside function to avoid import-time side effects
    from models.forecasting import predict_linear_regression, train_and_predict_lstm
    if model_type.startswith("Linear"):
        pred, _, _, _ = predict_linear_regression(df, num_months_pred=1)
        return f"Linear Regression predicts next month spending of ₹{pred:,.2f}."
    elif model_type.startswith("LSTM"):
        pred_df, _, err = train_and_predict_lstm(df)
        if err:
            return f"LSTM forecasting error: {err}"
        # pred_df contains a column 'Date' and 'Amount'
        next_month = pred_df.iloc[-1]['Date'].strftime('%B %Y')
        amount = pred_df.iloc[-1]['Amount']
        return f"LSTM predicts {next_month} spending of ₹{amount:,.2f}."
    else:
        return "Unsupported model type."

def dashboard_insights(df: pd.DataFrame) -> str:
    """Generate a concise insight string for the dashboard."""
    monthly = df.groupby(df['Date'].dt.to_period('M'))['Amount'].sum()
    highest_month = monthly.idxmax().strftime('%B %Y')
    highest_amount = monthly.max()
    return f"Highest spending month: {highest_month} with ₹{highest_amount:,.2f}."

def rag_search(query: str, df: pd.DataFrame) -> Dict[str, Any]:
    """Perform RAG retrieval on the active dataset.
    Returns a dict with 'context' and 'sources'.
    """
    from rag.retriever import get_dataset_index, retrieve_context
    # Build or fetch dataset index (the caller may cache it in session_state)
    dataset_index = get_dataset_index(df)
    context, sources = retrieve_context(query, df, mode='dataset', dataset_index=dataset_index)
    return {"context": context, "sources": sources}

def personalized_recommendations(df: pd.DataFrame) -> str:
    """Generate personalized financial recommendations using existing logic."""
    # The main app defines generate_recommendations; import lazily
    from utils.recommendations import generate_recommendations
    recs = generate_recommendations(
        current_month_df=None,
        total_spent=df['Amount'].sum(),
        top_category=None,
        top_category_amount=None,
        monthly_totals=None,
        cat_predictions=None,
        next_month_name=None,
        full_df=df,
    )
    if not recs:
        return "No recommendations available."
    return " ".join(recs)
def savings_recommendations(df: pd.DataFrame, target_amount: float) -> str:
    """Generate savings recommendations to meet a target reduction.

    - Avoid essential fixed expense categories unless the user explicitly asks for them.
    - Suggest realistic reductions from discretionary categories based on their current spend.
    - Return a formatted multi‑line string with category, amount, and short rationale.
    """
    # Define categories considered essential (should rarely be reduced)
    essential_categories = {
        "rent",
        "mortgage",
        "utilities",
        "electricity",
        "water",
        "internet",
        "insurance",
        "taxes",
        "loan",
        "debt",
        "phone",
    }

    # Aggregate spend per category
    cat_spend = df.groupby("Category")["Amount"].sum().reset_index()
    # Lowercase for comparison
    cat_spend["cat_lower"] = cat_spend["Category"].str.lower()
    # Separate discretionary vs essential
    discretionary = cat_spend[~cat_spend["cat_lower"].isin(essential_categories)].copy()
    discretionary = discretionary.sort_values("Amount", ascending=False)

    remaining = target_amount
    recommendations = []
    for _, row in discretionary.iterrows():
        if remaining <= 0:
            break
        # Maximum we could realistically cut from this category (e.g., 50% of its spend)
        max_cut = row["Amount"] * 0.5
        cut = min(max_cut, remaining)
        if cut <= 0:
            continue
        recommendations.append(
            f"- Reduce **{row['Category']}** by ₹{cut:,.2f} (up to 50% of current spend)."
        )
        remaining -= cut

    # If we couldn't meet the target with discretionary categories, fallback to essential ones
    if remaining > 0:
        essential = cat_spend[cat_spend["cat_lower"].isin(essential_categories)].copy()
        essential = essential.sort_values("Amount", ascending=False)
        for _, row in essential.iterrows():
            if remaining <= 0:
                break
            # Suggest a smaller cut for essential categories (e.g., 20%)
            max_cut = row["Amount"] * 0.2
            cut = min(max_cut, remaining)
            if cut <= 0:
                continue
            recommendations.append(
                f"- Reduce **{row['Category']}** by ₹{cut:,.2f} (up to 20% of current spend, essential category)."
            )
            remaining -= cut

    if not recommendations:
        return "Unable to generate savings recommendations for the requested amount."
    # Add summary line
    total_suggested = target_amount - remaining
    summary = f"**Total suggested savings:** ₹{total_suggested:,.2f} (target was ₹{target_amount:,.2f})."
    return "\n".join([summary] + recommendations)

