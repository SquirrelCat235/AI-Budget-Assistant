import streamlit as st
import pandas as pd
from typing import List, Dict, Any

def inject_custom_css() -> None:
    """
    Injects custom CSS styling for high-contrast UI metrics and cards.
    """
    st.markdown("""
    <style>
    .big-font {
        font-size:30px !important;
        font-weight: bold;
        margin-bottom: 0px;
    }
    .metric-card {
        background-color: #2E3440;
        color: #ECEFF4;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        text-align: center;
        border: 1px solid #4C566A;
    }
    .metric-card h3 {
        margin-top: 0px;
        color: #8FBCBB;
        font-size: 18px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    </style>
    """, unsafe_allow_html=True)


def generate_recommendations(
    current_month_df: pd.DataFrame,
    total_spent: float,
    top_category: str,
    top_category_amount: float,
    monthly_totals: pd.DataFrame,
    cat_predictions: Dict[str, float],
    next_month_name: str,
    full_df: pd.DataFrame
) -> List[str]:
    """
    Generates intelligent financial recommendations based on historical data, monthly spending, and predictions.
    """
    recommendations = []

    if current_month_df.empty:
        return recommendations

    # 1. High spending category alert (> 40% of budget, excluding Rent)
    if total_spent > 0 and top_category_amount > total_spent * 0.4 and top_category != 'Rent':
        percentage = (top_category_amount / total_spent) * 100
        recommendations.append(
            f"⚠️ Your spending on **{top_category}** makes up {percentage:.1f}% of your budget this month. "
            f"Consider setting a strict limit for this category."
        )

    # 2. Dining out vs Groceries comparison
    dining_cats = ['Dining Out', 'Dining', 'Resto', 'Restaurant']
    grocery_cats = ['Groceries', 'Grocery', 'Food']

    dining = current_month_df[current_month_df['Category'].isin(dining_cats)]['Amount'].sum()
    groceries = current_month_df[current_month_df['Category'].isin(grocery_cats)]['Amount'].sum()

    if dining > groceries and dining > 0:
        recommendations.append(
            "🍔 You spent more on **Dining Out** than **Groceries** this month. "
            "Cooking at home could save you a significant amount next month."
        )

    # 3. Overall trend warning compared to previous month
    if len(monthly_totals) >= 2:
        last_month_spent = monthly_totals.iloc[-2]['Amount']
        if last_month_spent > 0:
            if total_spent > last_month_spent * 1.1:
                recommendations.append(
                    "📈 Your spending this month is up by >10% compared to last month. Watch out for lifestyle inflation!"
                )
            elif total_spent < last_month_spent * 0.9:
                recommendations.append(
                    "🎉 Great job! Your spending is down by more than 10% compared to last month."
                )

    # 4. Predict categories that might overspend next month
    if len(monthly_totals) >= 3 and cat_predictions:
        predicted_top_cat, predicted_top_val = max(cat_predictions.items(), key=lambda x: x[1])
        cat_data_top = full_df[full_df['Category'] == predicted_top_cat].groupby('Month')['Amount'].sum().tail(3).mean()
        
        if predicted_top_cat != 'Rent' and cat_data_top > 0 and predicted_top_val > cat_data_top * 1.15:
            recommendations.append(
                f"🔮 Our model predicts that in {next_month_name} your **{predicted_top_cat}** expenses might rise "
                f"significantly to ~₹{predicted_top_val:,.2f}. Try to cut back early!"
            )

    if not recommendations:
        recommendations.append("✅ Your spending looks balanced this month. Keep up the good work saving!")

    return recommendations
