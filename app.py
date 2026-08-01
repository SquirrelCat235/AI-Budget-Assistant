import os
import io
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Imports from modular architecture
from utils.preprocessing import load_and_preprocess_data
from agent.financial_agent import FinancialAssistant
from utils.helpers import inject_custom_css, generate_recommendations
from utils.validation import validate_dataset
from utils.splitting import chronological_split
from utils.evaluation import evaluate_model, compare_models
from models.forecasting import (
    predict_linear_regression,
    train_and_predict_lstm,
    evaluate_lr_on_split,
    evaluate_lstm_on_split,
    TORCH_AVAILABLE,
)

# ═══════════════════════════════════════════════════════════════════════
# 1. Page Configuration & Theme Setup
# ═══════════════════════════════════════════════════════════════════════
st.set_page_config(page_title="AI Budget Analyser", page_icon="💸", layout="wide")
inject_custom_css()

st.title("💸 AI-Powered Budget Analyzer & Predictor")
st.markdown(
    "Analyze your spending patterns, predict next month's expenses, "
    "and get personalized financial recommendations."
)

# ═══════════════════════════════════════════════════════════════════════
# 2. Data Source Selection & Ingestion
# ═══════════════════════════════════════════════════════════════════════
st.sidebar.header("📂 Data Source")
data_source = st.sidebar.radio(
    "Choose dataset",
    ["Built-in BudgetWise Dataset", "Upload CSV"],
    index=0,
)

uploaded_file = None
if data_source == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader(
        "Upload CSV (Date, Category, Amount)", type=["csv"]
    )
    if uploaded_file is None:
        st.info("⬆️ Please upload a CSV file using the sidebar to get started.")
        st.stop()

default_data_path = os.path.join("data", "budgetwise_finance_dataset.csv")

if data_source == "Built-in BudgetWise Dataset" and not os.path.exists(default_data_path):
    st.warning("⚠️ The built-in BudgetWise dataset could not be found.")
    st.markdown(
        "Please **Upload a CSV** using the sidebar, or download the default dataset "
        "from the Kaggle link provided in the README and place it at "
        "`data/budgetwise_finance_dataset.csv`."
    )
    st.stop()

# ═══════════════════════════════════════════════════════════════════════
# 3. Validation & Cleaning Pipeline
# ═══════════════════════════════════════════════════════════════════════
try:
    file_source = uploaded_file if uploaded_file is not None else default_data_path
    df, val_summary, val_errors = validate_dataset(file_source)

    if val_errors:
        for err in val_errors:
            st.error(f"❌ {err}")
        st.stop()

    mapped_info = val_summary.get("mapped_info", {})
    if mapped_info and uploaded_file is not None:
        st.sidebar.success(
            f"Auto-mapped columns: "
            f"{', '.join([f'{k} → {v}' for k, v in mapped_info.items()])}"
        )
    elif uploaded_file is None:
        st.sidebar.info("Using default BudgetWise Dataset.")

except Exception as e:
    st.error(f"Error loading or preprocessing dataset: {str(e)}")
    st.stop()

if df.empty:
    st.error("No valid transaction data found after preprocessing.")
    st.stop()

# ═══════════════════════════════════════════════════════════════════════
# 4. Validation Summary (visible before dashboard)
# ═══════════════════════════════════════════════════════════════════════
st.subheader("✅ Dataset Validation Summary")
vs = val_summary
sum_col1, sum_col2, sum_col3, sum_col4 = st.columns(4)
with sum_col1:
    st.metric("Total Rows", vs.get("total_rows", 0))
with sum_col2:
    st.metric("Valid Rows", vs.get("valid_rows", 0))
with sum_col3:
    st.metric("Duplicates Removed", vs.get("duplicate_rows_removed", 0))
with sum_col4:
    st.metric("Invalid Rows Removed", vs.get("invalid_rows_removed", 0))

with st.expander("📋 Detailed Data Quality Report"):
    report_data = {
        "Metric": [
            "Total Rows (raw)",
            "Valid Rows (after cleaning)",
            "Duplicate Rows Removed",
            "Missing Values Handled",
            "Invalid Dates Removed",
            "Future Dates Detected",
            "Invalid Amounts Removed",
            "Invalid Rows Removed",
            "Number of Users",
            "History Length (months)",
            "Earliest Date",
            "Latest Date",
        ],
        "Value": [
            vs.get("total_rows", 0),
            vs.get("valid_rows", 0),
            vs.get("duplicate_rows_removed", 0),
            vs.get("missing_values_handled", 0),
            vs.get("invalid_dates_removed", 0),
            vs.get("future_dates_detected", 0),
            vs.get("invalid_amounts_removed", 0),
            vs.get("invalid_rows_removed", 0),
            vs.get("num_users", 1),
            vs.get("history_months", 0),
            vs.get("earliest_date", "N/A"),
            vs.get("latest_date", "N/A"),
        ],
    }
    st.table(pd.DataFrame(report_data))

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════
# 5. User Detection & Selection
# ═══════════════════════════════════════════════════════════════════════
if "User_ID" not in df.columns:
    df["User_ID"] = "All"

unique_users = sorted(df["User_ID"].unique())
if len(unique_users) > 1:
    st.sidebar.header("👤 User Selection")
    selected_user = st.sidebar.selectbox("Select User", options=unique_users)
else:
    selected_user = unique_users[0]

# Filter for the selected user
df = df[df["User_ID"] == selected_user].copy()

if df.empty:
    st.error("No data for the selected user.")
    st.stop()

# ═══════════════════════════════════════════════════════════════════════
# 6. Dataset Summary
# ═══════════════════════════════════════════════════════════════════════
st.subheader("📊 Dataset Summary")
ds_col1, ds_col2, ds_col3 = st.columns(3)
with ds_col1:
    source_label = "Built-in Dataset" if uploaded_file is None else "Uploaded Dataset"
    st.metric("Data Source", source_label)
    st.metric("Selected User", str(selected_user))
with ds_col2:
    user_earliest = df["Date"].min().strftime("%Y-%m-%d")
    user_latest = df["Date"].max().strftime("%Y-%m-%d")
    st.metric("Earliest Date", user_earliest)
    st.metric("Latest Date", user_latest)
with ds_col3:
    user_history_months = df["Month"].nunique()
    st.metric("Transactions", len(df))
    st.metric("History (months)", user_history_months)

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════
# 7. History Validation & Forecast Confidence
# ═══════════════════════════════════════════════════════════════════════
forecasting_enabled = True
if user_history_months >= 12:
    forecast_confidence = "🟢 HIGH"
    confidence_color = "#A3BE8C"
elif user_history_months >= 6:
    forecast_confidence = "🟡 MEDIUM"
    confidence_color = "#EBCB8B"
elif user_history_months >= 3:
    forecast_confidence = "🟠 LOW"
    confidence_color = "#D08770"
else:
    forecast_confidence = "🔴 INSUFFICIENT"
    confidence_color = "#BF616A"
    forecasting_enabled = False

# ═══════════════════════════════════════════════════════════════════════
# 8. Sidebar Month Filter (for dashboard)
# ═══════════════════════════════════════════════════════════════════════
st.sidebar.header("📅 Filters")
selected_month = st.sidebar.selectbox(
    "Select Month for Analysis",
    options=sorted(df["Month"].unique(), reverse=True),
)

# ═══════════════════════════════════════════════════════════════════════
# 9. Data Processing for Dashboard
# ═══════════════════════════════════════════════════════════════════════
current_month_df = df[df["Month"] == selected_month]
total_spent = current_month_df["Amount"].sum()
category_breakdown = (
    current_month_df.groupby("Category")["Amount"]
    .sum()
    .reset_index()
    .sort_values(by="Amount", ascending=False)
)

top_category = (
    category_breakdown.iloc[0]["Category"] if not category_breakdown.empty else "N/A"
)
top_category_amount = (
    category_breakdown.iloc[0]["Amount"] if not category_breakdown.empty else 0.0
)

# ═══════════════════════════════════════════════════════════════════════
# 10. Historical Dashboard Metrics
# ═══════════════════════════════════════════════════════════════════════
st.header(f"📊 Historical Dashboard - {selected_month}")
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        f'<div class="metric-card"><h3>Total Spent</h3>'
        f'<p class="big-font">₹{total_spent:,.2f}</p></div>',
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        f'<div class="metric-card"><h3>Top Category</h3>'
        f'<p class="big-font">{top_category}</p></div>',
        unsafe_allow_html=True,
    )
with col3:
    st.markdown(
        f'<div class="metric-card"><h3>Top Spend</h3>'
        f'<p class="big-font">₹{top_category_amount:,.2f}</p></div>',
        unsafe_allow_html=True,
    )

st.write("<br>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
# 11. Dashboard Visualizations
# ═══════════════════════════════════════════════════════════════════════
col1, col2 = st.columns(2)

with col1:
    st.subheader("Spending by Category")
    if not category_breakdown.empty:
        fig_pie = px.pie(
            category_breakdown,
            values="Amount",
            names="Category",
            hole=0.5,
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        fig_pie.update_layout(
            margin=dict(t=0, b=0, l=0, r=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#ECEFF4",
        )
        st.plotly_chart(fig_pie, width="stretch")
    else:
        st.info("No data for pie chart.")

with col2:
    st.subheader("Daily Spending Over Time")
    daily_spending = (
        current_month_df.groupby(current_month_df["Date"].dt.date)["Amount"]
        .sum()
        .reset_index()
    )
    if not daily_spending.empty:
        fig_line = px.line(
            daily_spending,
            x="Date",
            y="Amount",
            markers=True,
            line_shape="spline",
            color_discrete_sequence=["#88C0D0"],
        )
        fig_line.update_layout(
            margin=dict(t=0, b=0, l=0, r=0),
            xaxis_title="Date",
            yaxis_title="Amount (₹)",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#ECEFF4",
        )
        st.plotly_chart(fig_line, width="stretch")
    else:
        st.info("No data for line chart.")

# ═══════════════════════════════════════════════════════════════════════
# 12. Time-Series Splitting
# ═══════════════════════════════════════════════════════════════════════
st.markdown("---")

train_df, val_df, test_df, split_summary = chronological_split(df)

with st.expander("📐 Time-Series Split Summary"):
    split_data = {
        "Set": ["Training", "Validation", "Testing"],
        "Period": [
            split_summary["training_period"],
            split_summary["validation_period"],
            split_summary["testing_period"],
        ],
        "Samples": [
            split_summary["training_samples"],
            split_summary["validation_samples"],
            split_summary["testing_samples"],
        ],
    }
    st.table(pd.DataFrame(split_data))
    st.caption(
        "Data is split chronologically (no shuffling). "
        "Scalers and transformers are fit only on the training set."
    )

# ═══════════════════════════════════════════════════════════════════════
# 13. Expense Prediction Setup
# ═══════════════════════════════════════════════════════════════════════
latest_month = pd.to_datetime(df["Month"].max())
next_month_name = (latest_month + pd.DateOffset(months=1)).strftime("%B %Y")

st.header(f"🔮 Expense Prediction for {next_month_name}")

# Show confidence
st.markdown(
    f'<p style="font-size:18px;">Forecast Confidence: '
    f'<span style="color:{confidence_color}; font-weight:bold;">'
    f"{forecast_confidence}</span> "
    f"({user_history_months} months of history)</p>",
    unsafe_allow_html=True,
)

if not forecasting_enabled:
    st.warning(
        f"⚠️ Forecasting requires at least **3 months** of historical data. "
        f"This user has only **{user_history_months} month(s)**. "
        f"Please add more data or select a user with a longer history."
    )

st.sidebar.markdown("---")
st.sidebar.header("⚙️ Prediction Settings")

if TORCH_AVAILABLE:
    model_options = ["Linear Regression (Trend)", "LSTM (Advanced AI Model)"]
else:
    model_options = ["Linear Regression (Trend)"]

model_type = st.sidebar.selectbox(
    "Model Type",
    model_options,
    disabled=not forecasting_enabled,
)
if not TORCH_AVAILABLE:
    st.sidebar.warning("⚠️ Install PyTorch to unlock LSTM forecasting.")

monthly_totals = df.groupby("Month")["Amount"].sum().reset_index()
monthly_totals["Month_Date"] = pd.to_datetime(monthly_totals["Month"])
monthly_totals = monthly_totals.sort_values("Month_Date").reset_index(drop=True)

cat_predictions: dict = {}
predicted_amount = 0.0
lr_eval_metrics = None
lstm_eval_metrics = None

# ═══════════════════════════════════════════════════════════════════════
# 14. Model Training, Evaluation & Prediction
# ═══════════════════════════════════════════════════════════════════════

if forecasting_enabled:

    # ------------------------------------------------------------------
    # 14a. Model Evaluation on Test Set
    # ------------------------------------------------------------------
    with st.expander("📈 Model Evaluation (Test Set Performance)"):
        # LR evaluation
        lr_y_true, lr_y_pred = evaluate_lr_on_split(train_df, test_df)
        if len(lr_y_true) > 0:
            lr_eval_metrics = evaluate_model(lr_y_true, lr_y_pred, include_r2=True)
        else:
            lr_eval_metrics = {"MAE": None, "RMSE": None, "R²": None}

        # LSTM evaluation
        if TORCH_AVAILABLE:
            eval_progress = st.progress(0)
            eval_status = st.empty()

            def eval_lstm_progress(progress, epoch, total_epochs, loss):
                eval_progress.progress(progress)
                eval_status.text(
                    f"⚡ Evaluating LSTM: Epoch {epoch}/{total_epochs} | Loss: {loss:.5f}"
                )

            lstm_y_true, lstm_y_pred, lstm_err = evaluate_lstm_on_split(
                train_df,
                test_df,
                epochs=100,
                seq_len=7,
                lr=0.01,
                progress_callback=eval_lstm_progress,
            )
            eval_progress.empty()
            eval_status.empty()

            if lstm_err:
                st.warning(f"LSTM evaluation: {lstm_err}")
                lstm_eval_metrics = {"MAE": None, "RMSE": None, "R²": None}
            elif len(lstm_y_true) > 0:
                lstm_eval_metrics = evaluate_model(
                    lstm_y_true, lstm_y_pred, include_r2=False
                )
            else:
                lstm_eval_metrics = {"MAE": None, "RMSE": None, "R²": None}
        else:
            lstm_eval_metrics = None

        # Display comparison table
        comparison_df, best_model = compare_models(lr_eval_metrics, lstm_eval_metrics)
        st.markdown("**Model Performance Comparison (ranked by RMSE)**")
        st.dataframe(comparison_df, use_container_width=True)
        st.success(f"🏆 Best performing model: **{best_model}**")

    # ------------------------------------------------------------------
    # 14b. Final Prediction (retrained on ALL data)
    # ------------------------------------------------------------------
    if model_type == "Linear Regression (Trend)":
        num_months_pred = st.sidebar.slider(
            "Months of history for prediction",
            min_value=3,
            max_value=12,
            value=min(6, len(df["Month"].unique())),
        )

        predicted_amount, trend_slope, cat_predictions, lr_monthly_totals = (
            predict_linear_regression(df, num_months_pred)
        )

        if len(lr_monthly_totals) >= 3:
            col_pred1, col_pred2 = st.columns([1, 2])

            with col_pred1:
                st.info(
                    f"Based on your past spending, we predict your "
                    f"{next_month_name} expenses will be:"
                )
                st.markdown(
                    f'<h1 style="color:#A3BE8C; text-align:center;">'
                    f"₹{predicted_amount:,.2f}</h1>",
                    unsafe_allow_html=True,
                )

                trend = "increasing" if trend_slope > 0 else "decreasing"
                st.write(
                    f"Your spending trend is **{trend}** by about "
                    f"₹{abs(trend_slope):,.2f} per month."
                )
                st.write(
                    "Keep this budget target in mind to improve your savings rate."
                )

            with col_pred2:
                fig_pred = go.Figure()
                fig_pred.add_trace(
                    go.Scatter(
                        x=lr_monthly_totals["Month"],
                        y=lr_monthly_totals["Amount"],
                        mode="lines+markers",
                        name="Actual",
                        line={"color": "#81A1C1", "width": 3},
                    )
                )

                next_month_str = (
                    lr_monthly_totals["Month_Date"].max()
                    + pd.DateOffset(months=1)
                ).strftime("%Y-%m")
                fig_pred.add_trace(
                    go.Scatter(
                        x=[lr_monthly_totals["Month"].iloc[-1], next_month_str],
                        y=[lr_monthly_totals["Amount"].iloc[-1], predicted_amount],
                        mode="lines+markers",
                        name="Predicted (Trend)",
                        line={"color": "#BF616A", "width": 3, "dash": "dash"},
                    )
                )

                fig_pred.update_layout(
                    title="Historical vs Predicted Monthly Spending",
                    xaxis_title="Month",
                    yaxis_title="Total Amount (₹)",
                    margin=dict(t=40, b=0, l=0, r=0),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#ECEFF4",
                )
                st.plotly_chart(fig_pred, width="stretch")
        else:
            st.warning(
                "Not enough data to make predictions. Need at least 3 months of data."
            )

    elif model_type == "LSTM (Advanced AI Model)":
        st.sidebar.subheader("LSTM Configuration")
        lstm_epochs = st.sidebar.slider(
            "Training Epochs", min_value=50, max_value=300, value=150, step=10
        )
        lstm_seq_len = st.sidebar.slider(
            "Sequence Length (Days)", min_value=3, max_value=14, value=7
        )
        lstm_lr = st.sidebar.selectbox(
            "Learning Rate", [0.001, 0.005, 0.01, 0.05, 0.1], index=2
        )

        progress_bar = st.progress(0)
        status_text = st.empty()

        def update_lstm_progress(progress, epoch, total_epochs, loss):
            progress_bar.progress(progress)
            status_text.text(
                f"⚡ Training LSTM model: Epoch {epoch}/{total_epochs} "
                f"| Training Loss: {loss:.5f}"
            )

        with st.spinner(
            "Preparing daily data sequences and training LSTM neural network..."
        ):
            pred_df, daily_data, err_msg = train_and_predict_lstm(
                df,
                epochs=lstm_epochs,
                seq_len=lstm_seq_len,
                lr=lstm_lr,
                progress_callback=update_lstm_progress,
            )

        progress_bar.empty()
        status_text.empty()

        if err_msg:
            st.warning(err_msg)
        else:
            predicted_amount = float(pred_df["Amount"].sum())

            category_totals = df.groupby("Category")["Amount"].sum()
            category_proportions = category_totals / category_totals.sum()
            for cat, prop in category_proportions.items():
                cat_predictions[cat] = max(0.0, float(predicted_amount * prop))

            col_pred1, col_pred2 = st.columns([1, 2])

            with col_pred1:
                st.info(
                    f"Based on your daily spending sequences, we predict your "
                    f"{next_month_name} expenses will be:"
                )
                st.markdown(
                    f'<h1 style="color:#A3BE8C; text-align:center;">'
                    f"₹{predicted_amount:,.2f}</h1>",
                    unsafe_allow_html=True,
                )
                st.write(
                    "This forecast is generated using a **Long Short-Term Memory "
                    "(LSTM)** neural network trained on your daily transactions."
                )
                st.write(
                    "LSTMs excel at finding sequential patterns, such as weekend "
                    "spikes or start-of-month spikes."
                )
                st.write(
                    "The model aggregates your past transactions to daily frequency, "
                    "learns the patterns, and projects daily spending for the next "
                    "30 days."
                )

            with col_pred2:
                tab1, tab2 = st.tabs(
                    ["📈 Daily Spending Projection", "📊 Cumulative Forecast"]
                )

                with tab1:
                    fig_pred = go.Figure()
                    recent_daily = daily_data.tail(30)
                    fig_pred.add_trace(
                        go.Scatter(
                            x=recent_daily["Date"],
                            y=recent_daily["Amount"],
                            mode="lines+markers",
                            name="Actual Daily",
                            line={"color": "#81A1C1", "width": 2},
                        )
                    )
                    fig_pred.add_trace(
                        go.Scatter(
                            x=pred_df["Date"],
                            y=pred_df["Amount"],
                            mode="lines+markers",
                            name="LSTM Predicted Daily",
                            line={"color": "#BF616A", "width": 2, "dash": "dash"},
                        )
                    )

                    fig_pred.update_layout(
                        title="Daily Spending Forecast (Next 30 Days)",
                        xaxis_title="Date",
                        yaxis_title="Amount (₹)",
                        margin=dict(t=40, b=0, l=0, r=0),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#ECEFF4",
                        legend=dict(
                            yanchor="top", y=0.99, xanchor="left", x=0.01
                        ),
                    )
                    st.plotly_chart(fig_pred, use_container_width=True)

                with tab2:
                    fig_cum = go.Figure()
                    fig_cum.add_trace(
                        go.Scatter(
                            x=pred_df["Date"],
                            y=pred_df["Amount"].cumsum(),
                            mode="lines",
                            fill="tozeroy",
                            name="Cumulative Forecast",
                            line={"color": "#A3BE8C", "width": 3},
                        )
                    )

                    fig_cum.update_layout(
                        title="Cumulative Spending Projection (Next 30 Days)",
                        xaxis_title="Date",
                        yaxis_title="Total Budget (₹)",
                        margin=dict(t=40, b=0, l=0, r=0),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#ECEFF4",
                    )
                    st.plotly_chart(fig_cum, width="stretch")

    # ------------------------------------------------------------------
    # 14c. Forecast Output Summary
    # ------------------------------------------------------------------
    if predicted_amount > 0:
        st.markdown("---")
        st.subheader("📋 Forecast Output Summary")
        fo_col1, fo_col2, fo_col3 = st.columns(3)
        with fo_col1:
            st.metric("Predicted Next Month Expense", f"₹{predicted_amount:,.2f}")
            st.metric("Model Used", model_type.split(" (")[0])
        with fo_col2:
            st.metric("Forecast Confidence", forecast_confidence)
            st.metric("Historical Months Used", user_history_months)
        with fo_col3:
            st.metric("Prediction Date", datetime.now().strftime("%Y-%m-%d"))
            st.metric(
                "Training Period",
                f"{df['Date'].min().strftime('%Y-%m')} → {df['Date'].max().strftime('%Y-%m')}",
            )

        # ------------------------------------------------------------------
        # 14d. Export: CSV & PDF Download
        # ------------------------------------------------------------------
        st.markdown("---")
        st.subheader("📥 Export Forecast")

        # Build forecast summary dataframe
        forecast_summary = pd.DataFrame(
            {
                "Field": [
                    "Predicted Month",
                    "Predicted Expense (₹)",
                    "Model Used",
                    "Forecast Confidence",
                    "Historical Months",
                    "Training Period",
                    "Selected User",
                    "Prediction Date",
                ],
                "Value": [
                    next_month_name,
                    f"{predicted_amount:,.2f}",
                    model_type,
                    forecast_confidence,
                    str(user_history_months),
                    f"{df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')}",
                    str(selected_user),
                    datetime.now().strftime("%Y-%m-%d %H:%M"),
                ],
            }
        )

        # Add per-category predictions if available
        if cat_predictions:
            cat_rows = pd.DataFrame(
                {
                    "Field": [f"  Category: {c}" for c in cat_predictions],
                    "Value": [f"₹{v:,.2f}" for v in cat_predictions.values()],
                }
            )
            forecast_summary = pd.concat(
                [forecast_summary, cat_rows], ignore_index=True
            )

        export_col1, export_col2 = st.columns(2)

        with export_col1:
            csv_buffer = forecast_summary.to_csv(index=False)
            st.download_button(
                label="⬇️ Download Forecast (CSV)",
                data=csv_buffer,
                file_name=f"forecast_{next_month_name.replace(' ', '_')}.csv",
                mime="text/csv",
            )

        with export_col2:
            # PDF via ReportLab
            try:
                from reportlab.lib.pagesizes import A4
                from reportlab.lib import colors
                from reportlab.platypus import (
                    SimpleDocTemplate,
                    Table,
                    TableStyle,
                    Paragraph,
                    Spacer,
                )
                from reportlab.lib.styles import getSampleStyleSheet

                pdf_buffer = io.BytesIO()
                doc = SimpleDocTemplate(pdf_buffer, pagesize=A4)
                styles = getSampleStyleSheet()
                elements = []

                elements.append(
                    Paragraph(
                        "AI Budget Analyzer — Forecast Report",
                        styles["Title"],
                    )
                )
                elements.append(Spacer(1, 12))
                elements.append(
                    Paragraph(
                        f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                        styles["Normal"],
                    )
                )
                elements.append(Spacer(1, 24))

                # Build table data
                table_data = [["Field", "Value"]]
                for _, row in forecast_summary.iterrows():
                    table_data.append([str(row["Field"]), str(row["Value"])])

                table = Table(table_data, colWidths=[250, 250])
                table.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2E3440")),
                            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                            ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                            ("FONTSIZE", (0, 0), (-1, -1), 10),
                            ("BOTTOMPADDING", (0, 0), (-1, 0), 12),
                            ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#ECEFF4")),
                            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#ECEFF4"), colors.HexColor("#D8DEE9")]),
                        ]
                    )
                )
                elements.append(table)

                # Add evaluation metrics if available
                if lr_eval_metrics and any(v is not None for v in lr_eval_metrics.values()):
                    elements.append(Spacer(1, 24))
                    elements.append(
                        Paragraph("Model Evaluation Metrics", styles["Heading2"])
                    )
                    eval_table_data = [["Metric", "Linear Regression", "LSTM"]]
                    for metric_name in ["MAE", "RMSE", "R²"]:
                        lr_val = lr_eval_metrics.get(metric_name)
                        lr_str = f"{lr_val:.4f}" if lr_val is not None else "N/A"
                        lstm_val = (
                            lstm_eval_metrics.get(metric_name)
                            if lstm_eval_metrics
                            else None
                        )
                        lstm_str = f"{lstm_val:.4f}" if lstm_val is not None else "N/A"
                        eval_table_data.append([metric_name, lr_str, lstm_str])

                    eval_table = Table(eval_table_data, colWidths=[166, 166, 166])
                    eval_table.setStyle(
                        TableStyle(
                            [
                                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2E3440")),
                                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                                ("FONTSIZE", (0, 0), (-1, -1), 10),
                                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#ECEFF4"), colors.HexColor("#D8DEE9")]),
                            ]
                        )
                    )
                    elements.append(eval_table)

                doc.build(elements)
                pdf_bytes = pdf_buffer.getvalue()

                st.download_button(
                    label="⬇️ Download Forecast (PDF)",
                    data=pdf_bytes,
                    file_name=f"forecast_{next_month_name.replace(' ', '_')}.pdf",
                    mime="application/pdf",
                )
            except ImportError:
                st.warning(
                    "ReportLab is not installed. Run `pip install reportlab` to enable PDF export."
                )

# ═══════════════════════════════════════════════════════════════════════
# 15. Financial Recommendations
# ═══════════════════════════════════════════════════════════════════════
st.markdown("---")
st.header("💡 AI Financial Recommendations")

recommendations = generate_recommendations(
    current_month_df=current_month_df,
    total_spent=total_spent,
    top_category=top_category,
    top_category_amount=top_category_amount,
    monthly_totals=monthly_totals,
    cat_predictions=cat_predictions,
    next_month_name=next_month_name,
    full_df=df,
)

if recommendations:
    for i, rec in enumerate(recommendations, 1):
        st.info(f"**{i}.** {rec}")
else:
    st.info("No data available for the current month to generate recommendations.")

# 🤖 AI Financial Assistant
st.header("🤖 AI Financial Assistant")
assistant = FinancialAssistant()
if "assistant_history" not in st.session_state:
    st.session_state.assistant_history = []
# Display chat history
for msg in st.session_state.assistant_history:
    st.chat_message(msg["role"]).write(msg["content"])
# User input
user_query = st.chat_input("Ask a question about your budget...")
if user_query:
    result = assistant.process(user_query, df, model_type)
    response = result["response"]
    tool = result["tool"]
    source = result["source"]
    st.session_state.assistant_history.append({"role": "user", "content": user_query})
    st.session_state.assistant_history.append({"role": "assistant", "content": f"{response}\n\n**Tool used:** {tool}\n**Retrieval source:** {source}"})
    st.rerun()

# ═══════════════════════════════════════════════════════════════════════
# 16. Footer
# ═══════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("### 📝 About")
if TORCH_AVAILABLE and model_type == "LSTM (Advanced AI Model)":
    st.markdown(
        "This dashboard is built with **Python**, **Streamlit**, **PyTorch**, "
        "**Scikit-learn** and **Plotly**."
    )
else:
    st.markdown(
        "This dashboard is built with **Python**, **Streamlit**, **Scikit-learn** "
        "and **Plotly**."
    )
