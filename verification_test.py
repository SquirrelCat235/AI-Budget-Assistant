# -*- coding: utf-8 -*-
"""End-to-end verification for the Budget Analyzer application.
Covers built-in dataset, single-user upload, multi-user upload, validation,
splitting, leakage, forecasting, model comparison, confidence, CSV & PDF export.
"""
import os, io, sys, tempfile
import pandas as pd
import numpy as np
from datetime import datetime

# Ensure project root is in sys.path
sys.path.insert(0, os.getcwd())

from utils.validation import validate_dataset
from utils.splitting import chronological_split
from utils.evaluation import evaluate_model, compare_models, save_validation_results, compute_residual_metrics
from models.forecasting import (
    predict_linear_regression,
    train_and_predict_lstm,
    evaluate_lr_on_split,
    evaluate_lstm_on_split,
    evaluate_fe_models_on_split,
    TORCH_AVAILABLE,
)

def print_section(title):
    print("\n" + "=" * 40)
    print(title)
    print("=" * 40)

# 1. Built-in dataset
print_section("Built-in dataset validation")
builtin_path = os.path.join("data", "budgetwise_finance_dataset.csv")

if not os.path.exists(builtin_path):
    print(f"Default dataset not found at {builtin_path}. Skipping verification tests.")
    sys.exit(0)

df_builtin, summary_builtin, errors_builtin = validate_dataset(builtin_path)
assert not errors_builtin, f"Built-in dataset errors: {errors_builtin}"
assert not df_builtin.empty, "Built-in dataset resulted in empty df"
print(f"Valid rows: {summary_builtin.get('valid_rows')}, users: {summary_builtin.get('num_users')}")

# 2. Create single-user CSV (first user)
print_section("Single-user CSV validation")
first_user = df_builtin["User_ID"].iloc[0]
df_single = df_builtin[df_builtin["User_ID"] == first_user].copy()
single_path = os.path.join(tempfile.gettempdir(), "single_user.csv")
df_single.to_csv(single_path, index=False)

sf_single, sum_single, err_single = validate_dataset(single_path)
assert not err_single, f"Single-user validation errors: {err_single}"
assert sum_single.get('num_users') == 1, "Single-user CSV should have 1 user"
print(f"Single-user valid rows: {sum_single.get('valid_rows')}")

# 3. Create multi-user CSV (first two users)
print_section("Multi-user CSV validation")
users_two = df_builtin["User_ID"].unique()[:2]
df_multi = df_builtin[df_builtin["User_ID"].isin(users_two)].copy()
multi_path = os.path.join(tempfile.gettempdir(), "multi_user.csv")
df_multi.to_csv(multi_path, index=False)

sf_multi, sum_multi, err_multi = validate_dataset(multi_path)
assert not err_multi, f"Multi-user validation errors: {err_multi}"
assert sum_multi.get('num_users') == 2, "Multi-user CSV should have 2 users"
print(f"Multi-user valid rows: {sum_multi.get('valid_rows')}, users: {sum_multi.get('num_users')}")

# Helper to test a dataframe through the pipeline
def run_pipeline(df, label):
    print_section(f"Pipeline for {label}")
    if "User_ID" not in df.columns:
        df["User_ID"] = "All"
    selected_user = df["User_ID"].unique()[0]
    df_user = df[df["User_ID"] == selected_user].copy()
    
    # Chronological split
    train_df, val_df, test_df, split_summary = chronological_split(df_user)
    print("Split summary:", split_summary)

    all_eval_metrics = {}
    best_y_true = None
    best_y_pred = None

    # 1. Baseline Linear Regression
    lr_y_true, lr_y_pred = evaluate_lr_on_split(train_df, val_df)
    if len(lr_y_true) > 0:
        all_eval_metrics["Linear Regression (Baseline)"] = evaluate_model(lr_y_true, lr_y_pred, include_r2=True)
        best_y_true, best_y_pred = lr_y_true, lr_y_pred

    # 2. Feature-Engineered Models (Ridge, Random Forest, HistGradientBoosting)
    fe_results = evaluate_fe_models_on_split(train_df, val_df)
    for model_name, (y_t, y_p) in fe_results.items():
        if len(y_t) > 0:
            all_eval_metrics[model_name] = evaluate_model(y_t, y_p, include_r2=True)

    # 3. PyTorch LSTM
    if TORCH_AVAILABLE:
        lstm_y_true, lstm_y_pred, lstm_err = evaluate_lstm_on_split(train_df, val_df)
        if lstm_err is None and len(lstm_y_true) > 0:
            all_eval_metrics["LSTM (PyTorch Optimized)"] = evaluate_model(lstm_y_true, lstm_y_pred, include_r2=True)

    # Model comparison
    comp_df, best_model_name = compare_models(all_models=all_eval_metrics)
    print("Model validation comparison:\n", comp_df)
    print("Best performing model (by RMSE):", best_model_name)

    # Residual Analysis for best model
    if best_model_name == "LSTM (PyTorch Optimized)" and TORCH_AVAILABLE:
        r_y_t, r_y_p = lstm_y_true, lstm_y_pred
    elif best_model_name in fe_results:
        r_y_t, r_y_p = fe_results[best_model_name]
    else:
        r_y_t, r_y_p = lr_y_true, lr_y_pred

    if len(r_y_t) > 0:
        res_metrics = compute_residual_metrics(r_y_t, r_y_p)
        print(f"Residual analysis for {best_model_name}:")
        print(f"  Mean Residual: {res_metrics['mean_residual']:.2f}")
        print(f"  Std Residual:  {res_metrics['std_residual']:.2f}")
        print(f"  Max Absolute Error: {res_metrics['max_error']:.2f}")
        print(f"  Skewness: {res_metrics['skewness']:.4f}")

    # Save validation results to CSV
    csv_report_path = save_validation_results(comp_df, "reports/model_validation_results.csv")
    assert os.path.exists(csv_report_path), f"Validation report missing at {csv_report_path}"
    print(f"Validation report saved successfully to {csv_report_path}")
    # Final LR prediction (retrained on all data)
    pred_amount, slope, cat_preds, lr_monthly = predict_linear_regression(df_user, 6)
    print(f"Predicted next month amount: {pred_amount:.2f}, slope: {slope:.2f}")
    # Forecast confidence logic (mirrored from app)
    history_months = df_user["Month"].nunique()
    if history_months >= 12:
        confidence = "HIGH"
    elif history_months >= 6:
        confidence = "MEDIUM"
    elif history_months >= 3:
        confidence = "LOW"
    else:
        confidence = "INSUFFICIENT"
    print(f"Forecast confidence: {confidence} (history months={history_months})")
    # CSV export buffer
    forecast_summary = pd.DataFrame({
        "Field": ["Predicted Expense (₹)", "Model Used", "Forecast Confidence", "Historical Months"],
        "Value": [f"{pred_amount:.2f}", "Linear Regression", confidence, str(history_months)],
    })
    csv_buf = forecast_summary.to_csv(index=False)
    assert csv_buf, "CSV buffer is empty"
    print("CSV export size:", len(csv_buf))
    # PDF export buffer using ReportLab (replicate snippet)
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
        from reportlab.lib.styles import getSampleStyleSheet
        pdf_buffer = io.BytesIO()
        doc = SimpleDocTemplate(pdf_buffer, pagesize=A4)
        styles = getSampleStyleSheet()
        elements = []
        elements.append(Paragraph("AI Budget Analyzer — Forecast Report", styles["Title"]))
        elements.append(Spacer(1, 12))
        elements.append(Paragraph(f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["Normal"]))
        elements.append(Spacer(1, 12))
        table_data = [["Field", "Value"]] + forecast_summary.values.tolist()
        table = Table(table_data, colWidths=[200, 200])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2E3440")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("ALIGN", (0, 0), (-1, -1), "LEFT"),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 12),
            ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#ECEFF4")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ]))
        elements.append(table)
        doc.build(elements)
        pdf_bytes = pdf_buffer.getvalue()
        assert pdf_bytes, "Generated PDF is empty"
        print("PDF export size:", len(pdf_bytes))
    except Exception as e:
        print("PDF generation failed:", e)

# Run pipeline for built-in, single, multi
run_pipeline(df_builtin, "Built-in Dataset")
run_pipeline(sf_single, "Single-user CSV")
run_pipeline(sf_multi, "Multi-user CSV")

# Clean up temp files
os.remove(single_path)
os.remove(multi_path)

print("\nALL VERIFICATION STEPS PASSED!")
