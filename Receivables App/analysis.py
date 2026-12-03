
import pandas as pd
import numpy as np


def analyse_receivables(file_path, report_date):

    # ----------------------------------
    # 1. LOAD DATASET
    # ----------------------------------

    df = pd.read_csv(file_path)

    # ----------------------------------
    # 2. DATA CLEANING
    # ----------------------------------

    df.drop_duplicates(
        subset="invoice_id",
        inplace=True
    )

    df["issue_date"] = pd.to_datetime(
        df["issue_date"],
        errors="coerce"
    )

    df["due_date"] = pd.to_datetime(
        df["due_date"],
        errors="coerce"
    )

    df["paid_date"] = pd.to_datetime(
        df["paid_date"],
        errors="coerce"
    )

    df.dropna(
        subset=[
            "invoice_id",
            "client",
            "due_date",
            "total",
            "status"
        ],
        inplace=True
    )

    df["total"] = pd.to_numeric(
        df["total"],
        errors="coerce"
    )

    df.dropna(subset=["total"], inplace=True)

    # ----------------------------------
    # 3. PAYMENT STATUS
    # ----------------------------------

    df["status"] = (
        df["status"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    unpaid_status = ["overdue", "open"]

    df["outstanding"] = np.where(
        df["status"].isin(unpaid_status),
        df["total"],
        0
    )

    # ----------------------------------
    # 4. DAYS OVERDUE
    # ----------------------------------

    report_date = pd.Timestamp(report_date)

    df["days_overdue"] = (
        report_date - df["due_date"]
    ).dt.days.clip(lower=0)

    df.loc[
        df["outstanding"] == 0,
        "days_overdue"
    ] = 0

    # ----------------------------------
    # 5. AGEING ANALYSIS
    # ----------------------------------

    conditions = [
        df["outstanding"] == 0,
        df["days_overdue"] == 0,
        df["days_overdue"].between(1, 30),
        df["days_overdue"].between(31, 60),
        df["days_overdue"].between(61, 90),
        df["days_overdue"] > 90
    ]

    labels = [
        "Paid",
        "Current",
        "1-30 Days",
        "31-60 Days",
        "61-90 Days",
        "Over 90 Days"
    ]

    df["ageing_bucket"] = np.select(
        conditions,
        labels,
        default="Review"
    )

    # ----------------------------------
    # 6. COLLECTION PRIORITY SCORING
    # ----------------------------------

    open_invoices = df["outstanding"] > 0

    df["amount_score"] = 0.0
    df["delay_score"] = 0.0

    df.loc[open_invoices, "amount_score"] = (
        df.loc[open_invoices, "outstanding"]
        .rank(pct=True) * 100
    )

    df.loc[open_invoices, "delay_score"] = (
        df.loc[open_invoices, "days_overdue"]
        .rank(pct=True) * 100
    )

    df["priority_score"] = (
        0.5 * df["amount_score"]
        + 0.5 * df["delay_score"]
    )

    df["priority_level"] = pd.cut(
        df["priority_score"],
        bins=[-0.01, 0, 40, 70, 100],
        labels=[
            "No Priority",
            "Low",
            "Medium",
            "High"
        ]
    )

    # ----------------------------------
    # 7. CUSTOMER SUMMARY
    # ----------------------------------

    customer_summary = df.groupby("client").agg(

        total_invoices=("invoice_id", "count"),

        total_amount=("total", "sum"),

        total_outstanding=("outstanding", "sum"),

        average_overdue=("days_overdue", "mean"),

        average_priority=("priority_score", "mean")

    ).reset_index()

    # ----------------------------------
    # 8. CUSTOMER EXPOSURE RANKING
    # ----------------------------------

    exposure_ranking = customer_summary.sort_values(
        by="total_outstanding",
        ascending=False
    )

    exposure_ranking["rank"] = (
        exposure_ranking["total_outstanding"]
        .rank(method="dense", ascending=False)
    )

    # ----------------------------------
    # 9. CUSTOMER PRIORITY RANKING
    # ----------------------------------

    priority_ranking = customer_summary.sort_values(
        by="average_priority",
        ascending=False
    )

    priority_ranking["priority_rank"] = (
        priority_ranking["average_priority"]
        .rank(method="dense", ascending=False)
    )

    # ----------------------------------
    # 10. AGEING SUMMARY
    # ----------------------------------

    ageing_summary = df.groupby(
        "ageing_bucket",
        observed=False
    ).agg(

        invoice_count=("invoice_id", "count"),

        outstanding_amount=("outstanding", "sum")

    ).reset_index()

    # ----------------------------------
    # 11. FINANCIAL STATISTICS
    # ----------------------------------

    total_invoice_value = df["total"].sum()

    total_outstanding = df["outstanding"].sum()

    total_received = (
        total_invoice_value - total_outstanding
    )

    collection_rate = (
        total_received / total_invoice_value * 100
        if total_invoice_value != 0
        else 0
    )

    total_customers = df["client"].nunique()

    total_invoices = len(df)

    # ----------------------------------
    # 12. MONTHLY INVOICE TREND
    # ----------------------------------

    df["month"] = df["issue_date"].dt.to_period("M")

    monthly_sales = (
        df.dropna(subset=["month"])
        .groupby("month")["total"]
        .sum()
        .reset_index()
    )

    monthly_sales["month"] = (
        monthly_sales["month"].astype(str)
    )

    # ----------------------------------
    # 13. COLLECTION CHASE LIST
    # ----------------------------------

    chase_list = df[
        df["outstanding"] > 0
    ].sort_values(
        by=["priority_score", "outstanding"],
        ascending=False
    )

    # ----------------------------------
    # 14. RETURN ALL RESULTS
    # ----------------------------------

    return {
        "df": df,
        "customer_summary": customer_summary,
        "exposure_ranking": exposure_ranking,
        "priority_ranking": priority_ranking,
        "ageing_summary": ageing_summary,
        "monthly_sales": monthly_sales,
        "chase_list": chase_list,
        "total_invoice_value": total_invoice_value,
        "total_outstanding": total_outstanding,
        "total_received": total_received,
        "collection_rate": collection_rate,
        "total_customers": total_customers,
        "total_invoices": total_invoices
    }
