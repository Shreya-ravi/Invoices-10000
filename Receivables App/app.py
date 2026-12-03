
import streamlit as st
import pandas as pd
import plotly.express as px

from analysis import analyse_receivables

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Receivables Intelligence",
    page_icon="💰",
    layout="wide"
)

# ==========================================
# 2. PROFESSIONAL DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
}

.block-container {
    padding-top: 2rem;
}

[data-testid="stSidebar"] {
    background-color: #17243a;
}

[data-testid="stSidebar"] * {
    color: white;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}

h1, h2, h3 {
    color: #17243a;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("💰 Receivables AI")
st.sidebar.caption("Financial Intelligence Platform")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Invoice Records",
        "Ageing Analysis",
        "Customer Analysis",
        "Collection Priority",
        "Reports"
    ]
)

st.sidebar.divider()

report_date = st.sidebar.date_input(
    "Select Report Date",
    value=pd.Timestamp("2025-01-31")
)

st.sidebar.caption("Receivables Management System")
st.sidebar.caption("Version 2.0")


# ==========================================
# 4. RUN ANALYSIS
# ==========================================

try:

    result = analyse_receivables(
        "invoices-1000.csv",
        report_date
    )

except Exception as e:

    st.error(f"Unable to analyse the dataset: {e}")
    st.stop()


df = result["df"]

customer_summary = result["customer_summary"]
exposure_ranking = result["exposure_ranking"]
priority_ranking = result["priority_ranking"]
ageing_summary = result["ageing_summary"]
monthly_sales = result["monthly_sales"]
chase_list = result["chase_list"]


# ==========================================
# 5. DASHBOARD
# ==========================================

if page == "Dashboard":

    st.title("Receivables Intelligence")
    st.write(
        "Ageing Analysis & Collection Priority Management"
    )

    st.caption(f"Report date: {report_date}")

    st.divider()

    st.subheader("Financial Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Invoice Value",
        f"{result['total_invoice_value']:,.2f}"
    )

    c2.metric(
        "Total Received",
        f"{result['total_received']:,.2f}"
    )

    c3.metric(
        "Total Outstanding",
        f"{result['total_outstanding']:,.2f}"
    )

    c4.metric(
        "Collection Rate",
        f"{result['collection_rate']:.2f}%"
    )

    st.divider()

    c5, c6, c7 = st.columns(3)

    c5.metric(
        "Total Invoices",
        f"{result['total_invoices']:,}"
    )

    c6.metric(
        "Total Customers",
        f"{result['total_customers']:,}"
    )

    c7.metric(
        "Invoices Requiring Collection",
        f"{len(chase_list):,}"
    )

    st.divider()

    st.subheader("Payment Status Distribution")

    status_count = df["status"].value_counts().reset_index()

    status_count.columns = ["Status", "Invoice Count"]

    fig = px.pie(
        status_count,
        names="Status",
        values="Invoice Count",
        hole=0.45,
        title="Invoice Payment Status"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Ageing Summary")

    plot_data = ageing_summary[
        ageing_summary["ageing_bucket"] != "Paid"
    ]

    fig = px.bar(
        plot_data,
        x="ageing_bucket",
        y="outstanding_amount",
        text_auto=".2s",
        title="Outstanding Amount by Ageing Bucket"
    )

    st.plotly_chart(fig, use_container_width=True)


# ==========================================
# 6. INVOICE RECORDS
# ==========================================

elif page == "Invoice Records":

    st.title("Invoice Records")

    st.write("Explore and filter invoice information.")

    selected_status = st.multiselect(
        "Filter by Payment Status",
        options=sorted(df["status"].dropna().unique()),
        default=sorted(df["status"].dropna().unique())
    )

    filtered_df = df[
        df["status"].isin(selected_status)
    ]

    st.metric(
        "Filtered Invoice Records",
        len(filtered_df)
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Invoice Records",
        filtered_df.to_csv(index=False),
        file_name="invoice_records.csv",
        mime="text/csv"
    )


# ==========================================
# 7. AGEING ANALYSIS
# ==========================================

elif page == "Ageing Analysis":

    st.title("Ageing Analysis")

    st.write(
        "Understand how long outstanding invoices "
        "have remained unpaid."
    )

    plot_data = ageing_summary[
        ageing_summary["ageing_bucket"] != "Paid"
    ]

    fig = px.bar(
        plot_data,
        x="ageing_bucket",
        y="outstanding_amount",
        text_auto=".2s",
        color="ageing_bucket",
        title="Outstanding Amount by Ageing Category"
    )

    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.bar(
        plot_data,
        x="ageing_bucket",
        y="invoice_count",
        text_auto=True,
        title="Number of Invoices by Ageing Category"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Ageing Details")

    st.dataframe(
        ageing_summary,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# 8. CUSTOMER ANALYSIS
# ==========================================

elif page == "Customer Analysis":

    st.title("Customer Analysis")

    st.write(
        "Identify customers contributing the highest "
        "outstanding balances."
    )

    top_customers = exposure_ranking.head(10)

    fig = px.bar(
        top_customers,
        x="total_outstanding",
        y="client",
        orientation="h",
        text_auto=".2s",
        title="Top 10 Customers by Outstanding Amount"
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"}
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Customer Financial Summary")

    st.dataframe(
        exposure_ranking,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Customer Analysis",
        exposure_ranking.to_csv(index=False),
        file_name="customer_analysis.csv",
        mime="text/csv"
    )


# ==========================================
# 9. COLLECTION PRIORITY
# ==========================================

elif page == "Collection Priority":

    st.title("Collection Priority Management")

    st.write(
        "Identify invoices that require immediate "
        "collection attention."
    )

    priority_counts = (
        df["priority_level"]
        .astype(str)
        .value_counts()
        .reset_index()
    )

    priority_counts.columns = [
        "Priority Level",
        "Invoice Count"
    ]

    fig = px.pie(
        priority_counts,
        names="Priority Level",
        values="Invoice Count",
        hole=0.4,
        title="Collection Priority Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

    top_priority = priority_ranking.head(10)

    fig2 = px.bar(
        top_priority,
        x="average_priority",
        y="client",
        orientation="h",
        text_auto=".2f",
        title="Top Customers by Collection Priority"
    )

    fig2.update_layout(
        yaxis={"categoryorder": "total ascending"}
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Collection Priority Chase List")

    st.dataframe(
        chase_list[
            [
                "invoice_id",
                "client",
                "outstanding",
                "days_overdue",
                "ageing_bucket",
                "priority_score",
                "priority_level"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Collection Chase List",
        chase_list.to_csv(index=False),
        file_name="collection_chase_list.csv",
        mime="text/csv"
    )


# ==========================================
# 10. REPORTS
# ==========================================

elif page == "Reports":

    st.title("Financial Reports")

    st.write(
        "Download reports generated from the "
        "receivables analysis."
    )

    st.subheader("Financial Summary")

    financial_summary = pd.DataFrame({
        "Metric": [
            "Total Invoice Value",
            "Total Received",
            "Total Outstanding",
            "Collection Rate",
            "Total Customers",
            "Total Invoices"
        ],
        "Value": [
            result["total_invoice_value"],
            result["total_received"],
            result["total_outstanding"],
            result["collection_rate"],
            result["total_customers"],
            result["total_invoices"]
        ]
    })

    st.dataframe(
        financial_summary,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Financial Summary",
        financial_summary.to_csv(index=False),
        file_name="financial_summary.csv",
        mime="text/csv"
    )

    st.subheader("Monthly Invoice Trend")

    if not monthly_sales.empty:

        fig = px.line(
            monthly_sales,
            x="month",
            y="total",
            markers=True,
            title="Monthly Invoice Value Trend"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Payment Distribution")

    payment_data = pd.DataFrame({
        "Payment Type": ["Received", "Outstanding"],
        "Amount": [
            result["total_received"],
            result["total_outstanding"]
        ]
    })

    fig2 = px.pie(
        payment_data,
        names="Payment Type",
        values="Amount",
        hole=0.4,
        title="Received vs Outstanding"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.download_button(
        "Download Complete Analysis Dataset",
        df.to_csv(index=False),
        file_name="complete_receivables_analysis.csv",
        mime="text/csv"
    )
