
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="HR Workforce Analytics",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. PROFESSIONAL DESIGN
# ==================================================

st.markdown("""
<style>
    .stApp {
        background-color: #F4F7FB;
        color: #1E293B;
    }

    [data-testid="stSidebar"] {
        background-color: #14213D;
    }

    [data-testid="stSidebar"] * {
        color: #FFFFFF;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 5px 3px;
    }

    [data-testid="stFileUploader"] button {
        color: #14213D !important;
        background-color: white !important;
        border: 1px solid #CBD5E1 !important;
    }

    [data-testid="stFileUploader"] section {
        background-color: #FFFFFF !important;
    }

    [data-testid="stFileUploader"] small {
        color: #64748B !important;
    }

    .main-title {
        font-size: 32px;
        font-weight: 750;
        color: #14213D;
        margin-bottom: 4px;
    }

    .subtitle {
        color: #64748B;
        font-size: 15px;
        margin-bottom: 25px;
    }

    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #E2E8F0;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }

    [data-testid="stMetricLabel"] {
        color: #64748B;
    }

    [data-testid="stMetricValue"] {
        color: #14213D;
        font-weight: 700;
    }

    div[data-testid="stPlotlyChart"] {
        background: white;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 10px;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    h1, h2, h3 {
        color: #14213D;
    }
</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. HELPER FUNCTIONS
# ==================================================

def clean_data(data):
    data = data.copy()
    data.columns = data.columns.str.strip()
    data = data.drop_duplicates().reset_index(drop=True)

    if "Attrition" in data.columns:
        data["Attrition"] = (
            data["Attrition"]
            .astype(str)
            .str.strip()
            .str.title()
        )

    return data


def show_header(title, subtitle):
    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<div class="subtitle">{subtitle}</div>',
        unsafe_allow_html=True
    )


def show_chart(fig):
    st.plotly_chart(fig, use_container_width=True)


def attrition_rate(series):
    if len(series) == 0:
        return 0
    return (series == "Yes").mean() * 100


# ==================================================
# 4. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.markdown("## 👥 People Analytics")
st.sidebar.caption("HR Workforce Intelligence")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Executive Dashboard",
        "Department Analysis",
        "Workforce Analysis",
        "Attrition Prediction",
        "Employee Search",
        "Download Reports"
    ],
    key="navigation"
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload another employee CSV (optional)",
    type=["csv"]
)


# ==================================================
# 5. AUTOMATIC DATASET LOADING
# ==================================================

# Looks for the CSV in the same folder as app.py
default_file = Path(__file__).parent / "HR-Employee-Attrition.csv"

df = None

try:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.sidebar.success("Uploaded dataset loaded!")

    elif default_file.exists():
        df = pd.read_csv(default_file)
        st.sidebar.success("Default HR dataset loaded!")

    else:
        st.sidebar.warning("Default CSV file not found.")

except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()


# ==================================================
# 6. WELCOME / DATASET STATUS
# ==================================================

if df is None:

    show_header(
        "HR Workforce Analytics",
        "Employee attrition and workforce intelligence platform."
    )

    st.warning(
        "The default dataset was not found. Place "
        "HR-Employee-Attrition.csv in the same folder as app.py "
        "or upload a CSV using the sidebar."
    )

    st.markdown("### Explore the application")

    c1, c2, c3 = st.columns(3)
    c1.markdown("#### 📊 Executive Dashboard")
    c1.write("Workforce KPIs and attrition trends.")

    c2.markdown("#### 🏢 Department Analysis")
    c2.write("Department and job-role comparisons.")

    c3.markdown("#### 🤖 Attrition Prediction")
    c3.write("Machine-learning-based estimates.")

    c4, c5, c6 = st.columns(3)
    c4.markdown("#### 👥 Workforce Analysis")
    c4.write("Employee demographics and satisfaction.")

    c5.markdown("#### 🔎 Employee Search")
    c5.write("Search and filter employee records.")

    c6.markdown("#### 📥 Download Reports")
    c6.write("Export analysis results.")

    st.stop()


# Clean and validate dataset
df = clean_data(df)

if df.empty:
    st.error("The dataset contains no employee records.")
    st.stop()

if "Attrition" not in df.columns:
    st.error("Your CSV must contain an Attrition column.")
    st.stop()

valid_attrition = df["Attrition"].isin(["Yes", "No"])

if not valid_attrition.any():
    st.error("Attrition must contain Yes and No values.")
    st.stop()

total = len(df)
left = (df["Attrition"] == "Yes").sum()
stayed = (df["Attrition"] == "No").sum()
rate = (left / total * 100) if total else 0

st.sidebar.markdown("---")
st.sidebar.caption(f"Records loaded: {total:,}")


# ==================================================
# 7. EXECUTIVE DASHBOARD
# ==================================================

if page == "Executive Dashboard":

    show_header(
        "Executive Dashboard",
        "A high-level overview of employee attrition and workforce health."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Employees", f"{total:,}")
    c2.metric("Employees Left", f"{left:,}")
    c3.metric("Employees Stayed", f"{stayed:,}")
    c4.metric("Attrition Rate", f"{rate:.2f}%")

    st.markdown("### Employee Attrition Overview")

    chart1, chart2 = st.columns(2)

    with chart1:
        counts = (
            df["Attrition"]
            .value_counts()
            .reindex(["Yes", "No"], fill_value=0)
            .rename_axis("Attrition")
            .reset_index(name="Employees")
        )

        fig = px.pie(
            counts,
            names="Attrition",
            values="Employees",
            hole=0.55,
            title="Employee Attrition Distribution",
            color="Attrition",
            color_discrete_map={
                "Yes": "#EF4444",
                "No": "#2563EB"
            }
        )
        show_chart(fig)

    with chart2:
        if "Department" in df.columns:
            dept = (
                df.groupby("Department")["Attrition"]
                .apply(attrition_rate)
                .reset_index(name="Attrition Rate")
            )

            fig = px.bar(
                dept,
                x="Department",
                y="Attrition Rate",
                color="Department",
                title="Attrition Rate by Department",
                text_auto=".2f"
            )
            show_chart(fig)
        else:
            st.info("Department column not found.")

    st.markdown("### Workforce Insights")

    chart3, chart4 = st.columns(2)

    with chart3:
        if "OverTime" in df.columns:
            overtime = (
                df.groupby("OverTime")["Attrition"]
                .apply(attrition_rate)
                .reset_index(name="Attrition Rate")
            )

            fig = px.bar(
                overtime,
                x="OverTime",
                y="Attrition Rate",
                title="Attrition Rate by Overtime",
                text_auto=".2f"
            )
            show_chart(fig)

        else:
            st.info("OverTime column not found.")

    with chart4:
        if "JobRole" in df.columns:
            roles = (
                df.groupby("JobRole")["Attrition"]
                .apply(attrition_rate)
                .reset_index(name="Attrition Rate")
                .sort_values("Attrition Rate", ascending=False)
            )

            fig = px.bar(
                roles,
                x="Attrition Rate",
                y="JobRole",
                orientation="h",
                title="Attrition Rate by Job Role",
                text_auto=".2f"
            )
            show_chart(fig)

        else:
            st.info("JobRole column not found.")


# ==================================================
# 8. DEPARTMENT ANALYSIS
# ==================================================

elif page == "Department Analysis":

    show_header(
        "Department Analysis",
        "Compare employee turnover across departments."
    )

    if "Department" not in df.columns:
        st.error("Department column not found.")
        st.stop()

    department_data = (
        df.groupby("Department")
        .agg(
            Total_Employees=("Attrition", "size"),
            Employees_Left=(
                "Attrition",
                lambda x: (x == "Yes").sum()
            )
        )
        .reset_index()
    )

    department_data["Employees_Stayed"] = (
        department_data["Total_Employees"]
        - department_data["Employees_Left"]
    )

    department_data["Attrition_Rate"] = (
        department_data["Employees_Left"]
        / department_data["Total_Employees"] * 100
    )

    st.markdown("### Department Performance")

    st.dataframe(
        department_data.style.format({
            "Attrition_Rate": "{:.2f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(
        department_data,
        x="Department",
        y="Attrition_Rate",
        color="Department",
        text_auto=".2f",
        title="Department-wise Attrition Rate"
    )
    show_chart(fig)

    fig = px.bar(
        department_data,
        x="Department",
        y=["Employees_Left", "Employees_Stayed"],
        barmode="group",
        title="Employees Left vs Employees Stayed"
    )
    show_chart(fig)

    if "JobRole" in df.columns:
        st.markdown("### Job Role Analysis")

        role_data = (
            df.groupby("JobRole")
            .agg(
                Total=("Attrition", "size"),
                Left=("Attrition", lambda x: (x == "Yes").sum())
            )
            .reset_index()
        )

        role_data["Attrition_Rate"] = (
            role_data["Left"] / role_data["Total"] * 100
        )

        fig = px.bar(
            role_data.sort_values("Attrition_Rate"),
            x="Attrition_Rate",
            y="JobRole",
            orientation="h",
            text_auto=".2f",
            title="Job Role-wise Attrition Rate"
        )
        show_chart(fig)


# ==================================================
# 9. WORKFORCE ANALYSIS
# ==================================================

elif page == "Workforce Analysis":

    show_header(
        "Workforce Analysis",
        "Explore employee demographics, compensation and work patterns."
    )

    left_col, right_col = st.columns(2)

    with left_col:

        if "Age" in df.columns:
            fig = px.histogram(
                df,
                x="Age",
                color="Attrition",
                nbins=20,
                title="Employee Age Distribution"
            )
            show_chart(fig)

        if "MonthlyIncome" in df.columns:
            fig = px.box(
                df,
                x="Attrition",
                y="MonthlyIncome",
                color="Attrition",
                title="Monthly Income vs Attrition"
            )
            show_chart(fig)

        if "YearsAtCompany" in df.columns:
            fig = px.box(
                df,
                x="Attrition",
                y="YearsAtCompany",
                color="Attrition",
                title="Years at Company vs Attrition"
            )
            show_chart(fig)

    with right_col:

        if "OverTime" in df.columns:
            overtime = (
                df.groupby("OverTime")["Attrition"]
                .apply(attrition_rate)
                .reset_index(name="Attrition Rate")
            )

            fig = px.bar(
                overtime,
                x="OverTime",
                y="Attrition Rate",
                title="Overtime and Attrition"
            )
            show_chart(fig)

        if "JobSatisfaction" in df.columns:
            satisfaction = (
                df.groupby("JobSatisfaction")["Attrition"]
                .apply(attrition_rate)
                .reset_index(name="Attrition Rate")
            )

            fig = px.bar(
                satisfaction,
                x="JobSatisfaction",
                y="Attrition Rate",
                title="Job Satisfaction and Attrition"
            )
            show_chart(fig)

        if "WorkLifeBalance" in df.columns:
            balance = (
                df.groupby("WorkLifeBalance")["Attrition"]
                .apply(attrition_rate)
                .reset_index(name="Attrition Rate")
            )

            fig = px.bar(
                balance,
                x="WorkLifeBalance",
                y="Attrition Rate",
                title="Work-Life Balance and Attrition"
            )
            show_chart(fig)

    st.markdown("### Correlation Analysis")

    numeric_df = df.select_dtypes(include=np.number)

    if not numeric_df.empty:
        fig = px.imshow(
            numeric_df.corr(),
            text_auto=".2f",
            aspect="auto",
            title="Numerical Feature Correlation Heatmap",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1
        )
        show_chart(fig)
    else:
        st.info("No numerical columns found.")


# ==================================================
# 10. ATTRITION PREDICTION
# ==================================================

elif page == "Attrition Prediction":

    show_header(
        "Attrition Prediction",
        "Estimate employee attrition probability using machine learning."
    )

    st.warning(
        "Predictions are estimates based on historical employee patterns. "
        "They are not certain outcomes."
    )

    @st.cache_resource
    def train_model(data):

        model_data = data[
            data["Attrition"].isin(["Yes", "No"])
        ].copy()

        y = model_data["Attrition"].map({
            "No": 0,
            "Yes": 1
        })

        drop_columns = [
            "Attrition",
            "EmployeeNumber",
            "EmployeeCount",
            "Over18",
            "StandardHours"
        ]

        X = model_data.drop(
            columns=drop_columns,
            errors="ignore"
        )

        X = X.loc[:, X.nunique(dropna=False) > 1]

        if len(X) < 10 or y.nunique() != 2:
            raise ValueError(
                "Not enough records or target categories for training."
            )

        numeric_columns = X.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_columns = X.select_dtypes(
            exclude=np.number
        ).columns.tolist()

        transformers = []

        if numeric_columns:
            numeric_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median"))
            ])

            transformers.append(
                ("numeric", numeric_pipeline, numeric_columns)
            )

        if categorical_columns:
            categorical_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ])

            transformers.append(
                ("categorical", categorical_pipeline, categorical_columns)
            )

        preprocessor = ColumnTransformer(transformers)

        model = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=150,
                random_state=42,
                class_weight="balanced"
            ))
        ])

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        model.fit(X, y)

        return model, accuracy, X.columns.tolist()

    try:

        with st.spinner("Training machine learning model..."):
            model, accuracy, feature_columns = train_model(df)

        a, b = st.columns(2)
        a.metric("Test Set Accuracy", f"{accuracy * 100:.2f}%")
        b.metric("Training Records", f"{df['Attrition'].isin(['Yes', 'No']).sum():,}")

        st.markdown("### Select an Employee")

        if "EmployeeNumber" in df.columns:
            employee_options = df["EmployeeNumber"].astype(str).tolist()

            selected = st.selectbox(
                "Employee Number",
                employee_options
            )

            employee = df[
                df["EmployeeNumber"].astype(str) == selected
            ].iloc[[0]]

        else:
            selected_index = st.selectbox(
                "Employee Row",
                df.index.tolist()
            )
            employee = df.loc[[selected_index]]

        drop_columns = [
            "Attrition",
            "EmployeeNumber",
            "EmployeeCount",
            "Over18",
            "StandardHours"
        ]

        employee_features = employee.drop(
            columns=drop_columns,
            errors="ignore"
        )

        employee_features = employee_features.reindex(
            columns=feature_columns
        )

        probability = model.predict_proba(employee_features)[0][1]
        prediction = model.predict(employee_features)[0]

        st.markdown("### Prediction Result")

        p1, p2 = st.columns(2)

        p1.metric(
            "Estimated Attrition Probability",
            f"{probability * 100:.2f}%"
        )

        p2.metric(
            "Model Prediction",
            "Likely to Leave" if prediction == 1 else "Likely to Stay"
        )

        st.progress(float(probability))

        st.caption(
            "This is a statistical estimate, not a guarantee or "
            "a recommendation to make employment decisions."
        )

        with st.expander("View selected employee details"):
            st.dataframe(
                employee,
                use_container_width=True,
                hide_index=True
            )

    except Exception as error:
        st.error(f"Model error: {error}")


# ==================================================
# 11. EMPLOYEE SEARCH
# ==================================================

elif page == "Employee Search":

    show_header(
        "Employee Search",
        "Search, filter and explore individual employee records."
    )

    search_text = st.text_input(
        "Search employee",
        placeholder="Search by employee number, department or job role..."
    )

    filtered = df.copy()

    if search_text:
        search_mask = filtered.astype(str).apply(
            lambda column: column.str.contains(
                search_text,
                case=False,
                na=False
            )
        ).any(axis=1)

        filtered = filtered[search_mask]

    if "Department" in filtered.columns:

        departments = sorted(
            filtered["Department"].dropna().unique().tolist()
        )

        selected_departments = st.multiselect(
            "Department",
            departments
        )

        if selected_departments:
            filtered = filtered[
                filtered["Department"].isin(selected_departments)
            ]

    if "Attrition" in filtered.columns:

        selected_attrition = st.multiselect(
            "Attrition Status",
            ["Yes", "No"]
        )

        if selected_attrition:
            filtered = filtered[
                filtered["Attrition"].isin(selected_attrition)
            ]

    st.metric("Matching Employees", f"{len(filtered):,}")

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# 12. DOWNLOAD REPORTS
# ==================================================

elif page == "Download Reports":

    show_header(
        "Download Reports",
        "Export your HR analysis results."
    )

    summary = pd.DataFrame({
        "Metric": [
            "Total Employees",
            "Employees Left",
            "Employees Stayed",
            "Attrition Rate"
        ],
        "Value": [
            total,
            left,
            stayed,
            f"{rate:.2f}%"
        ]
    })

    st.markdown("### Overall Attrition Summary")
    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "📥 Download Cleaned Employee Dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="cleaned_hr_employee_data.csv",
        mime="text/csv"
    )

    st.download_button(
        "📥 Download Attrition Summary",
        data=summary.to_csv(index=False).encode("utf-8"),
        file_name="hr_attrition_summary.csv",
        mime="text/csv"
    )

    if "Department" in df.columns:

        department_report = (
            df.groupby("Department")
            .agg(
                Total_Employees=("Attrition", "size"),
                Employees_Left=(
                    "Attrition",
                    lambda x: (x == "Yes").sum()
                )
            )
            .reset_index()
        )

        department_report["Attrition_Rate"] = (
            department_report["Employees_Left"]
            / department_report["Total_Employees"] * 100
        )

        st.download_button(
            "📥 Download Department Analysis",
            data=department_report.to_csv(index=False).encode("utf-8"),
            file_name="department_attrition_report.csv",
            mime="text/csv"
        )

    st.success("Reports are ready.")
