import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from shiny import App, ui, render, reactive

# ==============================================================================
# 1. DATA LOADING & PREPARATION
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "merged_heart_medicare_2014_2016.csv")

df = pd.read_csv(DATA_FILE)

# Ensure numeric columns are properly typed
num_cols = [
    "Data_Value",
    "TOT_MDCR_STDZD_PYMT_PC",
    "IP_MDCR_STDZD_PYMT_PC",
    "OP_MDCR_STDZD_PYMT_PC",
    "ACUTE_HOSP_READMSN_PCT",
    "ER_VISITS_PER_1000_BENES",
    "OP_VISITS_PER_1000_BENES",
    "EM_EVNTS_PER_1000_BENES",
]
for col in num_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

df_clean = df.dropna(subset=["Data_Value", "TOT_MDCR_STDZD_PYMT_PC"]).copy()

# Compute K-Means Clusters (k=3) on County-Level Averages for Geographic Archetypes
county_cols = [
    "Data_Value",
    "TOT_MDCR_STDZD_PYMT_PC",
    "IP_MDCR_STDZD_PYMT_PC",
    "OP_MDCR_STDZD_PYMT_PC",
    "ACUTE_HOSP_READMSN_PCT",
    "ER_VISITS_PER_1000_BENES",
    "OP_VISITS_PER_1000_BENES",
]
county_df = (
    df_clean.groupby(["LocationAbbr", "LocationDesc"], as_index=False)[county_cols]
    .mean()
    .dropna()
)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(county_df[county_cols])
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
county_df["Cluster"] = kmeans.fit_predict(X_scaled).astype(str)

# Choices for UI widgets
states_list = ["All States"] + sorted(df_clean["LocationAbbr"].dropna().unique().tolist())
sex_list = sorted(df_clean["Stratification1"].dropna().unique().tolist())
race_list = sorted(df_clean["Stratification2"].dropna().unique().tolist())

spending_options = {
    "TOT_MDCR_STDZD_PYMT_PC": "Total Standardized Per-Capita Spending ($)",
    "IP_MDCR_STDZD_PYMT_PC": "Inpatient Per-Capita Spending ($)",
    "OP_MDCR_STDZD_PYMT_PC": "Outpatient Per-Capita Spending ($)",
    "ER_VISITS_PER_1000_BENES": "ER Visits per 1,000 Beneficiaries",
    "OP_VISITS_PER_1000_BENES": "Outpatient Visits per 1,000 Beneficiaries",
    "ACUTE_HOSP_READMSN_PCT": "Acute Hospital Readmission Rate (%)",
}

# ==============================================================================
# 2. USER INTERFACE (3 TABS, OVERVIEW FIRST, 6 REACTIVE WIDGETS)
# ==============================================================================
app_ui = ui.page_navbar(
    # --------------------------------------------------------------------------
    # TAB 1: OVERVIEW & INTERACTIVE DATA SNAPSHOT (Requirement 2 & 5)
    # --------------------------------------------------------------------------
    ui.nav_panel(
        "1. Project Overview & Data",
        ui.layout_sidebar(
            ui.sidebar(
                ui.h4("Data Explorer Filters"),
                # Widget 1: State Dropdown
                ui.input_select(
                    "state_filter",
                    "Select State:",
                    choices=states_list,
                    selected="All States",
                ),
                # Widget 2: Sex Stratification Dropdown
                ui.input_select(
                    "sex_filter",
                    "Sex Stratification:",
                    choices=["All"] + sex_list,
                    selected="Overall",
                ),
                # Widget 3: Race/Ethnicity Checkbox Group
                ui.input_checkbox_group(
                    "race_filter",
                    "Race / Ethnicity:",
                    choices=race_list,
                    selected=race_list,
                ),
                width=300,
            ),
            ui.card(
                ui.card_header("Project Objective & Research Questions"),
                ui.p(
                    "This application explores the relationship between Medicare spending, healthcare quality indicators, "
                    "and county-level heart disease mortality rates among U.S. adults ages 35 and older. "
                    "Using CDC Heart Disease Mortality data merged with CMS Medicare Geographic Variation metrics, "
                    "our analysis addresses three key questions:"
                ),
                ui.tags.ol(
                    ui.tags.li("How do Medicare spending and healthcare quality indicators statistically relate to heart disease mortality?"),
                    ui.tags.li("Which healthcare utilization and spending variables are the strongest predictors of mortality rates?"),
                    ui.tags.li("Do U.S. counties segment into distinct geographic archetypes based on spending and health outcomes?"),
                ),
            ),
            ui.layout_columns(
                ui.value_box("Filtered Observations", ui.output_text("kpi_count")),
                ui.value_box("Avg Mortality (per 100k)", ui.output_text("kpi_mort")),
                ui.value_box("Avg Medicare Spending", ui.output_text("kpi_spend")),
            ),
            ui.card(
                ui.card_header("Interactive Dataset Snapshot (Searchable & Sortable)"),
                # Requirement 5: Interactive Data Table
                ui.output_data_frame("interactive_table"),
            ),
        ),
    ),

    # --------------------------------------------------------------------------
    # TAB 2: VISUALIZATIONS & CLUSTERS (Requirement 3: 4 Graphics)
    # --------------------------------------------------------------------------
    ui.nav_panel(
        "2. Visualizations & Clusters",
        ui.layout_sidebar(
            ui.sidebar(
                ui.h4("Chart Controls"),
                # Widget 4: Spending / Utilization Metric Selector
                ui.input_select(
                    "metric_select",
                    "Select Spending / Utilization Metric:",
                    choices=spending_options,
                    selected="TOT_MDCR_STDZD_PYMT_PC",
                ),
                # Widget 5: Mortality Rate Range Slider
                ui.input_slider(
                    "mort_range",
                    "Filter County Mortality Rate (per 100k):",
                    min=0,
                    max=1000,
                    value=[50, 950],
                ),
                width=300,
            ),
            ui.layout_columns(
                ui.card(
                    ui.card_header("Graphic 1: Spending/Utilization vs. Mortality"),
                    ui.output_ui("plot_scatter"),
                ),
                ui.card(
                    ui.card_header("Graphic 2: Top 15 States by Avg Heart Disease Mortality"),
                    ui.output_ui("plot_state_bar"),
                ),
            ),
            ui.layout_columns(
                ui.card(
                    ui.card_header("Graphic 3: Mortality Distribution by Race/Ethnicity"),
                    ui.output_ui("plot_race_box"),
                ),
                ui.card(
                    ui.card_header("Graphic 4: K-Means County Archetypes (k=3)"),
                    ui.output_ui("plot_clusters"),
                ),
            ),
        ),
    ),

    # --------------------------------------------------------------------------
    # TAB 3: STATISTICAL MODEL & SUMMARY (Requirement 4)
    # --------------------------------------------------------------------------
    ui.nav_panel(
        "3. Regression Model & Summary",
        ui.layout_sidebar(
            ui.sidebar(
                ui.h4("Interactive OLS Model Builder"),
                # Widget 6: Predictor Checkboxes for Reactive OLS Model
                ui.input_checkbox_group(
                    "model_predictors",
                    "Select Healthcare Predictors to Include:",
                    choices={
                        "IP_MDCR_STDZD_PYMT_PC": "Inpatient Spending ($)",
                        "OP_MDCR_STDZD_PYMT_PC": "Outpatient Spending ($)",
                        "ACUTE_HOSP_READMSN_PCT": "Hospital Readmission (%)",
                        "ER_VISITS_PER_1000_BENES": "ER Visits (per 1,000)",
                        "OP_VISITS_PER_1000_BENES": "Outpatient Visits (per 1,000)",
                        "EM_EVNTS_PER_1000_BENES": "E&M Events (per 1,000)",
                    },
                    selected=[
                        "IP_MDCR_STDZD_PYMT_PC",
                        "OP_MDCR_STDZD_PYMT_PC",
                        "ACUTE_HOSP_READMSN_PCT",
                        "ER_VISITS_PER_1000_BENES",
                    ],
                ),
                ui.p(
                    "Note: Demographic controls (Sex & Race/Ethnicity) are automatically included in the model.",
                    style="font-size: 0.85em; color: #555;",
                ),
                width=300,
            ),
            ui.card(
                ui.card_header("OLS Regression Model Summary (HC3 Robust Standard Errors)"),
                ui.output_text_verbatim("ols_summary_text"),
            ),
            ui.card(
                ui.card_header("Standardized Effect Size Comparison (t-Statistics)"),
                ui.output_ui("plot_model_coefs"),
            ),
        ),
    ),
    title="Team 4: Medicare Spending & Heart Disease Mortality",
)


# ==============================================================================
# 3. SERVER LOGIC (REACTIVE FUNCTIONS)
# ==============================================================================
def server(input, output, session):

    # Reactive filtered dataset for Tab 1 & Tab 2
    @reactive.calc
    def filtered_data():
        d = df_clean.copy()
        if input.state_filter() != "All States":
            d = d[d["LocationAbbr"] == input.state_filter()]
        if input.sex_filter() != "All":
            d = d[d["Stratification1"] == input.sex_filter()]
        if input.race_filter():
            d = d[d["Stratification2"].isin(input.race_filter())]
        d = d[
            (d["Data_Value"] >= input.mort_range()[0])
            & (d["Data_Value"] <= input.mort_range()[1])
        ]
        return d

    # KPI Boxes on Tab 1
    @render.text
    def kpi_count():
        return f"{len(filtered_data()):,}"

    @render.text
    def kpi_mort():
        d = filtered_data()
        return f"{d['Data_Value'].mean():.1f}" if len(d) > 0 else "N/A"

    @render.text
    def kpi_spend():
        d = filtered_data()
        return f"${d['TOT_MDCR_STDZD_PYMT_PC'].mean():,.0f}" if len(d) > 0 else "N/A"

    # Interactive Data Table (Requirement 5)
    @render.data_frame
    def interactive_table():
        cols_to_show = [
            "LocationAbbr",
            "LocationDesc",
            "Stratification1",
            "Stratification2",
            "Data_Value",
            "TOT_MDCR_STDZD_PYMT_PC",
            "IP_MDCR_STDZD_PYMT_PC",
            "OP_MDCR_STDZD_PYMT_PC",
            "ER_VISITS_PER_1000_BENES",
            "ACUTE_HOSP_READMSN_PCT",
        ]
        display_df = filtered_data()[cols_to_show].head(500).round(2)
        display_df.columns = [
            "State",
            "County",
            "Sex",
            "Race/Ethnicity",
            "Mortality Rate",
            "Total Spend ($)",
            "Inpatient ($)",
            "Outpatient ($)",
            "ER Visits/1k",
            "Readmission %",
        ]
        return render.DataGrid(display_df, filters=True)

    # Graphic 1: Scatter Plot
    @render.ui
    def plot_scatter():
        d = filtered_data().sample(min(len(filtered_data()), 2500), random_state=42)
        metric = input.metric_select()
        fig = px.scatter(
            d,
            x=metric,
            y="Data_Value",
            color="Stratification1",
            opacity=0.5,
            labels={
                metric: spending_options[metric],
                "Data_Value": "Mortality Rate (per 100k)",
                "Stratification1": "Sex",
            },
            height=380,
        )
        return ui.HTML(fig.to_html(include_plotlyjs="cdn"))

    # Graphic 2: Top 15 States Bar Chart
    @render.ui
    def plot_state_bar():
        d = df_clean[
            (df_clean["Data_Value"] >= input.mort_range()[0])
            & (df_clean["Data_Value"] <= input.mort_range()[1])
        ]
        state_avg = (
            d.groupby("LocationAbbr", as_index=False)["Data_Value"]
            .mean()
            .sort_values("Data_Value", ascending=False)
            .head(15)
        )
        fig = px.bar(
            state_avg,
            x="LocationAbbr",
            y="Data_Value",
            color="Data_Value",
            color_continuous_scale="Reds",
            labels={
                "LocationAbbr": "State",
                "Data_Value": "Avg Mortality Rate",
            },
            height=380,
        )
        return ui.HTML(fig.to_html(include_plotlyjs="cdn"))

    # Graphic 3: Boxplot by Race/Ethnicity
    @render.ui
    def plot_race_box():
        d = filtered_data()
        fig = px.box(
            d,
            x="Stratification2",
            y="Data_Value",
            color="Stratification2",
            labels={
                "Stratification2": "Race / Ethnicity",
                "Data_Value": "Mortality Rate (per 100k)",
            },
            height=380,
        )
        fig.update_layout(showlegend=False)
        return ui.HTML(fig.to_html(include_plotlyjs="cdn"))

    # Graphic 4: K-Means Cluster Scatter Plot
    @render.ui
    def plot_clusters():
        c_filtered = county_df[
            (county_df["Data_Value"] >= input.mort_range()[0])
            & (county_df["Data_Value"] <= input.mort_range()[1])
        ]
        fig = px.scatter(
            c_filtered,
            x="TOT_MDCR_STDZD_PYMT_PC",
            y="Data_Value",
            color="Cluster",
            hover_data=["LocationDesc", "LocationAbbr"],
            labels={
                "TOT_MDCR_STDZD_PYMT_PC": "Total Per-Capita Medicare Spending ($)",
                "Data_Value": "Avg County Mortality Rate",
                "Cluster": "K-Means Cluster",
            },
            height=380,
        )
        return ui.HTML(fig.to_html(include_plotlyjs="cdn"))

    # Reactive OLS Model Computation (Requirement 4)
    @reactive.calc
    def fit_ols_model():
        preds = list(input.model_predictors())
        if not preds:
            preds = ["IP_MDCR_STDZD_PYMT_PC"]

        model_cols = ["Data_Value", "Stratification1", "Stratification2"] + preds
        m_df = df_clean[model_cols].dropna().copy()

        if len(m_df) > 15000:
            m_df = m_df.sample(15000, random_state=42)

        X = pd.get_dummies(
            m_df[["Stratification1", "Stratification2"] + preds],
            drop_first=True,
            dtype=float,
        )
        X = sm.add_constant(X)
        y = m_df["Data_Value"]

        model = sm.OLS(y, X).fit(cov_type="HC3")
        return model

    # Model Summary Output
    @render.text
    def ols_summary_text():
        model = fit_ols_model()
        return str(model.summary())

    # Supporting Model Coefficient Plot
    @render.ui
    def plot_model_coefs():
        model = fit_ols_model()
        tvals = model.tvalues.drop("const", errors="ignore").sort_values()
        coef_df = pd.DataFrame({"Variable": tvals.index, "t_stat": tvals.values})
        fig = px.bar(
            coef_df,
            x="t_stat",
            y="Variable",
            orientation="h",
            color="t_stat",
            color_continuous_scale="RdBu_r",
            labels={"t_stat": "t-Statistic (Statistical Significance)", "Variable": ""},
            height=380,
        )
        return ui.HTML(fig.to_html(include_plotlyjs="cdn"))

app = App(app_ui, server)
