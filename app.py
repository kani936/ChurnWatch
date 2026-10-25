
import os
from datetime import date

import gradio as gr
import pandas as pd
import plotly.express as px


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "unified_customer_dataset.csv")
INTERVENTIONS_FILE = os.path.join(BASE_DIR, "interventions.csv")

REQUIRED_COLUMNS = [
    "customerID", "Contract", "tenure", "MonthlyCharges", "Churn",
    "RiskScore", "RiskLevel", "RecommendedAction", "lifecycle_status",
    "region", "current_month_usage", "previous_month_usage",
    "usage_change_pct", "days_since_last_active",
    "failed_payments_90d", "unresolved_ticket_count"
]


def load_data():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(
            "unified_customer_dataset.csv not found. "
            "Run python prepare_data.py first."
        )

    df = pd.read_csv(DATA_FILE)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]

    if missing:
        raise ValueError(
            "The unified dataset is missing columns: " + ", ".join(missing)
        )
    return df


def build_charts():
    df = load_data()

    # 1. Churned vs retained customers
    churn_counts = (
        df["Churn"].astype(str).str.strip().str.title()
        .value_counts()
        .rename_axis("Customer Status")
        .reset_index(name="Customers")
    )
    churn_chart = px.pie(
        churn_counts,
        names="Customer Status",
        values="Customers",
        title="Churned vs Retained Customers",
        hole=0.4,
    )

    # 2. High, Medium and Low risk distribution
    risk_counts = (
        df["RiskLevel"].value_counts()
        .reindex(["High", "Medium", "Low"], fill_value=0)
        .rename_axis("Risk Level")
        .reset_index(name="Customers")
    )
    risk_chart = px.bar(
        risk_counts,
        x="Risk Level",
        y="Customers",
        title="Customer Risk Distribution",
        text="Customers",
    )

    # 3. Churn by contract type
    contract_data = df.copy()
    contract_data["Churn Status"] = (
        contract_data["Churn"].astype(str).str.strip().str.title()
    )
    contract_summary = (
        contract_data.groupby(
            ["Contract", "Churn Status"]
        ).size().reset_index(name="Customers")
    )
    contract_chart = px.bar(
        contract_summary,
        x="Contract",
        y="Customers",
        color="Churn Status",
        barmode="group",
        title="Churn by Contract Type",
    )

    # 4. Churn by customer tenure group
    tenure_data = df.copy()
    tenure_data["Tenure Group"] = pd.cut(
        tenure_data["tenure"],
        bins=[-1, 12, 24, 48, float("inf")],
        labels=["0–12 months", "13–24 months",
                "25–48 months", "49+ months"],
    )
    tenure_data["Churn Status"] = (
        tenure_data["Churn"].astype(str).str.strip().str.title()
    )
    tenure_summary = (
        tenure_data.groupby(
            ["Tenure Group", "Churn Status"], observed=False
        ).size().reset_index(name="Customers")
    )
    tenure_chart = px.bar(
        tenure_summary,
        x="Tenure Group",
        y="Customers",
        color="Churn Status",
        barmode="group",
        title="Churn by Customer Tenure",
    )

    return churn_chart, risk_chart, contract_chart, tenure_chart

def analyze_dataset():
    try:
        df = load_data()
    except Exception as error:
        return (
            f"### Data loading error\n{error}",
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            None,
            None,
        )

    total = len(df)
    churned = int(df["Churn"].astype(str).str.lower().eq("yes").sum())
    active = total - churned
    churn_rate = churned / total * 100 if total else 0

    kpis = pd.DataFrame({
        "Metric": [
            "Total Customers",
            "Churned Customers",
            "Non-churned Customers",
            "Observed Churn Rate",
            "High-risk Customers",
            "Medium-risk Customers",
            "Low-risk Customers",
        ],
        "Value": [
            total,
            churned,
            active,
            f"{churn_rate:.2f}%",
            int(df["RiskLevel"].eq("High").sum()),
            int(df["RiskLevel"].eq("Medium").sum()),
            int(df["RiskLevel"].eq("Low").sum()),
        ],
    })

    risk_summary = (
        df["RiskLevel"].value_counts()
        .reindex(["High", "Medium", "Low"], fill_value=0)
        .rename_axis("Risk Level")
        .reset_index(name="Customer Count")
    )

    lifecycle_summary = (
        df["lifecycle_status"].value_counts()
        .rename_axis("Lifecycle Status")
        .reset_index(name="Customer Count")
    )
    
    df["MonthlyRevenueImpactProxy"] = (
    df["MonthlyCharges"] * df["RiskScore"] / 11
)

    queue = df[
    df["Churn"].astype(str).str.lower().ne("yes")
    & df["RiskLevel"].isin(["High", "Medium"])
].copy()

    queue = queue.sort_values(
    ["RiskScore", "MonthlyRevenueImpactProxy"],
    ascending=[False, False]
)

    queue_columns = [
    "customerID", "Contract", "tenure", "MonthlyCharges",
    "MonthlyRevenueImpactProxy", "region", "RiskScore",
    "RiskLevel", "usage_change_pct", "days_since_last_active",
    "failed_payments_90d", "unresolved_ticket_count",
    "RecommendedAction"
]
    queue = queue[queue_columns].head(100)

    scored_path = os.path.join(BASE_DIR, "churnwatch_scored_customers.csv")
    queue_path = os.path.join(BASE_DIR, "churnwatch_at_risk_queue.csv")

    df.to_csv(scored_path, index=False)
    queue.to_csv(queue_path, index=False)

    note = (
        "## ChurnWatch — Customer Retention Dashboard\n"
        f"- **Total customers:** {total:,}\n"
        f"- **Customers recorded as churned:** {churned:,}\n"
        f"- **Observed churn rate:** {churn_rate:.2f}%\n\n"
        "### Data and methodology notes\n"
        "- Risk scores are rule-based priorities, not calibrated churn probabilities.\n"
        "- Subscription and churn fields come from the original Telco dataset.\n"
        "- Product usage, geography, payment, and ticket fields are simulated "
        "for demonstration and are not real customer history.\n"
        "- The lifecycle labels are rule-based categories, not a verified "
        "historical lifecycle timeline.\n"
        "- The at-risk queue displays up to 100 Medium- and High-risk customers."
    )

    return (
        note, kpis, risk_summary, lifecycle_summary, scored_path, queue_path
    )


def add_intervention(customer_id, owner, action, sla_date, outcome, notes):
    customer_id = str(customer_id or "").strip()
    owner = str(owner or "").strip()
    action = str(action or "").strip()
    outcome = str(outcome or "Pending").strip()
    notes = str(notes or "").strip()
    sla_date = str(sla_date or "").strip()

    if not customer_id or not owner or not action:
        return "Please enter Customer ID, Assigned Owner, and Retention Action."

    try:
        df = load_data()
        if customer_id not in df["customerID"].astype(str).values:
            return (
                "Customer ID not found in the unified dataset. "
                "Please copy an ID from the at-risk queue."
            )
    except Exception as error:
        return f"Could not validate customer: {error}"

    new_row = pd.DataFrame([{
        "Date Recorded": str(date.today()),
        "Customer ID": customer_id,
        "Owner": owner,
        "Action": action,
        "SLA Date": sla_date,
        "Outcome": outcome,
        "Notes": notes,
        "Data Note": "Demonstration intervention entry",
    }])

    try:
        if os.path.exists(INTERVENTIONS_FILE):
            old = pd.read_csv(INTERVENTIONS_FILE, dtype=str).fillna("")
            new_row = pd.concat([old, new_row], ignore_index=True)

        new_row.to_csv(INTERVENTIONS_FILE, index=False)
        return f"Intervention saved for customer {customer_id}."
    except Exception as error:
        return f"Could not save intervention: {error}"



def load_interventions():
    columns = [
        "Date Recorded", "Customer ID", "Owner", "Action",
        "SLA Date", "Outcome", "Notes", "Data Note"
    ]

    if os.path.exists(INTERVENTIONS_FILE):
        df = pd.read_csv(INTERVENTIONS_FILE, dtype=str).fillna("")
        df = df.reindex(columns=columns, fill_value="")

    else:
        df = pd.DataFrame(columns=columns)

    today = date.today()

    def get_sla_status(row):
        outcome = str(row.get("Outcome", "")).strip().lower()
        sla_date = str(row.get("SLA Date", "")).strip()

        if outcome and outcome != "pending":
            return "Completed"

        if not sla_date or sla_date.lower() in ("nan", "none", "null"):
            return "No SLA Date"

        try:
            due_date = date.fromisoformat(sla_date[:10])
        except ValueError:
            return "Invalid SLA Date"

        if due_date < today:
            return "Overdue"
        elif due_date == today:
            return "Due Today"
        else:
            return "On Track"

    df["SLA Status"] = df.apply(get_sla_status, axis=1)

    return df

    
def summarize_interventions():
    df = load_interventions()

    if df.empty:
        return pd.DataFrame({
            "Metric": [
                "Total Interventions",
                "Pending",
                "Retained",
                "Churned",
                "No Response",
                "Retention Success Rate"
            ],
            "Value": [0, 0, 0, 0, 0, "N/A"]
        })

    outcomes = (
        df["Outcome"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    total = len(df)
    pending = int(outcomes.eq("pending").sum())
    retained = int(outcomes.eq("retained").sum())
    churned = int(outcomes.eq("churned").sum())
    no_response = int(outcomes.eq("no response").sum())

    resolved = retained + churned
    success_rate = (
        f"{retained / resolved * 100:.2f}%"
        if resolved else "N/A"
    )

    return pd.DataFrame({
        "Metric": [
            "Total Interventions",
            "Pending",
            "Retained",
            "Churned",
            "No Response",
            "Retention Success Rate"
        ],
        "Value": [
            total,
            pending,
            retained,
            churned,
            no_response,
            success_rate
        ]
    })



def summarize_monthly_performance():
    df = load_interventions()

    if df.empty:
        return pd.DataFrame(columns=[
            "Month",
            "Interventions",
            "Retained",
            "Churned",
            "Pending",
            "Retention Success Rate"
        ])

    df["Date Recorded"] = pd.to_datetime(
        df["Date Recorded"], errors="coerce"
    )
    df = df.dropna(subset=["Date Recorded"]).copy()

    if df.empty:
        return pd.DataFrame(columns=[
            "Month",
            "Interventions",
            "Retained",
            "Churned",
            "Pending",
            "Retention Success Rate"
        ])

    df["Month"] = df["Date Recorded"].dt.to_period("M").astype(str)
    df["Outcome Clean"] = (
        df["Outcome"].fillna("").astype(str).str.strip().str.lower()
    )

    rows = []

    for month, group in df.groupby("Month", sort=True):
        retained = int(group["Outcome Clean"].eq("retained").sum())
        churned = int(group["Outcome Clean"].eq("churned").sum())
        pending = int(group["Outcome Clean"].eq("pending").sum())
        resolved = retained + churned

        success_rate = (
            f"{retained / resolved * 100:.2f}%"
            if resolved else "N/A"
        )

        rows.append({
            "Month": month,
            "Interventions": len(group),
            "Retained": retained,
            "Churned": churned,
            "Pending": pending,
            "Retention Success Rate": success_rate,
        })

    return pd.DataFrame(rows)


with gr.Blocks(title="ChurnWatch | Customer Retention Analytics") as demo:
    gr.Markdown(
        """
        # ChurnWatch
        ### Customer Retention and Churn Risk Analytics

        Identify customer segments that may need attention, review risk signals,
        and record retention follow-up actions.
        """
    )

    with gr.Tab("Dashboard"):
        analyze_button = gr.Button("Refresh Dashboard", variant="primary")
        message = gr.Markdown()
        
        gr.Markdown("### Customer Analytics Charts")

        with gr.Row():
            churn_chart_output = gr.Plot(label="Churn Distribution")
            risk_chart_output = gr.Plot(label="Risk Distribution")

        contract_chart_output = gr.Plot(label="Contract Churn Analysis")
        tenure_chart_output = gr.Plot(label="Tenure Churn Analysis")

        with gr.Row():
            kpi_table = gr.Dataframe(label="Customer KPIs", interactive=False)
            risk_table = gr.Dataframe(label="Risk Distribution", interactive=False)

        lifecycle_table = gr.Dataframe(
            label="Customer Lifecycle Distribution", interactive=False
        )

        scored_download = gr.File(label="Download Unified Scored Dataset")
        queue_download = gr.File(label="Download At-risk Customer Queue")

        analyze_button.click(
            fn=analyze_dataset,
            inputs=[],
            outputs=[
                message, kpi_table, risk_table, lifecycle_table,
                scored_download, queue_download
            ],
        )
        
        analyze_button.click(
            fn=build_charts,
            inputs=[],
            outputs=[
                churn_chart_output,
                risk_chart_output,
                contract_chart_output,
                tenure_chart_output,
            ],
        )

    with gr.Tab("At-risk Customer Queue"):
        gr.Markdown(
            "Click Refresh Dashboard first to generate the latest queue CSV. "
            "The downloaded queue includes risk signals and suggested actions."
        )
        gr.File(
            value=(
                os.path.join(BASE_DIR, "churnwatch_at_risk_queue.csv")
                if os.path.exists(
                    os.path.join(BASE_DIR, "churnwatch_at_risk_queue.csv")
                )
                else None
            ),
            label="Previously Generated Queue (if available)"
        )

    with gr.Tab("Retention Intervention Tracker"):
        gr.Markdown(
            "Use a real ID from the dataset for this demonstration. "
            "Entries are saved locally in interventions.csv."
        )

        with gr.Row():
            customer_id = gr.Textbox(label="Customer ID")
            owner = gr.Textbox(label="Assigned Owner")

        action = gr.Dropdown(
            choices=[
                "Personal retention call",
                "Offer a suitable plan",
                "Loyalty benefit",
                "Resolve customer concern",
                "Follow-up message",
                "Other",
            ],
            label="Retention Action",
        )

        with gr.Row():
            sla_date = gr.Textbox(
                label="SLA / Follow-up Date",
                placeholder="YYYY-MM-DD",
            )
            outcome = gr.Dropdown(
                choices=[
                    "Pending", "Contacted", "Retained",
                    "Churned", "No response"
                ],
                value="Pending",
                label="Outcome",
            )

        notes = gr.Textbox(label="Notes", lines=2)
        save_button = gr.Button("Save Intervention", variant="primary")
        intervention_status = gr.Markdown()

        save_button.click(
            fn=add_intervention,
            inputs=[
                customer_id, owner, action, sla_date, outcome, notes
            ],
            outputs=[intervention_status],
        )
        
        gr.Markdown("### Intervention Outcome Analytics")
        outcome_summary = gr.Dataframe(
            value=summarize_interventions(),
            label="Intervention Outcome Summary",
            interactive=False,
        )
        refresh_outcomes_button = gr.Button("Refresh Outcome Analytics")

        refresh_outcomes_button.click(
            fn=summarize_interventions,
            inputs=[],
            outputs=[outcome_summary],
        )
        
        
        gr.Markdown("### Monthly Retention Performance")
        monthly_summary = gr.Dataframe(
            value=summarize_monthly_performance(),
            label="Monthly Intervention Performance",
            interactive=False,
        )
        refresh_monthly_button = gr.Button("Refresh Monthly Performance")

        refresh_monthly_button.click(
            fn=summarize_monthly_performance,
            inputs=[],
            outputs=[monthly_summary],
        )


        gr.Markdown("### Intervention History")
        refresh_button = gr.Button("Refresh Intervention Records")
        intervention_table = gr.Dataframe(
            value=load_interventions(),
            label="Recorded Interventions",
            interactive=False,
        )

        refresh_button.click(
            fn=load_interventions,
            inputs=[],
            outputs=[intervention_table],
        )

    gr.Markdown(
        """
        ---
        **Project methodology:** Rule-based risk scoring for demonstration.
        Supplementary usage, geography, payment, and ticket data are simulated.
        The risk score is not a validated prediction of individual churn.
        """
    )


if __name__ == "__main__":
    demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860))
)

