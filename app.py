import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    layout="wide"
)

# -----------------------------
# Load Data
# -----------------------------

@st.cache_data
def load_data():
    customers = pd.read_csv(
        "data/processed/customer_segments.csv"
    )

    summary = pd.read_csv(
        "data/processed/segment_summary.csv"
    )

    return customers, summary


customer_df, summary_df = load_data()


# -----------------------------
# Title
# -----------------------------

st.title("AI-Based Customer Segmentation Dashboard")

st.write(
    "Customer segmentation using K-Means clustering based on "
    "RFM, purchasing behaviour and cancellation behaviour."
)


# -----------------------------
# Overall Metrics
# -----------------------------

st.subheader("Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Customers",
    len(customer_df)
)

col2.metric(
    "Customer Segments",
    customer_df["Cluster"].nunique()
)

col3.metric(
    "Average Spending",
    f"{customer_df['Monetary'].mean():,.2f}"
)

col4.metric(
    "Average Orders",
    f"{customer_df['Frequency'].mean():.2f}"
)


# -----------------------------
# Segment Distribution
# -----------------------------

st.subheader("Customer Segment Distribution")

segment_counts = customer_df["Segment"].value_counts()

fig, ax = plt.subplots(figsize=(8, 4))

segment_counts.plot(
    kind="bar",
    ax=ax
)

ax.set_xlabel("Customer Segment")
ax.set_ylabel("Number of Customers")
ax.set_title("Customers in Each Segment")

plt.xticks(rotation=20)

st.pyplot(fig)


# -----------------------------
# Segment Summary
# -----------------------------

st.subheader("Segment Summary")

st.dataframe(
    summary_df,
    use_container_width=True
)


# -----------------------------
# Segment Analysis
# -----------------------------

st.subheader("Explore a Customer Segment")

selected_segment = st.selectbox(
    "Select Segment",
    customer_df["Segment"].unique()
)

segment_data = customer_df[
    customer_df["Segment"] == selected_segment
]


col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Customers",
    len(segment_data)
)

col2.metric(
    "Average Spending",
    f"{segment_data['Monetary'].mean():,.2f}"
)

col3.metric(
    "Average Frequency",
    f"{segment_data['Frequency'].mean():.2f}"
)

col4.metric(
    "Average Recency",
    f"{segment_data['Recency'].mean():.2f} days"
)


# -----------------------------
# Segment Characteristics
# -----------------------------

st.write("### Segment Characteristics")

characteristics = pd.DataFrame({
    "Feature": [
        "Recency",
        "Frequency",
        "Monetary",
        "Average Order Value",
        "Unique Products",
        "Cancellation Rate"
    ],

    "Average Value": [
        segment_data["Recency"].mean(),
        segment_data["Frequency"].mean(),
        segment_data["Monetary"].mean(),
        segment_data["AverageOrderValue"].mean(),
        segment_data["UniqueProducts"].mean(),
        segment_data["CancellationRate"].mean()
    ]
})

st.dataframe(
    characteristics.round(2),
    use_container_width=True
)


# -----------------------------
# Customer Lookup
# -----------------------------

st.subheader("Customer Lookup")

customer_id = st.selectbox(
    "Select Customer ID",
    sorted(customer_df["Customer ID"].unique())
)

customer = customer_df[
    customer_df["Customer ID"] == customer_id
].iloc[0]

st.write(
    f"### Customer Segment: {customer['Segment']}"
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Recency",
    f"{customer['Recency']} days"
)

col2.metric(
    "Frequency",
    int(customer["Frequency"])
)

col3.metric(
    "Monetary",
    f"{customer['Monetary']:,.2f}"
)

col4, col5, col6 = st.columns(3)

col4.metric(
    "Average Order Value",
    f"{customer['AverageOrderValue']:,.2f}"
)

col5.metric(
    "Unique Products",
    int(customer["UniqueProducts"])
)

col6.metric(
    "Cancellation Rate",
    f"{customer['CancellationRate']:.2%}"
)


# -----------------------------
# Raw Customer Data
# -----------------------------

with st.expander("View Customer Dataset"):

    st.dataframe(
        customer_df,
        use_container_width=True
    )