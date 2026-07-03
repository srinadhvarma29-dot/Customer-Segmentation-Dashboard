import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Customer Segmentation Dashboard",
                   layout="wide")

st.title("🛍 Customer Segmentation Dashboard")

# Upload Dataset
uploaded_file = st.file_uploader("UploadMall_Customers.csv", type=["csv"])

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset")
    st.dataframe(df)

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", len(df))
    col2.metric("Average Age", round(df["Age"].mean(), 1))
    col3.metric("Average Income", round(df["Annual Income (k$)"].mean(), 1))
    col4.metric("Average Spending", round(df["Spending Score (1-100)"].mean(), 1))

    st.divider()

    # Charts
    c1, c2 = st.columns(2)

    with c1:
        fig = px.histogram(df,
                           x="Age",
                           nbins=20,
                           title="Age Distribution")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.pie(df,
                     names="Gender",
                     title="Gender Distribution")
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        fig = px.histogram(df,
                           x="Annual Income (k$)",
                           title="Annual Income Distribution")
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        fig = px.histogram(df,
                           x="Spending Score (1-100)",
                           title="Spending Score Distribution")
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.header("Customer Segmentation")

    X = df[['Annual Income (k$)',
            'Spending Score (1-100)']]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    clusters = st.slider("Select Number of Clusters",
                         2,
                         10,
                         5)

    model = KMeans(n_clusters=clusters,
                   random_state=42)

    df["Cluster"] = model.fit_predict(X_scaled)

    fig = px.scatter(df,
                     x="Annual Income (k$)",
                     y="Spending Score (1-100)",
                     color=df["Cluster"].astype(str),
                     hover_data=["CustomerID", "Age", "Gender"],
                     title="Customer Segments")

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cluster Summary")

    summary = df.groupby("Cluster")[["Age",
                                     "Annual Income (k$)",
                                     "Spending Score (1-100)"]].mean()

    st.dataframe(summary)

    st.subheader("Segmented Customers")

    st.dataframe(df)

    csv = df.to_csv(index=False).encode()

    st.download_button(
        "Download Segmented Data",
        csv,
        "Customer_Segmentation.csv",
        "text/csv"
    )

else:
    st.info("Please upload Mall_Customers.csv")