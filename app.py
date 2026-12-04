
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="EDA Studio",
    page_icon="📊",
    layout="wide"
)

# Application heading
st.title("📊 EDA Studio for Any CSV")
st.write("Upload your dataset and explore your data.")

st.divider()

# CSV Upload
st.header("1. Upload Dataset")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        st.success("Dataset uploaded successfully!")

        # Dataset Overview
        st.header("2. Dataset Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Rows", df.shape[0])
        col2.metric("Total Columns", df.shape[1])
        col3.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

        # Dataset Preview
        st.header("3. Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        # Column Information
        st.header("4. Column Information")

        info = pd.DataFrame({
            "Column Name": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Non-Null Values": df.notnull().sum().values,
            "Missing Values": df.isnull().sum().values
        })

        st.dataframe(info, use_container_width=True)

        # VISUALIZATION SECTION
        st.divider()
        st.header("5. Data Visualization")
        st.write("Explore your dataset using different charts.")

        numeric_cols = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_cols = df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        if numeric_cols or categorical_cols:

            tab1, tab2, tab3, tab4 = st.tabs([
                "Histogram",
                "Bar Chart",
                "Box Plot",
                "Correlation Heatmap"
            ])

            # HISTOGRAM
            with tab1:
                st.subheader("Numerical Data Distribution")

                if numeric_cols:

                    selected_num = st.selectbox(
                        "Select numerical column",
                        numeric_cols,
                        key="hist"
                    )

                    values = df[selected_num].dropna()

                    if not values.empty:
                        fig, ax = plt.subplots(figsize=(9, 4))

                        sns.histplot(
                            values,
                            bins=15,
                            kde=True,
                            ax=ax
                        )

                        ax.set_title(
                            f"Distribution of {selected_num}"
                        )
                        ax.set_xlabel(selected_num)
                        ax.set_ylabel("Frequency")

                        st.pyplot(fig)
                        plt.close(fig)

                    else:
                        st.info("No valid values available.")

                else:
                    st.info("No numerical columns found.")

            # BAR CHART
            with tab2:
                st.subheader("Categorical Data Analysis")

                if categorical_cols:

                    selected_cat = st.selectbox(
                        "Select categorical column",
                        categorical_cols,
                        key="bar"
                    )

                    counts = (
                        df[selected_cat]
                        .fillna("Missing")
                        .astype(str)
                        .value_counts()
                        .head(15)
                    )

                    fig, ax = plt.subplots(figsize=(9, 4))

                    sns.barplot(
                        x=counts.index,
                        y=counts.values,
                        ax=ax
                    )

                    ax.set_title(
                        f"Distribution of {selected_cat}"
                    )
                    ax.set_xlabel(selected_cat)
                    ax.set_ylabel("Count")
                    ax.tick_params(
                        axis="x",
                        rotation=35
                    )

                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                else:
                    st.info("No categorical columns found.")

            # BOX PLOT
            with tab3:
                st.subheader("Outlier Visualization")

                if numeric_cols:

                    selected_box = st.selectbox(
                        "Select numerical column",
                        numeric_cols,
                        key="box"
                    )

                    values = df[selected_box].dropna()

                    if not values.empty:
                        fig, ax = plt.subplots(figsize=(9, 4))

                        sns.boxplot(
                            x=values,
                            ax=ax
                        )

                        ax.set_title(
                            f"Box Plot of {selected_box}"
                        )

                        st.pyplot(fig)
                        plt.close(fig)

                    else:
                        st.info("No valid values available.")

                else:
                    st.info("No numerical columns found.")

            # CORRELATION HEATMAP
            with tab4:
                st.subheader("Correlation Between Variables")

                if len(numeric_cols) >= 2:

                    correlation = df[numeric_cols].corr()

                    fig, ax = plt.subplots(
                        figsize=(9, 6)
                    )

                    sns.heatmap(
                        correlation,
                        annot=True,
                        cmap="coolwarm",
                        fmt=".2f",
                        ax=ax
                    )

                    ax.set_title("Correlation Heatmap")

                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                else:
                    st.info(
                        "At least two numerical columns "
                        "are required for correlation analysis."
                    )

        else:
            st.warning(
                "No suitable numerical or categorical "
                "columns found for visualization."
            )

    except Exception as e:
        st.error(f"Error processing dataset: {e}")

else:
    st.info("Please upload a CSV file to begin analysis.")
