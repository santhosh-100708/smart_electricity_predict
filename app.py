import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import plotly.graph_objects as go

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Electricity Consumption Prediction",
    page_icon="⚡",
    layout="wide"
)

# --------------------------------
# FILE PATHS
# --------------------------------

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "01_electricity_consumption.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "best_electricity_model.pkl"
)

INFO_PATH = os.path.join(
    BASE_DIR,
    "models",
    "model_information.pkl"
)

# --------------------------------
# LOAD DATASET
# --------------------------------

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_resource
def load_information():
    return joblib.load(INFO_PATH)

# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title("⚡ Energy Monitor")

st.sidebar.write("Big Bucks Innovation")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Dataset Analysis",
        "Electricity Prediction",
        "Model Information",
        "Model Performance",
        "Download Report"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Smart Electricity Consumption Prediction System"
)

# --------------------------------
# DATA VALIDATION
# --------------------------------

if not os.path.exists(DATA_PATH):
    st.error("Dataset file not found")
    st.stop()

df = load_data()

if "energy_kwh" not in df.columns:
    st.error("Target column energy_kwh not found")
    st.write(df.columns.tolist())
    st.stop()

# --------------------------------
# MODEL LOADING
# --------------------------------

model = None
model_info = None

if os.path.exists(MODEL_PATH):
    try:
        model = load_model()
    except Exception as e:
        st.sidebar.error(f"Model loading error: {e}")

if os.path.exists(INFO_PATH):
    try:
        model_info = load_information()
    except Exception as e:
        st.sidebar.warning(f"Information loading error: {e}")

# --------------------------------
# DASHBOARD
# --------------------------------

if page == "Dashboard":

    st.title("⚡ Smart Energy Dashboard")

    st.caption(
        "Electricity Consumption Monitoring and Prediction"
    )

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        len(df)
    )

    col2.metric(
        "Total Features",
        len(df.columns)
    )

    col3.metric(
        "Average Energy (kWh)",
        f"{df['energy_kwh'].mean():.2f}"
    )

    col4.metric(
        "Maximum Energy (kWh)",
        f"{df['energy_kwh'].max():.2f}"
    )

    st.markdown("---")

    st.subheader("📈 Electricity Consumption Trend")

    count = st.slider(
        "Number of records",
        min_value=10,
        max_value=max(10, min(1000, len(df))),
        value=min(100, len(df)),
        disabled=len(df) < 10
    )

    st.line_chart(
        df["energy_kwh"].head(count)
    )

    st.subheader("📊 Consumption Statistics")

    c1, c2 = st.columns(2)

    c1.metric(
        "Minimum Consumption",
        f"{df['energy_kwh'].min():.2f} kWh"
    )

    c2.metric(
        "Median Consumption",
        f"{df['energy_kwh'].median():.2f} kWh"
    )

    if model is not None:
        st.success("Trained machine learning model loaded")
    else:
        st.warning("Model could not be loaded")

# --------------------------------
# DATASET ANALYSIS
# --------------------------------

elif page == "Dataset Analysis":

    st.title("📊 Dataset Analysis")

    st.subheader("Dataset Preview")

    rows = st.number_input(
        "Number of rows",
        min_value=1,
        max_value=max(1, len(df)),
        value=min(10, len(df))
    )

    st.dataframe(
        df.head(rows),
        use_container_width=True
    )

    st.subheader("Dataset Shape")

    st.write("Rows:", df.shape[0])
    st.write("Columns:", df.shape[1])

    st.subheader("Column Names")

    st.write(df.columns.tolist())

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(include="all"),
        use_container_width=True
    )

    st.subheader("Missing Values")

    missing = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isnull().sum().values
    })

    st.dataframe(
        missing,
        use_container_width=True
    )

    st.subheader("Energy Distribution")

    st.bar_chart(
        df["energy_kwh"]
        .round()
        .value_counts()
        .sort_index()
    )

# --------------------------------
# ELECTRICITY PREDICTION
# --------------------------------

# --------------------------------
# ELECTRICITY PREDICTION
# --------------------------------

elif page == "Electricity Prediction":

    st.title("⚡ Electricity Consumption Prediction")

    st.caption(
        "Predict electricity consumption using "
        "your trained machine learning model"
    )

    st.markdown("---")

    if model is None:

        st.error("Trained model is not available")

    else:

        st.success(
            "Linear Regression Model Loaded Successfully"
        )

        # MODEL PERFORMANCE

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "R² Score",
            "90.11%"
        )

        m2.metric(
            "MAE",
            "0.1012"
        )

        m3.metric(
            "RMSE",
            "0.1271"
        )

        st.markdown("---")

        st.subheader("Enter Electricity Usage Details")

        col1, col2 = st.columns(2)

        with col1:

            temperature = st.number_input(
                "🌡️ Temperature (°C)",
                min_value=-10.0,
                max_value=60.0,
                value=30.0,
                step=0.5
            )

            occupants = st.number_input(
                "👥 Number of Occupants",
                min_value=0,
                max_value=100,
                value=3
            )

            appliances = st.number_input(
                "🔌 Active Appliances",
                min_value=0,
                max_value=100,
                value=5
            )

        with col2:

            selected_date = st.date_input(
                "📅 Select Date"
            )

            hour = st.slider(
                "⏰ Select Hour",
                min_value=0,
                max_value=23,
                value=12
            )

            st.write(
                "Selected Time:",
                f"{hour:02d}:00"
            )

            day_name = selected_date.strftime("%A")

            st.info(
                f"Selected Day: {day_name}"
            )

        st.markdown("---")

        # AUTOMATIC FEATURE ENGINEERING
        # Assumes training used weekday (0–6)
        # and the same sine/cosine periods.

        day = selected_date.weekday()

        is_weekend = int(day >= 5)

        hour_sin = np.sin(
            2 * np.pi * hour / 24
        )

        hour_cos = np.cos(
            2 * np.pi * hour / 24
        )

        day_sin = np.sin(
            2 * np.pi * day / 7
        )

        day_cos = np.cos(
            2 * np.pi * day / 7
        )

        # EXACT TRAINING FEATURES

        input_data = pd.DataFrame({

            "temperature_c": [temperature],

            "occupants": [occupants],

            "appliance_count_active": [appliances],

            "is_weekend": [is_weekend],

            "hour_sin": [hour_sin],

            "hour_cos": [hour_cos],

            "day_sin": [day_sin],

            "day_cos": [day_cos]

        })

        # ENSURE CORRECT FEATURE ORDER

        if hasattr(model, "feature_names_in_"):

            input_data = input_data[
                model.feature_names_in_
            ]

        with st.expander(
            "View Generated Model Features"
        ):

            st.dataframe(
                input_data,
                use_container_width=True
            )

        # PREDICTION BUTTON

        if st.button(
            "⚡ Predict Electricity Consumption",
            type="primary",
            use_container_width=True
        ):

            try:

                prediction = float(
                    model.predict(input_data)[0]
                )

                st.markdown("---")

                st.subheader("Prediction Result")

                if prediction < 0:

                    st.warning(
                        "The model returned a negative value. "
                        "Check whether these inputs match "
                        "the training data."
                    )

                st.metric(
                    "Predicted Electricity Consumption",
                    f"{prediction:.3f} kWh"
                )

                st.success(
                    "Prediction completed successfully!"
                )

                # RESULT SUMMARY

                result = pd.DataFrame({

                    "Parameter": [
                        "Temperature",
                        "Occupants",
                        "Active Appliances",
                        "Date",
                        "Day",
                        "Time",
                        "Predicted Energy"
                    ],

                    "Value": [
                        f"{temperature} °C",
                        occupants,
                        appliances,
                        str(selected_date),
                        day_name,
                        f"{hour:02d}:00",
                        f"{prediction:.3f} kWh"
                    ]

                })

                st.subheader("Prediction Summary")

                st.dataframe(
                    result,
                    use_container_width=True,
                    hide_index=True
                )

                # DOWNLOAD PREDICTION

                st.download_button(

                    label="📥 Download Prediction",

                    data=result.to_csv(
                        index=False
                    ),

                    file_name="electricity_prediction.csv",

                    mime="text/csv",

                    use_container_width=True

                )

            except Exception as e:

                st.error(
                    f"Prediction error: {e}"
                )

# --------------------------------
# MODEL INFORMATION
# --------------------------------

elif page == "Model Information":

    st.title("🤖 Machine Learning Model")

    if model is not None:

        st.success("Model successfully loaded")

        st.subheader("Model Type")

        st.code(str(type(model)))

        st.subheader("Model Configuration")

        st.write(model)

        if hasattr(model, "n_features_in_"):
            st.write(
                "Number of input features:",
                model.n_features_in_
            )

        if hasattr(model, "feature_names_in_"):
            st.write(
                "Feature names:",
                model.feature_names_in_.tolist()
            )

    else:
        st.error("Model not available")

    st.subheader("Saved Model Information")

    if model_info is not None:

        st.write(
            "Information type:",
            type(model_info).__name__
        )

        if isinstance(model_info, dict):

            for key, value in model_info.items():

                st.markdown(f"**{key}**")

                if isinstance(value, pd.DataFrame):
                    st.dataframe(value)

                else:
                    st.write(value)

        else:
            st.write(model_info)

    else:
        st.warning("Model information unavailable")

# --------------------------------
# MODEL PERFORMANCE
# --------------------------------

elif page == "Model Performance":

    st.title("📈 Model Performance Dashboard")

    st.caption(
        "Actual vs Predicted Electricity Consumption"
    )

    st.markdown("---")

    if model is None:

        st.error("Trained model is not available")

    else:

        # REQUIRED FEATURES

        features = [
            "temperature_c",
            "occupants",
            "appliance_count_active",
            "is_weekend",
            "hour_sin",
            "hour_cos",
            "day_sin",
            "day_cos"
        ]
# --------------------------------
# FEATURE ENGINEERING
# --------------------------------
        performance_data = df.copy()
        st.subheader("Data Column Names")
        st.write(performance_data.columns.tolist())
        st.dataframe(performance_data.head())
        performance_data = df.copy()

# ADD THE CODE HERE
        performance_data["timestamp"] = pd.to_datetime(
    performance_data["timestamp"]
)

        performance_data["hour_sin"] = np.sin(
    2 * np.pi * performance_data["hour"] / 24
)

        performance_data["hour_cos"] = np.cos(
    2 * np.pi * performance_data["hour"] / 24
)

        performance_data["day_sin"] = np.sin(
    2 * np.pi * performance_data["day_of_week"] / 7
)

        performance_data["day_cos"] = np.cos(
    2 * np.pi * performance_data["day_of_week"] / 7
)

        performance_data["date"] = performance_data["timestamp"].dt.date

# EXISTING CODE CONTINUES BELOW

        # CHECK REQUIRED COLUMNS

        missing = [
            col for col in features
            if col not in performance_data.columns
        ]

        if missing:

            st.error(
                "Required model features are missing "
                "from the dataset."
            )

            st.write(missing)

        else:

            # PREPARE DATA

            performance_df = performance_data[
                features + ["energy_kwh"]
            ].dropna().copy()

            if performance_df.empty:

                st.error("No valid records available.")

            else:

                # PREDICTION

                performance_df["Predicted"] = model.predict(
                    performance_df[features]
                )

                performance_df["Actual"] = (
                    performance_df["energy_kwh"]
                )

                performance_df["Error"] = (
                    performance_df["Actual"]
                    - performance_df["Predicted"]
                )

                # MODEL METRICS

                from sklearn.metrics import (
                    mean_absolute_error,
                    mean_squared_error,
                    r2_score
                )

                actual = performance_df["Actual"]

                predicted = performance_df["Predicted"]

                mae = mean_absolute_error(
                    actual, predicted
                )

                rmse = np.sqrt(
                    mean_squared_error(actual, predicted)
                )

                r2 = r2_score(actual, predicted)

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "R² Score",
                    f"{r2:.4f}"
                )

                col2.metric(
                    "MAE",
                    f"{mae:.4f} kWh"
                )

                col3.metric(
                    "RMSE",
                    f"{rmse:.4f} kWh"
                )

                st.info(
                    "These metrics are calculated on the "
                    "loaded dataset. They may differ from "
                    "your original held-out testing results."
                )

                st.markdown("---")

                # SELECT NUMBER OF RECORDS

                total = len(performance_df)

                if total > 1:

                    count = st.slider(
                        "Select number of records",
                        min_value=1,
                        max_value=total,
                        value=min(100, total),
                        key="performance_count"
                    )

                else:

                    count = 1

                plot_df = performance_df.head(
                    count
                ).reset_index(drop=True)

                # ACTUAL VS PREDICTED GRAPH

                st.subheader(
                    "📊 Actual vs Predicted Consumption"
                )

                fig = go.Figure()

                fig.add_trace(

                    go.Scatter(
                        x=plot_df.index + 1,
                        y=plot_df["Actual"],
                        mode="lines",
                        name="Actual Energy",
                        line=dict(
                            color="#2563EB",
                            width=3
                        )
                    )

                )

                fig.add_trace(

                    go.Scatter(
                        x=plot_df.index + 1,
                        y=plot_df["Predicted"],
                        mode="lines",
                        name="Predicted Energy",
                        line=dict(
                            color="#16A34A",
                            width=3,
                            dash="dash"
                        )
                    )

                )

                fig.update_layout(

                    title="Actual vs Predicted Electricity Consumption",

                    xaxis_title="Record Number",

                    yaxis_title="Energy Consumption (kWh)",

                    hovermode="x unified",

                    template="plotly_white",

                    height=500

                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                # PREDICTION ERROR GRAPH

                st.subheader(
                    "📉 Prediction Error"
                )

                error_fig = go.Figure()

                error_fig.add_trace(

                    go.Bar(
                        x=plot_df.index + 1,
                        y=plot_df["Error"],
                        name="Prediction Error",
                        marker_color="#F97316"
                    )

                )

                error_fig.update_layout(

                    title="Difference Between Actual and Predicted",

                    xaxis_title="Record Number",

                    yaxis_title="Error (kWh)",

                    template="plotly_white",

                    height=400

                )

                st.plotly_chart(
                    error_fig,
                    use_container_width=True
                )

                # PREDICTION TABLE

                st.subheader(
                    "📋 Prediction Results"
                )

                st.dataframe(

                    plot_df[
                        [
                            "Actual",
                            "Predicted",
                            "Error"
                        ]
                    ].round(4),

                    use_container_width=True

                )

                # DOWNLOAD RESULTS

                st.download_button(

                    label="📥 Download Actual vs Predicted Results",

                    data=performance_df.to_csv(
                        index=False
                    ),

                    file_name="actual_vs_predicted.csv",

                    mime="text/csv",

                    use_container_width=True

                ) 

# --------------------------------
# DOWNLOAD REPORT
# --------------------------------

elif page == "Download Report":

    st.title("📥 Download Electricity Report")

    st.subheader("Dataset Summary")

    summary = pd.DataFrame({
        "Metric": [
            "Total Records",
            "Total Features",
            "Average Energy",
            "Minimum Energy",
            "Maximum Energy",
            "Median Energy"
        ],
        "Value": [
            len(df),
            len(df.columns),
            df["energy_kwh"].mean(),
            df["energy_kwh"].min(),
            df["energy_kwh"].max(),
            df["energy_kwh"].median()
        ]
    })

    st.dataframe(
        summary,
        use_container_width=True
    )

    st.download_button(
        "Download Summary Report",
        data=summary.to_csv(index=False),
        file_name="energy_summary.csv",
        mime="text/csv"
    )

    st.download_button(
        "Download Electricity Dataset",
        data=df.to_csv(index=False),
        file_name="electricity_report.csv",
        mime="text/csv"
    )

# --------------------------------
# FOOTER
# --------------------------------

st.markdown("---")

st.caption(
    "Smart Electricity Consumption Prediction | "
    "Big Bucks Innovation"
)