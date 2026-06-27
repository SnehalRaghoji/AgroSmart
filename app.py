# # =========================================
# # AgroSmart Crop Recommendation System
# # Streamlit App
# # =========================================

# # Import Libraries
# import streamlit as st
# import numpy as np
# import pandas as pd
# import joblib
# import matplotlib.pyplot as plt

# # =========================================
# # Page Configuration
# # =========================================

# st.set_page_config(
#     page_title="AgroSmart",
#     page_icon="🌱",
#     layout="centered"
# )

# # =========================================
# # Load Model
# # =========================================

# model = joblib.load('crop_model.joblib')
# label_encoder = joblib.load('label_encoder.joblib')

# # =========================================
# # Title
# # =========================================

# st.title("🌱 AgroSmart Crop Recommendation System")

# st.write("""
# This application predicts the most suitable crop 
# based on soil nutrients and weather conditions.
# """)

# # =========================================
# # Sidebar
# # =========================================

# st.sidebar.header("About Project")

# st.sidebar.write("""
# Machine Learning Models Used:

# ✅ Decision Tree  
# ✅ Random Forest  
# ✅ XGBoost

# This project helps farmers choose the best crop 
# for cultivation.
# """)

# # =========================================
# # User Inputs
# # =========================================

# st.header("Enter Soil and Weather Details")

# col1, col2 = st.columns(2)

# with col1:

#     N = st.number_input(
#         "Nitrogen (N)",
#         min_value=0,
#         max_value=150,
#         value=90
#     )

#     P = st.number_input(
#         "Phosphorus (P)",
#         min_value=0,
#         max_value=150,
#         value=42
#     )

#     K = st.number_input(
#         "Potassium (K)",
#         min_value=0,
#         max_value=210,
#         value=43
#     )

#     temperature = st.number_input(
#         "Temperature (°C)",
#         min_value=0.0,
#         max_value=50.0,
#         value=20.5
#     )

# with col2:

#     humidity = st.number_input(
#         "Humidity (%)",
#         min_value=0.0,
#         max_value=100.0,
#         value=82.0
#     )

#     ph = st.number_input(
#         "pH Value",
#         min_value=0.0,
#         max_value=14.0,
#         value=6.5
#     )

#     rainfall = st.number_input(
#         "Rainfall (mm)",
#         min_value=0.0,
#         max_value=500.0,
#         value=202.0
#     )

# # =========================================
# # Prediction Button
# # =========================================

# if st.button("Predict Crop"):

#     # Input Data
#     input_data = np.array([[
#         N,
#         P,
#         K,
#         temperature,
#         humidity,
#         ph,
#         rainfall
#     ]])

#     # Prediction
#     prediction = model.predict(input_data)

#     # Decode Label
#     crop = label_encoder.inverse_transform(prediction)

#     # =====================================
#     # Display Result
#     # =====================================

#     st.success(f"🌾 Recommended Crop: {crop[0]}")

#     # =====================================
#     # Probability Prediction
#     # =====================================

#     if hasattr(model, "predict_proba"):

#         probability = model.predict_proba(input_data)[0]

#         crop_names = label_encoder.classes_

#         prob_df = pd.DataFrame({
#             "Crop": crop_names,
#             "Probability": probability
#         })

#         prob_df = prob_df.sort_values(
#             by="Probability",
#             ascending=False
#         )

#         st.subheader("Crop Prediction Probability")

#         st.bar_chart(
#             prob_df.set_index("Crop")
#         )

#     # =====================================
#     # Fertilizer Suggestion
#     # =====================================

#     st.subheader("🌱 Fertilizer Suggestion")

#     fertilizer = []

#     if N < 50:
#         fertilizer.append("Add Nitrogen-rich fertilizer (Urea)")

#     if P < 40:
#         fertilizer.append("Add Phosphorus fertilizer (DAP)")

#     if K < 40:
#         fertilizer.append("Add Potassium fertilizer (MOP/Potash)")

#     if len(fertilizer) == 0:
#         st.success("Soil nutrients are in good condition ✅")

#     else:
#         for f in fertilizer:
#             st.warning(f)

# # =========================================
# # Footer
# # =========================================

# st.markdown("---")

# st.markdown(
#     "Developed using Machine Learning & Streamlit 🌱"
# )






# =========================================
# AgroSmart Crop Recommendation System
# Complete Updated Streamlit Application
# =========================================

# Import Libraries
import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# =========================================
# Page Configuration
# =========================================

st.set_page_config(
    page_title="AgroSmart",
    page_icon="🌱",
    layout="wide"
)

# =========================================
# FARM BACKGROUND IMAGE
# =========================================

page_bg = """
<style>

/* Main Background */

[data-testid="stAppViewContainer"]{
background-image: url("https://images.unsplash.com/photo-1500382017468-9049fed747ef");
background-size: cover;
background-position: center;
background-repeat: no-repeat;
background-attachment: fixed;
}

/* Transparent Header */

[data-testid="stHeader"]{
background: rgba(0,0,0,0);
}

/* Sidebar Background */

[data-testid="stSidebar"]{
background: rgba(0,100,0,0.85);
}

/* Text Color */

h1,h2,h3,h4,h5,h6,p,label,div{
color: white !important;
}

/* Input Box Styling */

.stNumberInput input{
background-color: rgba(255,255,255,0.9);
color: black;
border-radius: 8px;
}

/* Button Styling */

.stButton>button{
background-color: #228B22;
color: white;
font-size: 18px;
font-weight: bold;
border-radius: 10px;
height: 3em;
width: 100%;
border: none;
}

/* Metric Card */

[data-testid="metric-container"]{
background-color: rgba(255,255,255,0.15);
padding: 15px;
border-radius: 12px;
}

/* Dataframe Background */

[data-testid="stDataFrame"]{
background-color: rgba(255,255,255,0.85);
}

</style>
"""

st.markdown(page_bg, unsafe_allow_html=True)

# =========================================
# Load Model
# =========================================

model = joblib.load('crop_model.joblib')
label_encoder = joblib.load('label_encoder.joblib')

# =========================================
# Sidebar Navigation
# =========================================

st.sidebar.title("🌱 AgroSmart")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Prediction",
        "Prediction Result",
        "Prediction Graph",
        "Dashboard",
        "About Project"
    ]
)

# =========================================
# HOME PAGE
# =========================================

if page == "Home":

    st.title("🌾 AgroSmart - Crop Recommendation System")

    st.write("""
    ## Welcome to AgroSmart

    AgroSmart is a Machine Learning based Crop Recommendation System.

    This application predicts the most suitable crop
    using soil nutrients and weather conditions.

    ### Features

    ✅ Crop Prediction  
    ✅ Fertilizer Recommendation  
    ✅ Prediction Graph  
    ✅ Dashboard Analytics  
    ✅ Soil Analysis  

    ### Machine Learning Models Used

    - Decision Tree
    - Random Forest
    - XGBoost
    """)

# =========================================
# PREDICTION PAGE
# =========================================

elif page == "Prediction":

    st.title("🌱 Crop Prediction")

    st.header("Enter Soil and Weather Details")

    col1, col2 = st.columns(2)

    with col1:

        N = st.number_input(
            "Nitrogen (N)",
            min_value=0,
            max_value=150,
            value=90
        )

        P = st.number_input(
            "Phosphorus (P)",
            min_value=0,
            max_value=150,
            value=42
        )

        K = st.number_input(
            "Potassium (K)",
            min_value=0,
            max_value=210,
            value=43
        )

        temperature = st.number_input(
            "Temperature (°C)",
            min_value=0.0,
            max_value=50.0,
            value=20.5
        )

    with col2:

        humidity = st.number_input(
            "Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=82.0
        )

        ph = st.number_input(
            "pH Value",
            min_value=0.0,
            max_value=14.0,
            value=6.5
        )

        rainfall = st.number_input(
            "Rainfall (mm)",
            min_value=0.0,
            max_value=500.0,
            value=202.0
        )

    # =====================================
    # Prediction Button
    # =====================================

    if st.button("Predict Crop"):

        input_data = np.array([[
            N,
            P,
            K,
            temperature,
            humidity,
            ph,
            rainfall
        ]])

        prediction = model.predict(input_data)

        crop = label_encoder.inverse_transform(prediction)

        st.success(f"🌾 Recommended Crop : {crop[0]}")

        # Store Values
        st.session_state["input_data"] = input_data
        st.session_state["crop"] = crop[0]

# =========================================
# PREDICTION RESULT PAGE
# =========================================

elif page == "Prediction Result":

    st.title("🌾 Prediction Result Page")

    if "input_data" not in st.session_state:

        st.warning("Please predict a crop first.")

    else:

        input_data = st.session_state["input_data"]

        crop = st.session_state["crop"]

        N, P, K, temperature, humidity, ph, rainfall = input_data[0]

        st.success(f"🌱 Recommended Crop : {crop}")

        # =====================================
        # Display Input Values
        # =====================================

        result_df = pd.DataFrame({

            "Feature": [

                "Nitrogen",
                "Phosphorus",
                "Potassium",
                "Temperature",
                "Humidity",
                "pH",
                "Rainfall"

            ],

            "Values": [

                N,
                P,
                K,
                temperature,
                humidity,
                ph,
                rainfall

            ]
        })

        st.subheader("📋 Soil & Weather Details")

        st.dataframe(result_df)

        # =====================================
        # Soil Analysis
        # =====================================

        st.subheader("🧪 Soil Analysis")

        if ph < 5.5:
            st.warning("Soil is acidic")

        elif ph > 7.5:
            st.warning("Soil is alkaline")

        else:
            st.success("Soil pH is suitable ✅")

        # =====================================
        # Fertilizer Suggestion
        # =====================================

        st.subheader("🌿 Fertilizer Recommendation")

        if N < 50:
            st.warning("Use Nitrogen Fertilizer (Urea)")

        if P < 40:
            st.warning("Use Phosphorus Fertilizer (DAP)")

        if K < 40:
            st.warning("Use Potassium Fertilizer")

        if N >= 50 and P >= 40 and K >= 40:
            st.success("Nutrient levels are balanced ✅")

# =========================================
# GRAPH PAGE
# =========================================

elif page == "Prediction Graph":

    st.title("📊 Crop Prediction Probability Graph")

    st.write("""
    This graph shows probability of predicted crops
    based on soil and weather conditions.
    """)

    if "input_data" not in st.session_state:

        st.warning("Please predict a crop first.")

    else:

        input_data = st.session_state["input_data"]

        probability = model.predict_proba(input_data)[0]

        crop_names = label_encoder.classes_

        prob_df = pd.DataFrame({
            'Crop': crop_names,
            'Probability': probability
        })

        prob_df = prob_df.sort_values(
            by='Probability',
            ascending=False
        )

        # =====================================
        # SINGLE GRAPH ONLY
        # =====================================

        st.subheader("🌾 Top Crop Prediction Probability")

        fig, ax = plt.subplots(figsize=(12,6))

        fig.patch.set_alpha(0)
        ax.set_facecolor("none")

        sns.barplot(
            x='Crop',
            y='Probability',
            data=prob_df.head(10),
            ax=ax
        )

        plt.xticks(rotation=45)

        plt.title(
            "Top 10 Predicted Crops",
            color='white',
            fontsize=16
        )

        plt.xlabel(
            "Crop Names",
            color='white'
        )

        plt.ylabel(
            "Prediction Probability",
            color='white'
        )

        ax.tick_params(colors='white')

        st.pyplot(fig)

# =========================================
# DASHBOARD PAGE
# =========================================

elif page == "Dashboard":

    import plotly.express as px
    import plotly.graph_objects as go

    st.title("📈 AgroSmart Dashboard")

    st.write("""
    Dashboard Overview of Crop Recommendation System
    """)

    # =====================================
    # METRICS
    # =====================================

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Models Used",
        "3"
    )

    col2.metric(
        "Features",
        "7"
    )

    col3.metric(
        "Accuracy",
        "99%"
    )

    col4.metric(
        "Crop Classes",
        "22"
    )

    st.markdown("---")

    # =====================================
    # SOIL NUTRIENT ANALYSIS
    # =====================================

    st.subheader("🌱 Soil Nutrient Analysis")

    nutrient_df = pd.DataFrame({
        'Nutrient': [
            'Nitrogen',
            'Phosphorus',
            'Potassium'
        ],
        'Values': [
            90,
            42,
            43
        ]
    })

    fig1 = px.bar(
        nutrient_df,
        x='Nutrient',
        y='Values',
        text='Values',
        title='Soil Nutrient Levels'
    )

    fig1.update_traces(
        textposition='outside',
        textfont=dict(
            color='white',
            size=14
        ),
        hovertemplate=
        '<b>%{x}</b><br>Value: %{y}<extra></extra>'
    )

    fig1.update_layout(

        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',

        font_color='white',

        title_font=dict(
            color='white',
            size=22
        ),

        xaxis=dict(
            title='Nutrients',
            title_font=dict(
                color='white',
                size=18
            ),
            tickfont=dict(
                color='white',
                size=14
            ),
            showgrid=False
        ),

        yaxis=dict(
            title='Values',
            title_font=dict(
                color='white',
                size=18
            ),
            tickfont=dict(
                color='white',
                size=14
            ),
            showgrid=False
        )
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )

    # =====================================
    # RAINFALL ANALYSIS
    # =====================================

    st.subheader("🌧 Rainfall Analysis")

    rainfall_df = pd.DataFrame({
        'Month': [
            'Jan', 'Feb',
            'Mar', 'Apr',
            'May', 'Jun'
        ],
        'Rainfall': [
            50, 60,
            70, 90,
            120, 200
        ]
    })

    fig2 = px.line(
        rainfall_df,
        x='Month',
        y='Rainfall',
        markers=True,
        title='Monthly Rainfall Analysis'
    )

    fig2.update_traces(
        hovertemplate=
        '<b>%{x}</b><br>Rainfall: %{y} mm<extra></extra>'
    )

    fig2.update_layout(

        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',

        font_color='white',

        title_font=dict(
            color='white',
            size=22
        ),

        xaxis=dict(
            title='Months',
            title_font=dict(
                color='white',
                size=18
            ),
            tickfont=dict(
                color='white',
                size=14
            ),
            showgrid=False
        ),

        yaxis=dict(
            title='Rainfall (mm)',
            title_font=dict(
                color='white',
                size=18
            ),
            tickfont=dict(
                color='white',
                size=14
            ),
            showgrid=False
        )
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    # =====================================
    # TEMPERATURE ANALYSIS
    # =====================================

    st.subheader("🌡 Temperature Analysis")

    temp_df = pd.DataFrame({
        'Season': [
            'Winter',
            'Summer',
            'Monsoon'
        ],
        'Temperature': [
            18,
            35,
            25
        ]
    })

    fig3 = px.line(
        temp_df,
        x='Season',
        y='Temperature',
        markers=True,
        title='Seasonal Temperature Analysis'
    )

    fig3.update_traces(
        hovertemplate=
        '<b>%{x}</b><br>Temperature: %{y} °C<extra></extra>'
    )

    fig3.update_layout(

        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',

        font_color='white',

        title_font=dict(
            color='white',
            size=22
        ),

        xaxis=dict(
            title='Season',
            title_font=dict(
                color='white',
                size=18
            ),
            tickfont=dict(
                color='white',
                size=14
            ),
            showgrid=False
        ),

        yaxis=dict(
            title='Temperature (°C)',
            title_font=dict(
                color='white',
                size=18
            ),
            tickfont=dict(
                color='white',
                size=14
            ),
            showgrid=False
        )
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    # =====================================
    # SOIL pH ANALYSIS
    # =====================================

    st.subheader("🧪 Soil pH Analysis")

    ph_df = pd.DataFrame({
        'Soil Type': [
            'Clay',
            'Sandy',
            'Loamy',
            'Black Soil'
        ],
        'pH Value': [
            6.5,
            5.8,
            7.0,
            6.8
        ]
    })

    fig4 = px.pie(
        ph_df,
        names='Soil Type',
        values='pH Value',
        title='Soil pH Distribution'
    )

    fig4.update_traces(
        textfont=dict(
            color='white',
            size=14
        ),
        hovertemplate=
        '<b>%{label}</b><br>pH: %{value}<extra></extra>'
    )

    fig4.update_layout(

        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',

        font=dict(
            color='white',
            size=16
        ),

        title_font=dict(
            color='white',
            size=22
        )
    )

    st.plotly_chart(
        fig4,
        use_container_width=True
    )

    # =====================================
    # CROP PRODUCTION ANALYSIS
    # =====================================

    st.subheader("🌾 Crop Production Analysis")

    crop_df = pd.DataFrame({
        'Crop': [
            'Rice',
            'Wheat',
            'Maize',
            'Cotton',
            'Sugarcane'
        ],
        'Production': [
            90,
            75,
            60,
            50,
            95
        ]
    })

    fig5 = px.bar(
        crop_df,
        x='Crop',
        y='Production',
        text='Production',
        title='Crop Production Levels'
    )

    fig5.update_traces(
        textposition='outside',
        textfont=dict(
            color='white',
            size=14
        ),
        hovertemplate=
        '<b>%{x}</b><br>Production: %{y}<extra></extra>'
    )

    fig5.update_layout(

        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',

        font_color='white',

        title_font=dict(
            color='white',
            size=22
        ),

        xaxis=dict(
            title='Crop Names',
            title_font=dict(
                color='white',
                size=18
            ),
            tickfont=dict(
                color='white',
                size=14
            ),
            showgrid=False
        ),

        yaxis=dict(
            title='Production Level',
            title_font=dict(
                color='white',
                size=18
            ),
            tickfont=dict(
                color='white',
                size=14
            ),
            showgrid=False
        )
    )

    st.plotly_chart(
        fig5,
        use_container_width=True
    )

# =========================================
# ABOUT PAGE
# =========================================

elif page == "About Project":

    st.title("📘 About Project")

    st.write("""
    ## AgroSmart Crop Recommendation System

    AgroSmart is an end-to-end Machine Learning project.

    ### Objective

    Predict the best crop using:

    - Nitrogen
    - Phosphorus
    - Potassium
    - Temperature
    - Humidity
    - pH
    - Rainfall

    ### Algorithms Used

    ✅ Decision Tree  
    ✅ Random Forest  
    ✅ XGBoost

    ### Technologies Used

    - Python
    - Pandas
    - NumPy
    - Seaborn
    - Scikit-Learn
    - Streamlit

    ### Project Workflow

    - Data Collection
    - Data Cleaning
    - EDA
    - Model Building
    - Evaluation
    - Deployment
    """)

# =========================================
# Footer
# =========================================

st.markdown("---")

st.markdown(
    "<center><h4>🌱 AgroSmart | Machine Learning Project</h4></center>",
    unsafe_allow_html=True
)