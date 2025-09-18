#streamlit run Emp_Att.py
import streamlit as st
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import plotly.figure_factory as ff
import joblib
from imblearn.pipeline import Pipeline as IMBPipeline
#-------------------------------------------------------------------------
# Load Data
sheet_id="1wLXAt2bZEGKIeE_mvg1zYUSAfQCjkrDOREjLKxL55ZE"
sheet_name="Sheet1"
url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&sheet={sheet_name}"
df=pd.read_csv(url)
#-------------------------------------------------------------------------
st.set_page_config(page_title="Employee_Attrition_Prediction",page_icon="👩🏻‍💼", layout="wide")

#sidebar
def show_tab(tab_name):
    st.session_state["active_tab"] = tab_name
if "active_tab" not in st.session_state:
    st.session_state["active_tab"] = "Home"

# Custom CSS for equal-size buttons + text color
st.markdown("""
    <style>
    /* Center buttons inside sidebar */
    .stSidebar .element-container {
        display: flex;
        justify-content: center;
    }

    /* Style buttons */
    div.stButton > button {
        width: 170px;            /* Equal width */
        height: 50px;            /* Equal height */
        font-size: 24px;           /* Font size */
        color: white !important; /* Text color */
        background-color: #9e0255; /* Background color */
        border-radius: 8px;      /* Rounded corners */
        font-weight: bold;
        margin: 2px 0;          /* Space between buttons */
    }
    div.stButton > button:hover {
        background-color: #d13488; /* Hover effect */
        color: #fff !important;
    }

    /* Add top margin to push buttons down */
    .stSidebar .stButton:first-child {
        margin-top: 50px;
    }
    </style>
""", unsafe_allow_html=True)

# Sidebar buttons
with st.sidebar:
    st.button("🏠 Home", on_click=show_tab, args=("Home",))
    st.button("📊 Dashboard", on_click=show_tab, args=("Dashboard",))
    st.button("🔍 Prediction", on_click=show_tab, args=("Prediction",))

# Lock sidebar width using CSS
st.markdown("""
    <style>
    /* Fix the sidebar width */
    section[data-testid="stSidebar"] {
        width: 200px !important;
        min-width: 200px !important;
        max-width: 200px !important;
        /*background-color: #e6f2ff;*/
        background: linear-gradient(#ed98c5,#ed98c5,#db6ea8, #d13488, #9e0255); /* Blue gradient */
        color: white; /* Text color */
    }
            
    /* Ensure all text inside sidebar inherits the color */
    section[data-testid="stSidebar"] * {
        color: white !important;
    }
    /* Fix the main content position accordingly */
    section.main {
        margin-left: 200px;
    }
  
    </style>
""", unsafe_allow_html=True)




# Sticky title with space for the sidebar

st.markdown("""
    <style>
    /* Fixed header below top navbar & beside sidebar */
    .fixed-title {
        position: fixed;
        top: 3.5rem;  /* Adjusted for Streamlit's top nav (approx 56px) */
        left: 12.5rem;  /* Sidebar width */
        width: calc(100% - 14rem);
        z-index: 9999;
        background-color: #9c025a;
        color: white;
        text-align: center;
        padding: 10px 0;
        font-size: 24px;
        font-weight: bold;
        border-bottom: 2px solid #52022f;
    }

    /* Push content below fixed header */
    .spacer {
        height: 5px;
    }
    </style>

    <div class="fixed-title">
        👩🏻‍🔧 EMPLOYEE ATTRITION PREDICTION
    </div>
    <div class="spacer"></div>
""", unsafe_allow_html=True)

#---------------------------------------------------------------------------------------------
#Styled Header
def styled_header(text, icon="📊"):
    st.markdown(f"""
        <style>
        .styled-h3 {{
            background-color: #9c025a !important;
            color: white !important;
            border: 2px solid #52022f;
            padding: 4px 10px !important;
            border-radius: 5px;
            text-align: left;
            font-size: 18px !important;
            font-weight: 600 !important;
            margin-bottom: 10px !important;
            line-height: 1.2 !important;
            width: fit-content;
            margin-left: auto;
            margin-right: auto;
        }}
        </style>

        <h3 class="styled-h3">{icon} {text}</h3>
    """, unsafe_allow_html=True)
#-------------------------------------------------------------------------------------------
def styled_title(text, color="#d13488", size="24px", align="center"):
    st.markdown(
        f"""
        <h2 style='text-align: {align}; 
                   color: {color}; 
                   font-size: {size}; 
                   font-weight: bold;
                   text-shadow: 1px 1px 2px #fff;'>
            {text}
        </h2>
        """,
        unsafe_allow_html=True
    )

#---------------------------------------------------------------------------------------------
# Show selected tab content
if st.session_state["active_tab"] == "Home":
    st.markdown("""
        <h1 style='text-align: center; color: #9e0255; font-family: "Arial", sans-serif;'>
            Welcome
        </h1>
    """, unsafe_allow_html=True)

    # Centered, colored quote with padding
    st.markdown("""
        <p style='text-align: center; color: #ffffff; font-size: 20px; font-style: italic; 
                  margin-top: 5px; margin-bottom: 30px;'>
            "Coming together is a beginning, keeping together is progress, working together is success"
        </p>
    """, unsafe_allow_html=True)
    st.image(
        "C:/DS_Programs/Project3_Emp_Attrition/img1.jpg",  # replace with your image path or URL
         use_container_width=True
    )
    #--------------------------------------------------------------------------------------------------
elif st.session_state["active_tab"] == "Dashboard":
    st.markdown("""
        <h1 style='text-align: center; color: #9e0255; font-family: "Arial", sans-serif;'>
            Dashboard
        </h1>
    """, unsafe_allow_html=True)
    styled_header("Employee Log Overview", icon="👩🏻‍💻")
    st.dataframe(df, use_container_width=True)
    #**************************************************************
    styled_header("Employee Attrition Analysis", icon="📊")
    col1,col2 = st.columns(2)

    with col1:
        styled_title("Attrition Distribution")
        fig = px.histogram(df, x="Attrition", color="Attrition", barmode="group",
                        text_auto=True)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        styled_title("Correlation Heatmap")
        selected_cols = ["Age", "TotalWorkingYears", "YearsAtCompany", "MonthlyIncome"]
        corr = df[selected_cols].corr()

        # Plotly heatmap
        fig = px.imshow(corr,
                        text_auto=True,
                        color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1,
                        )

        st.plotly_chart(fig, use_container_width=True)
    

    col3,col4 = st.columns(2)

    with col3:
        styled_title("Distributions of Key Numeric Features")
        num_features = ["Age", "TotalWorkingYears", "YearsAtCompany", "MonthlyIncome"]

        for col in num_features:
            fig = px.histogram(
                df, 
                x=col, 
                color="Attrition", 
                marginal="box",   # adds small boxplot on top
                opacity=0.7, 
                nbins=30,
                barmode="overlay",
                color_discrete_map={"Yes": "#EF553B", "No": "#00CC96"},
                title=f"Distribution of {col} by Attrition"
            )
            st.plotly_chart(fig, use_container_width=True)



        

    with col4:
            styled_title("Attrition by Categorical Features")
            cat_features = ["BusinessTravel", "JobRole", "OverTime"]

            for col in cat_features:
                attrition_rate = (
                    df.groupby(col)["Attrition"]
                    .apply(lambda x: (x=="Yes").mean())
                    .reset_index(name="AttritionRate")
                )
                
                fig = px.bar(
                    attrition_rate, 
                    x=col, 
                    y="AttritionRate", 
                    color="AttritionRate",
                    color_continuous_scale="Tealrose",
                    title=f"Attrition Rate by {col}"
                )
                fig.update_yaxes(title="% Attrition")
                st.plotly_chart(fig, use_container_width=True)

#**********************************************************************************
elif st.session_state["active_tab"] == "Prediction":
    
    # Load trained model (replace with your path)
    model = joblib.load("C:/DS_Programs/Project3_Emp_Attrition/Emp_Att_model.pkl")  
    st.markdown("""
    <style>
    /* Active slider line (progress bar) */
    .stSlider [data-baseweb="slider"] > div > div > div[role="slider"]:before {
        background-color: #d13488 !important;  /* Blue active line */
    }

    /* Slider thumb (circle) */
    .stSlider [role="slider"] {
        background-color: #d13488 !important;
        border: 2px solid white !important;
    }
    </style>
    """, unsafe_allow_html=True)
    
    styled_title("Enter Employee Details")

    # Numeric features
    DistanceFromHome = st.number_input("↔️ Distance From Home", min_value=0, max_value=50, value=5)
    TotalWorkingYears = st.number_input("📅 Total Working Years", min_value=0, max_value=40, value=10)
    YearsAtCompany = st.number_input("📅 Years at Company", min_value=0, max_value=40, value=5)

    # Discrete numeric features
    EnvironmentSatisfaction = st.selectbox("👐 Environment Satisfaction", [1, 2, 3, 4])
    JobLevel = st.selectbox("🔢Job Level", [1, 2, 3, 4, 5])
    JobInvolvement = st.selectbox("🔢Job Involvement", [1, 2, 3, 4])
    JobSatisfaction = st.slider("👐Job Satisfaction", 0, 10, 3)
    TrainingTimesLastYear = st.slider("🔢Training Times Last Year", 0, 10, 3)
    WorkLifeBalance = st.selectbox("🔢Work Life Balance", [1, 2, 3, 4])

    # Categorical features
    BusinessTravel = st.selectbox("✈️ Business Travel", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])
    JobRole = st.selectbox("🦸 Job Role", df["JobRole"].unique())  # use categories from dataset
    OverTime = st.selectbox("👨🏻‍💻 OverTime", ["Yes", "No"])

    # ----------------------------
    # Collect into DataFrame
    # ----------------------------
    input_data = pd.DataFrame({
        "DistanceFromHome": [DistanceFromHome],
        "TotalWorkingYears": [TotalWorkingYears],
        "YearsAtCompany": [YearsAtCompany],
        "EnvironmentSatisfaction": [EnvironmentSatisfaction],
        "JobLevel": [JobLevel],
        "JobInvolvement": [JobInvolvement],
        "JobSatisfaction": [JobSatisfaction],
        "TrainingTimesLastYear": [TrainingTimesLastYear],
        "WorkLifeBalance": [WorkLifeBalance],
        "BusinessTravel": [BusinessTravel],
        "JobRole": [JobRole],
        "OverTime": [OverTime]
    })

    # ----------------------------
    # Prediction Button
    # ----------------------------
    if st.button("Predict Attrition"):
        prediction = model.predict(input_data)[0]
        prob = model.predict_proba(input_data)[0][1]

        if prediction == 1:
            st.error(f"⚠️ This employee is likely to leave. (Attrition Probability: {prob:.2f})")
        else:
            st.success(f"✅ This employee is likely to stay. (Attrition Probability: {prob:.2f})")
