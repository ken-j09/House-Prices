import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(
    page_title="EcoHome Analytics",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    
    section[data-testid="stSidebar"] {
        background-color: #1a1c24;
    }

    div[data-testid="stMetric"] {
        background-color: #262730;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #34d399; 
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    
    label[data-testid="stMetricLabel"] {
        color: #a7f3d0 !important; 
        font-weight: bold;
    }
    
    div[data-testid="stMetricValue"] {
        color: #ffffff !important;
    }

    .stButton>button {
        background-color: #10b981;
        color: white;
        border-radius: 8px;
        border: none;
        height: 3em;
        width: 100%;
        font-weight: bold;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #34d399; 
        color: black;
    }
    
    .stNumberInput > label, .stSelectbox > label, .stSlider > label, .stMultiSelect > label {
        color: #FAFAFA !important;
    }
    
    .streamlit-expanderHeader {
        background-color: #262730;
        color: white;
    }

    h1, h2, h3 {
        color: #34d399 !important; 
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    try:
        df = pd.read_csv('Housing.csv')
        
        column_map = {
            'price': 'Price',
            'sqft_living': 'SquareFeet',
            'bedrooms': 'Bedrooms',
            'bathrooms': 'Bathrooms',
            'yr_built': 'YearBuilt',
            'zipcode': 'Neighborhood' 
        }
        df.rename(columns=column_map, inplace=True)
        
        if 'Neighborhood' in df.columns:
            df['Neighborhood'] = df['Neighborhood'].astype(str)
            
        return df
    except FileNotFoundError:
        st.error("Data file not found.")
        return None

df = load_data()

if df is not None:
    with st.sidebar:
        st.title("EcoHome")
        st.markdown("### Market Dashboard")
        st.write("---")
        
        st.subheader("Filters")
        neighborhoods = sorted(df['Neighborhood'].unique())
        selected_neighborhoods = st.multiselect(
            "📍 Neighborhood (Zip)", neighborhoods, default=neighborhoods[:5]
        )
        
        min_year = int(df['YearBuilt'].min())
        max_year = int(df['YearBuilt'].max())
        selected_years = st.slider(
            "📅 Year Built", min_year, max_year, (min_year, max_year)
        )
        
        st.write("---")
        st.caption("KEYJ")

    if not selected_neighborhoods:
        filtered_df = df
    else:
        filtered_df = df[
            (df['Neighborhood'].isin(selected_neighborhoods)) & 
            (df['YearBuilt'] >= selected_years[0]) & 
            (df['YearBuilt'] <= selected_years[1])
        ]

    
    st.title("Real Estate Market Overview")
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Listings", f"{len(filtered_df):,}")
    c2.metric("Avg. Price", f"${filtered_df['Price'].mean():,.0f}")
    c3.metric("Avg. Size", f"{filtered_df['SquareFeet'].mean():,.0f} sqft")
    c4.metric("Avg. Age", f"{int(2023 - filtered_df['YearBuilt'].mean())} yrs")

    st.markdown("###") 

    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        fig_hist = px.histogram(
            filtered_df, 
            x="Price", 
            nbins=30, 
            title="Price Distribution",
            color_discrete_sequence=['#34d399'], 
            template="plotly_dark" 
        )
        fig_hist.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_chart2:
        fig_scatter = px.scatter(
            filtered_df, 
            x="SquareFeet", 
            y="Price", 
            color="Price",
            title="Size vs. Price",
            color_continuous_scale="Greens", 
            template="plotly_dark" 
        )
        fig_scatter.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_scatter, use_container_width=True)

    with st.expander("View Raw Data"):
        st.dataframe(filtered_df.head(100), use_container_width=True)

    st.markdown("---")

    st.subheader("Value Estimator")
    
    ml_df = df.dropna()
    X = ml_df[['SquareFeet', 'Bedrooms', 'Bathrooms', 'YearBuilt', 'Neighborhood']]
    y = ml_df['Price']

    preprocessor = ColumnTransformer(
        transformers=[('cat', OneHotEncoder(handle_unknown='ignore'), ['Neighborhood'])],
        remainder='passthrough'
    )
    model = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', LinearRegression())])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)

    with st.form("prediction_form"):
        st.write("Enter property details to get an instant valuation.")
        c1, c2, c3, c4, c5 = st.columns(5)
        
        with c1: in_sqft = st.number_input("SqFt", 500, 10000, 2000)
        with c2: in_bed = st.number_input("Beds", 1, 10, 3)
        with c3: in_bath = st.number_input("Baths", 1.0, 8.0, 2.0)
        with c4: in_year = st.number_input("Year", 1900, 2023, 2000)
        with c5: in_hood = st.selectbox("Zipcode", neighborhoods)

        submitted = st.form_submit_button("Calculate Value")

    if submitted:
        input_data = pd.DataFrame({
            'SquareFeet': [in_sqft],
            'Bedrooms': [in_bed],
            'Bathrooms': [in_bath],
            'YearBuilt': [in_year],
            'Neighborhood': [in_hood]
        })
        
        prediction = model.predict(input_data)[0]
        
        st.markdown(f"""
            <div style="background-color: #064e3b; padding: 20px; border-radius: 10px; text-align: center; border: 1px solid #34d399;">
                <h3 style="margin:0; color: #a7f3d0;">Estimated Value</h3>
                <h1 style="margin:0; color: #ffffff;">${prediction:,.2f}</h1>
                <p style="margin:0; color: #d1fae5; font-size: 0.8rem;">Based on historical data (Accuracy R²: {score:.2f})</p>
            </div>
        """, unsafe_allow_html=True)

else:
    st.warning("Data not loaded.")