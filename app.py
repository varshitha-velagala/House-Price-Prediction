# ==========================================
# HOUSE PRICE PREDICTION STREAMLIT APP
# ==========================================

import streamlit as st
import pandas as pd
import pickle


# ==========================================
# PAGE SETTINGS
# ==========================================

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    with open(
        "house_price_model.pkl",
        "rb"
    ) as file:

        model = pickle.load(file)

    return model


model = load_model()


# ==========================================
# HEADER
# ==========================================

st.title(
    "🏠 House Price Prediction System"
)

st.write(
    """
    Enter the details of a house below and
    the Machine Learning model will estimate
    its price.
    """
)

st.divider()


# ==========================================
# INPUT SECTION
# ==========================================

st.subheader(
    "Enter House Details"
)


# Create two columns

col1, col2 = st.columns(2)


# ==========================================
# LEFT COLUMN
# ==========================================

with col1:

    area = st.number_input(
        "Area (Square Feet)",
        min_value=500,
        max_value=50000,
        value=5000,
        step=100
    )

    bedrooms = st.number_input(
        "Number of Bedrooms",
        min_value=1,
        max_value=10,
        value=3,
        step=1
    )

    bathrooms = st.number_input(
        "Number of Bathrooms",
        min_value=1,
        max_value=10,
        value=2,
        step=1
    )

    stories = st.number_input(
        "Number of Stories",
        min_value=1,
        max_value=10,
        value=2,
        step=1
    )

    parking = st.number_input(
        "Parking Spaces",
        min_value=0,
        max_value=10,
        value=1,
        step=1
    )

    furnishingstatus = st.selectbox(
        "Furnishing Status",
        [
            "furnished",
            "semi-furnished",
            "unfurnished"
        ]
    )


# ==========================================
# RIGHT COLUMN
# ==========================================

with col2:

    mainroad = st.selectbox(
        "Connected to Main Road?",
        [
            "yes",
            "no"
        ]
    )

    guestroom = st.selectbox(
        "Guest Room Available?",
        [
            "yes",
            "no"
        ]
    )

    basement = st.selectbox(
        "Basement Available?",
        [
            "yes",
            "no"
        ]
    )

    hotwaterheating = st.selectbox(
        "Hot Water Heating Available?",
        [
            "yes",
            "no"
        ]
    )

    airconditioning = st.selectbox(
        "Air Conditioning Available?",
        [
            "yes",
            "no"
        ]
    )

    prefarea = st.selectbox(
        "Located in Preferred Area?",
        [
            "yes",
            "no"
        ]
    )


# ==========================================
# PREDICTION
# ==========================================

st.divider()


if st.button(
    "Predict House Price",
    type="primary",
    use_container_width=True
):

    # Create dataframe from user inputs

    input_data = pd.DataFrame(
        {
            "area": [area],

            "bedrooms": [
                bedrooms
            ],

            "bathrooms": [
                bathrooms
            ],

            "stories": [
                stories
            ],

            "mainroad": [
                mainroad
            ],

            "guestroom": [
                guestroom
            ],

            "basement": [
                basement
            ],

            "hotwaterheating": [
                hotwaterheating
            ],

            "airconditioning": [
                airconditioning
            ],

            "parking": [
                parking
            ],

            "prefarea": [
                prefarea
            ],

            "furnishingstatus": [
                furnishingstatus
            ]
        }
    )


    # Predict house price

    prediction = model.predict(
        input_data
    )[0]


    # ======================================
    # DISPLAY RESULT
    # ======================================

    st.success(
        "Prediction completed successfully!"
    )

    st.subheader(
        "Estimated House Price"
    )

    st.metric(
        label="Predicted Price",
        value=f"₹ {prediction:,.0f}"
    )

    st.caption(
        "The estimated price is based on "
        "patterns learned from the housing dataset."
    )


# ==========================================
# PROJECT INFORMATION
# ==========================================

st.divider()

st.subheader(
    "About This Project"
)

st.write(
    """
    This House Price Prediction System uses
    Machine Learning to estimate property prices.

    The prediction is based on features including:

    - Area
    - Bedrooms
    - Bathrooms
    - Number of stories
    - Main road access
    - Guest room
    - Basement
    - Hot water heating
    - Air conditioning
    - Parking
    - Preferred area
    - Furnishing status

    The Machine Learning model is built using
    **Scikit-learn** and the user interface is
    developed using **Streamlit**.
    """
)