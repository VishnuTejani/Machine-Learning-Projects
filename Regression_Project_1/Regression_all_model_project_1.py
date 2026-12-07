import numpy as np
import pandas as pd
import streamlit as st
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVR

st.set_page_config(
    page_title="Car Price Prediction",
    layout="wide"
)
st.title("Car Price Prediction")

# Data Collection
@st.cache_data
def get_data():
    Url = 'https://raw.githubusercontent.com/krishnaik06/Car-Price-Prediction/master/car%20data.csv'
    Data = pd.read_csv(Url)
    return Data
Data = get_data()

# Data Cleaning

Data = Data.drop_duplicates()
Data = Data.dropna()
Data = Data.drop(columns=['Car_Name'])


# Train Test Split

X = Data.drop(columns='Selling_Price')
Y = Data['Selling_Price']

XTrain, XTest, YTrain, YTest = train_test_split(
    X, Y, test_size=0.20, random_state=42
)

# Separate Numerical and Categorical Columns

NumCols = ['Year', 'Present_Price', 'Kms_Driven', 'Owner']
CatCols = ['Fuel_Type', 'Seller_Type', 'Transmission']

NumXTrain = XTrain[NumCols]
NumXTest = XTest[NumCols]

CatXTrain = XTrain[CatCols]
CatXTest = XTest[CatCols]

# Scaling

ScalerSS = StandardScaler()
NumXTrainS = ScalerSS.fit_transform(NumXTrain)
NumXTrainS = pd.DataFrame(NumXTrainS, columns=NumXTrain.columns, index=NumXTrain.index)

NumXTestS = ScalerSS.transform(NumXTest)
NumXTestS = pd.DataFrame(NumXTestS, columns=NumXTest.columns, index=NumXTest.index)

# Encoding

EncoderOHE = OneHotEncoder( sparse_output=False, handle_unknown='ignore')
CatXTrainE = EncoderOHE.fit_transform(CatXTrain)
CatXTrainE = pd.DataFrame(CatXTrainE, columns=EncoderOHE.get_feature_names_out(CatCols), index=CatXTrain.index)

CatXTestE = EncoderOHE.transform(CatXTest)
CatXTestE = pd.DataFrame(CatXTestE, columns=EncoderOHE.get_feature_names_out(CatCols), index=CatXTest.index)

# Join Numerical and Categorical Columns

NewXTrain = NumXTrainS.join(CatXTrainE)
NewXTest = NumXTestS.join(CatXTestE)

# Models

Models = {
    'Linear Regression': LinearRegression(),
    'Lasso': Lasso(alpha=0.01),
    'Ridge': Ridge(alpha=2.0),
    'Decision Tree Regressor': DecisionTreeRegressor(random_state=42),
    'Random Forest Regressor': RandomForestRegressor(random_state=42),
    'Gradient Boosting Regressor': GradientBoostingRegressor(random_state=42),
    'Ada Boost Regressor': AdaBoostRegressor(random_state=42),
    'SVR': SVR(),
    'KNeighbors Regressor': KNeighborsRegressor(),
    'Polynomial Regression': make_pipeline(PolynomialFeatures(degree=2, include_bias=False), LinearRegression())
}


# Model Training and Evaluation

Results = []
TrainedModels = {}

for ModelName, Model in Models.items():
    Model.fit(NewXTrain, YTrain)
    Prediction = Model.predict(NewXTest)
    MAE = mean_absolute_error(YTest, Prediction)
    MSE = mean_squared_error(YTest, Prediction)
    RMSE = root_mean_squared_error(YTest, Prediction)
    R2 = r2_score(YTest, Prediction)
    Results.append({
        'Model': ModelName,
        'MAE': MAE,
        'MSE': MSE,
        'RMSE': RMSE,
        'R2': R2
    })
    TrainedModels[ModelName] = Model

# Model Comparison

Results = pd.DataFrame(Results)
Results = Results.sort_values(by='R2', ascending=False).reset_index(drop=True)
print(Results)

# Best Model Selection

BestModelName = Results.iloc[0]['Model']
BestModel = TrainedModels[BestModelName]
print('Best Model:', BestModelName)

# Save Best Model, Scaler and Encoder

SaveModel = {
    'Predicted_model': BestModel,
    'Scaler': ScalerSS,
    'Encoder': EncoderOHE
}

joblib.dump(SaveModel, 'best_model.pkl')

# Prediction Part

st.write('Enter car details to predict the selling price.')

Cl1, Cl2 = st.columns(2)
with Cl1:
    Year = st.number_input('Manufacturing Year', 1990, 2026, 2015)
    PresentPrice = st.number_input('Present Price (₹ Lakhs)', 0.1, 100.0, 5.0)
    KmsDriven = st.number_input('Kilometers Driven', min_value=0, value=30000)
    Owner = st.number_input('Previous Owners', 0, 3, 0)
with Cl2:
    FuelType = st.selectbox('Fuel Type', ['Petrol', 'Diesel', 'CNG'])
    SellerType = st.selectbox('Seller Type', ['Dealer', 'Individual'])
    Transmission = st.selectbox('Transmission', ['Manual', 'Automatic'])

if st.button('Predict Price', use_container_width=True):
    UserData = pd.DataFrame({
        'Year': [Year],
        'Present_Price': [PresentPrice],
        'Kms_Driven': [KmsDriven],
        'Owner': [Owner],
        'Fuel_Type': [FuelType],
        'Seller_Type': [SellerType],
        'Transmission': [Transmission]
    })

    # Separate Numerical and Categorical User Data

    NumUserData = UserData[NumCols]
    CatUserData = UserData[CatCols]

    # Scaling User Data

    NumUserDataS = ScalerSS.transform(NumUserData)
    NumUserDataS = pd.DataFrame(NumUserDataS, columns=NumUserData.columns, index=NumUserData.index)

    # Encoding User Data

    CatUserDataE = EncoderOHE.transform(CatUserData)
    CatUserDataE = pd.DataFrame(CatUserDataE, columns=EncoderOHE.get_feature_names_out(CatCols), index=CatUserData.index)

    # Join Numerical and Categorical User Data

    NewUserData = NumUserDataS.join(CatUserDataE)

    # Final Prediction

    Result = BestModel.predict(NewUserData)[0]
    if Result < 0:
        st.warning('Invalid price estimate. Try different inputs.')
    else:
        st.success(f'Estimated Selling Price: ₹ {Result:.2f} Lakhs')