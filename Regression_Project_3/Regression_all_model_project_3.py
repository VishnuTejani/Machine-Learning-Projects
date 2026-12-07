# Libraries
import numpy as np
import pandas as pd
import streamlit as st
import joblib
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.svm import SVR


st.set_page_config(
    page_title="Medical Insurance Cost Prediction",
    layout="wide"
)
st.title("Medical Insurance Cost Prediction")


# Data Collection
@st.cache_data
def get_data():
    Url = 'https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv'
    Data = pd.read_csv(Url)
    return Data
Data = get_data()

# Data Cleaning
print(Data.head())
Data = Data.drop_duplicates()
Data = Data.dropna()


# Train Test Split

X = Data.drop(columns='charges')
Y = Data['charges']

XTrain, XTest, YTrain, YTest = train_test_split(X, Y, test_size=0.20, random_state=42)


# Numerical and Categorical Columns

NumCols = ['age', 'bmi', 'children']
CatCols = ['sex', 'smoker', 'region']


# Scaling and Encoding

ScalerSS = StandardScaler()

EncoderOHE = OneHotEncoder(
    sparse_output=False,
    handle_unknown='ignore'
)

Preprocess = ColumnTransformer([
    ('Scaling', ScalerSS, NumCols),
    ('Encoding', EncoderOHE, CatCols)
])


# Regression Models

Models = {
    'Linear Regression': LinearRegression(),
    'Ridge': Ridge(),
    'Lasso': Lasso(max_iter=10000),
    'Decision Tree Regressor': DecisionTreeRegressor(random_state=42),
    'Random Forest Regressor': RandomForestRegressor(random_state=42),
    'Gradient Boosting Regressor': GradientBoostingRegressor(random_state=42),
    'Ada Boost Regressor': AdaBoostRegressor(random_state=42),
    'SVR': SVR(),
    'KNeighbors Regressor': KNeighborsRegressor(),
    'Polynomial Regression': make_pipeline(
        PolynomialFeatures(include_bias=False),
        LinearRegression()
    )
}


# Hyperparameters

Parameters = {
    'Linear Regression': {
        'fit_intercept': [True, False]
    },
    'Ridge': {
        'alpha': [0.01, 0.1, 1, 10, 100]
    },
    'Lasso': {
        'alpha': [0.1, 1, 10, 100]
    },
    'Decision Tree Regressor': {
        'max_depth': [3, 5, 10, None],
        'min_samples_split': [2, 5, 10]
    },
    'Random Forest Regressor': {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, None]
    },
    'Gradient Boosting Regressor': {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.1, 0.2]
    },
    'Ada Boost Regressor': {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.1, 1.0]
    },
    'SVR': {
        'C': [100, 1000, 10000],
        'kernel': ['linear', 'rbf'],
        'epsilon': [0.1, 1, 10]
    },
    'KNeighbors Regressor': {
        'n_neighbors': [3, 5, 7, 9],
        'weights': ['uniform', 'distance']
    },
    'Polynomial Regression': {
        'polynomialfeatures__degree': [2, 3]
    }
}


# Model Training and Hyperparameter Tuning

Results = []
TrainedModels = {}

for ModelName, Model in Models.items():
    Pipeline = make_pipeline(Preprocess, Model)
    ModelStep = Pipeline.steps[-1][0]
    Params = {}
    for Key, Value in Parameters[ModelName].items():
        Params[ModelStep + '__' + Key] = Value

    # GridSearchCV

    GridModel = GridSearchCV(
        Pipeline,
        param_grid=Params,
        cv=5,
        scoring='r2',
        n_jobs=-1
    )
    GridModel.fit(XTrain, YTrain)
    GridBestModel = GridModel.best_estimator_
    GridScore = GridModel.best_score_
    GridParams = GridModel.best_params_


    # RandomizedSearchCV

    TotalCombinations = 1

    for Value in Params.values():
        TotalCombinations = TotalCombinations * len(Value)

    RandomModel = RandomizedSearchCV(
        Pipeline,
        param_distributions=Params,
        n_iter=min(5, TotalCombinations),
        cv=5,
        scoring='r2',
        random_state=42,
        n_jobs=-1
    )
    RandomModel.fit(XTrain, YTrain)
    RandomBestModel = RandomModel.best_estimator_
    RandomScore = RandomModel.best_score_
    RandomParams = RandomModel.best_params_


    # GridSearchCV Result

    Results.append({
        'Model': ModelName,
        'Search': 'GridSearchCV',
        'CV Score': GridScore,
        'Best Parameters': GridParams
    })


    # RandomizedSearchCV Result

    Results.append({
        'Model': ModelName,
        'Search': 'RandomizedSearchCV',
        'CV Score': RandomScore,
        'Best Parameters': RandomParams
    })


    # Store Models

    TrainedModels[(ModelName, 'GridSearchCV')] = GridBestModel
    TrainedModels[(ModelName, 'RandomizedSearchCV')] = RandomBestModel


# Model Comparison

Results = pd.DataFrame(Results)
Results = Results.sort_values(
    by='CV Score',
    ascending=False
).reset_index(drop=True)
print(Results.to_string(index=False))


# Best Model Selection

BestModelName = Results.iloc[0]['Model']
BestSearch = Results.iloc[0]['Search']
BestScore = Results.iloc[0]['CV Score']
BestParams = Results.iloc[0]['Best Parameters']
BestModel = TrainedModels[(BestModelName, BestSearch)]
print('Best Model:', BestModelName)
print('Best Search Method:', BestSearch)
print('Best CV Score:', BestScore)
print('Best Parameters:', BestParams)


# Best Model Evaluation

Prediction = BestModel.predict(XTest)
MAE = mean_absolute_error(YTest, Prediction)
MSE = mean_squared_error(YTest, Prediction)
RMSE = np.sqrt(MSE)
R2 = r2_score(YTest, Prediction)
print('MAE:', MAE)
print('MSE:', MSE)
print('RMSE:', RMSE)
print('R2 Score:', R2)


# Save Best Model

joblib.dump(BestModel, 'best_insurance_model.pkl')
Results.to_csv('insurance_tuning_results.csv', index=False)


# Prediction Part

st.write('Enter your details to predict medical insurance charges.')

Cl1, Cl2 = st.columns(2)
with Cl1:
    Age = st.number_input(
        'Age', 18, 64, 25
    )
    BMI = st.number_input(
        'BMI', 15.0, 55.0, 27.5
    )
    Children = st.number_input(
        'Number of Children', 0, 5, 0
    )

with Cl2:
    Gender = st.selectbox(
        'Gender', ['male', 'female']
    )
    Smoker = st.selectbox(
        'Smoker', ['no', 'yes']
    )
    Region = st.selectbox(
        'Region',
        ['southwest', 'southeast', 'northwest', 'northeast']
    )


# Prediction Button

if st.button('Predict Insurance Cost', use_container_width=True):
    UserData = pd.DataFrame({
        'age': [Age],
        'bmi': [BMI],
        'children': [Children],
        'sex': [Gender],
        'smoker': [Smoker],
        'region': [Region]
    })


    # Final Prediction

    Result = BestModel.predict(UserData)[0]

    if Result < 0:
        st.warning('Invalid cost estimate. Try different inputs.')
    else:
        st.success(f'Estimated Insurance Cost: ${Result:,.2f}')