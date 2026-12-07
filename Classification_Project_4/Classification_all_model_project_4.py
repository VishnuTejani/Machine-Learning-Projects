# Libraries
import numpy as np
import pandas as pd
import streamlit as st
import joblib
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, ExtraTreesClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


st.set_page_config(
    page_title="Loan Approval Prediction",
    layout="wide"
)

st.title("Loan Approval Prediction")


# Data Collection

@st.cache_data
def get_data():
    Url = 'https://raw.githubusercontent.com/dphi-official/Datasets/master/Loan_Data/loan_train.csv'
    Data = pd.read_csv(Url)
    return Data
Data = get_data()

# Data Cleaning

print(Data.head())
Data = Data.drop_duplicates()
Data = Data.dropna()
Data = Data.drop(columns=['Loan_ID'], errors='ignore')


# Independent and Dependent Variables

X = Data.drop(columns='Loan_Status')
Y = Data['Loan_Status']


# Target Encoding

EncoderLE = LabelEncoder()
Y = EncoderLE.fit_transform(Y)


# Train Test Split

XTrain, XTest, YTrain, YTest = train_test_split(
    X, Y,
    test_size=0.20,
    random_state=42
)


# Numerical and Categorical Columns

NumCols = [
    'ApplicantIncome',
    'CoapplicantIncome',
    'LoanAmount',
    'Loan_Amount_Term',
    'Credit_History'
]

CatCols = [
    'Gender',
    'Married',
    'Dependents',
    'Education',
    'Self_Employed',
    'Property_Area'
]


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


# Classification Models

Models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'KNeighbors Classifier': KNeighborsClassifier(),
    'Support Vector Classifier': SVC(),
    'Decision Tree Classifier': DecisionTreeClassifier(random_state=42),
    'Random Forest Classifier': RandomForestClassifier(random_state=42),
    'Gradient Boosting Classifier': GradientBoostingClassifier(random_state=42),
    'Ada Boost Classifier': AdaBoostClassifier(random_state=42),
    'Gaussian Naive Bayes': GaussianNB(),
    'Extra Trees Classifier': ExtraTreesClassifier(random_state=42),
    'XGBoost Classifier': XGBClassifier(random_state=42)
}


# Hyperparameters

Parameters = {
    'Logistic Regression': {
        'C': [0.01, 0.1, 1, 10],
        'solver': ['liblinear', 'lbfgs']
    },
    'KNeighbors Classifier': {
        'n_neighbors': [3, 5, 7, 9],
        'weights': ['uniform', 'distance']
    },
    'Support Vector Classifier': {
        'C': [0.1, 1, 10],
        'kernel': ['linear', 'rbf'],
        'gamma': ['scale', 'auto']
    },
    'Decision Tree Classifier': {
        'max_depth': [3, 5, 10, None],
        'criterion': ['gini', 'entropy']
    },
    'Random Forest Classifier': {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, None]
    },
    'Gradient Boosting Classifier': {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.1, 0.2]
    },
    'Ada Boost Classifier': {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.1, 1.0]
    },
    'Gaussian Naive Bayes': {
        'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6]
    },
    'Extra Trees Classifier': {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, None]
    },
    'XGBoost Classifier': {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2]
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
        scoring='f1',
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
        scoring='f1',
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
Accuracy = accuracy_score(YTest, Prediction)
Precision = precision_score(YTest, Prediction, zero_division=0)
Recall = recall_score(YTest, Prediction, zero_division=0)
F1 = f1_score(YTest, Prediction, zero_division=0)
CM = confusion_matrix(YTest, Prediction)

print('Accuracy:', Accuracy)
print('Precision:', Precision)
print('Recall:', Recall)
print('F1 Score:', F1)
print('Confusion Matrix:')
print(CM)


# Save Best Model

SaveModel = {
    'Predicted_model': BestModel,
    'TargetEncoder': EncoderLE
}

joblib.dump(SaveModel, 'best_loan_model.pkl')

Results.to_csv('loan_tuning_results.csv', index=False)


# Prediction Part

st.write('Enter applicant details to predict loan approval.')

Cl1, Cl2 = st.columns(2)
with Cl1:
    Gender = st.selectbox(
        'Gender', ['Male', 'Female']
    )
    Married = st.selectbox(
        'Married', ['Yes', 'No']
    )
    Dependents = st.selectbox(
        'Dependents', ['0', '1', '2', '3+']
    )
    Education = st.selectbox(
        'Education', ['Graduate', 'Not Graduate']
    )
    SelfEmployed = st.selectbox(
        'Self Employed', ['Yes', 'No']
    )
    ApplicantIncome = st.number_input(
        'Applicant Income',
        min_value=0,
        value=5000
    )
with Cl2:
    CoapplicantIncome = st.number_input(
        'Coapplicant Income',
        min_value=0,
        value=2000
    )
    LoanAmount = st.number_input(
        'Loan Amount (Thousands)',
        min_value=1,
        value=150
    )
    LoanAmountTerm = st.selectbox(
        'Loan Amount Term (Months)',
        [12, 36, 60, 84, 120, 180, 240, 300, 360, 480],
        index=8
    )
    CreditHistory = st.selectbox(
        'Credit History', [1.0, 0.0]
    )
    PropertyArea = st.selectbox(
        'Property Area',
        ['Urban', 'Semiurban', 'Rural']
    )

# Prediction Button

if st.button('Predict Loan Status', use_container_width=True):
    UserData = pd.DataFrame({
        'Gender': [Gender],
        'Married': [Married],
        'Dependents': [Dependents],
        'Education': [Education],
        'Self_Employed': [SelfEmployed],
        'ApplicantIncome': [ApplicantIncome],
        'CoapplicantIncome': [CoapplicantIncome],
        'LoanAmount': [LoanAmount],
        'Loan_Amount_Term': [LoanAmountTerm],
        'Credit_History': [CreditHistory],
        'Property_Area': [PropertyArea]
    })


    # Final Prediction

    Result = BestModel.predict(UserData)
    Result = EncoderLE.inverse_transform(Result)[0]

    if Result == 'Y':
        st.success('Prediction: Loan Approval Likely')
    else:
        st.error('Prediction: Loan Approval Unlikely')