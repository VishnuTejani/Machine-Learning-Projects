# Libraries
import numpy as np
import pandas as pd
import streamlit as st
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, ExtraTreesClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


st.set_page_config(
    page_title="Customer Churn Prediction",
    layout="wide"
)

st.title("Customer Churn Prediction")


# Data Collection
@st.cache_data
def get_data():
    Url = 'https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv'
    Data = pd.read_csv(Url)
    return Data
Data = get_data()

# Data Cleaning
print(Data.head())
Data = Data.drop_duplicates()
Data = Data.dropna()
Data = Data[['tenure', 'MonthlyCharges', 'SeniorCitizen',
             'Contract', 'InternetService', 'PaymentMethod',
             'PaperlessBilling', 'Churn']]


# Independent and Dependent Variables

X = Data.drop(columns='Churn')
Y = Data['Churn']

# Target Encoding

EncoderLE = LabelEncoder()

Y = EncoderLE.fit_transform(Y)


# Train Test Split

XTrain, XTest, YTrain, YTest = train_test_split(
    X, Y, test_size=0.20, random_state=42, stratify=Y
)


# Validation Split

XTrain, XValid, YTrain, YValid = train_test_split(XTrain, YTrain, test_size=0.20, random_state=42, stratify=YTrain)


# Separate Numerical and Categorical Columns

NumCols = ['tenure', 'MonthlyCharges', 'SeniorCitizen']
CatCols = ['Contract', 'InternetService',
           'PaymentMethod', 'PaperlessBilling']

NumXTrain = XTrain[NumCols]
NumXTest = XTest[NumCols]
NumXValid = XValid[NumCols]

CatXTrain = XTrain[CatCols]
CatXTest = XTest[CatCols]
CatXValid = XValid[CatCols]


# Scaling

ScalerSS = StandardScaler()

NumXTrainS = ScalerSS.fit_transform(NumXTrain)
NumXTrainS = pd.DataFrame(NumXTrainS, columns=NumXTrain.columns, index=NumXTrain.index)

NumXTestS = ScalerSS.transform(NumXTest)
NumXTestS = pd.DataFrame(NumXTestS, columns=NumXTest.columns, index=NumXTest.index)

NumXValidS = ScalerSS.transform(NumXValid)
NumXValidS = pd.DataFrame(NumXValidS, columns=NumXValid.columns, index=NumXValid.index)

# Encoding

EncoderOHE = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

CatXTrainE = EncoderOHE.fit_transform(CatXTrain)
CatXTrainE = pd.DataFrame(CatXTrainE, columns=EncoderOHE.get_feature_names_out(CatCols), index=CatXTrain.index)

CatXTestE = EncoderOHE.transform(CatXTest)
CatXTestE = pd.DataFrame(CatXTestE, columns=EncoderOHE.get_feature_names_out(CatCols), index=CatXTest.index)

CatXValidE = EncoderOHE.transform(CatXValid)
CatXValidE = pd.DataFrame(CatXValidE, columns=EncoderOHE.get_feature_names_out(CatCols), index=CatXValid.index)


# Join Numerical and Categorical Columns

NewXTrain = NumXTrainS.join(CatXTrainE)
NewXTest = NumXTestS.join(CatXTestE)
NewXValid = NumXValidS.join(CatXValidE)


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


# Model Training and Evaluation

Results = []
TrainedModels = {}

for ModelName, Model in Models.items():
    Model.fit(NewXTrain, YTrain)
    Prediction = Model.predict(NewXValid)
    Accuracy = accuracy_score(YValid, Prediction)
    Precision = precision_score(YValid, Prediction, zero_division=0)
    Recall = recall_score(YValid, Prediction, zero_division=0)
    F1 = f1_score(YValid, Prediction, zero_division=0)
    Results.append({
        'Model': ModelName,
        'Accuracy': Accuracy,
        'Precision': Precision,
        'Recall': Recall,
        'F1 Score': F1
    })
    TrainedModels[ModelName] = Model


# Model Comparison

Results = pd.DataFrame(Results)
Results = Results.sort_values(
    by='F1 Score',
    ascending=False
).reset_index(drop=True)
print(Results)


# Best Model Selection

BestModelName = Results.iloc[0]['Model']
BestModel = TrainedModels[BestModelName]
print('Best Model:', BestModelName)


# Save Best Model, Scaler and Encoder

SaveModel = {
    'Predicted_model': BestModel,
    'Scaler': ScalerSS,
    'Encoder': EncoderOHE,
    'TargetEncoder': EncoderLE
}

joblib.dump(SaveModel, 'best_classification_model.pkl')


# Prediction Part

st.write('Enter customer details to predict customer churn.')

Cl1, Cl2 = st.columns(2)
with Cl1:
    Tenure = st.number_input('Tenure (Months)', 0, 72, 12)
    MonthlyCharges = st.number_input('Monthly Charges ($)', 0.0, 150.0, 70.0)
    SeniorCitizen = st.selectbox('Senior Citizen', ['No', 'Yes'])
    Contract = st.selectbox('Contract',['Month-to-month', 'One year', 'Two year'])

with Cl2:
    InternetService = st.selectbox('Internet Service',['DSL', 'Fiber optic', 'No'])
    PaymentMethod = st.selectbox(
        'Payment Method',
        ['Electronic check',
         'Mailed check',
         'Bank transfer (automatic)',
         'Credit card (automatic)']
    )

    PaperlessBilling = st.selectbox('Paperless Billing', ['Yes', 'No'])

# Senior Citizen Conversion

if SeniorCitizen == 'Yes':
    SeniorCitizen = 1
else:
    SeniorCitizen = 0


# Prediction Button

if st.button('Predict Churn', use_container_width=True):
    UserData = pd.DataFrame({
        'tenure': [Tenure],
        'MonthlyCharges': [MonthlyCharges],
        'SeniorCitizen': [SeniorCitizen],
        'Contract': [Contract],
        'InternetService': [InternetService],
        'PaymentMethod': [PaymentMethod],
        'PaperlessBilling': [PaperlessBilling]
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

    Result = BestModel.predict(NewUserData)
    Result = EncoderLE.inverse_transform(Result)[0]

    if Result == 'Yes':
        st.error('Prediction: Customer is likely to leave.')
    else:
        st.success('Prediction: Customer is likely to stay.')