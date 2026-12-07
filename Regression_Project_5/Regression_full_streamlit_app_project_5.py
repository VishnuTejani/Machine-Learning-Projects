import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import joblib
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.ensemble import AdaBoostRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score



st.set_page_config(
    page_title="Full Regression App",
    layout="wide"
)

st.title("Full Regression Machine Learning App")
st.write("Data Analysis, Model Training and Prediction")



st.sidebar.header("Dataset Settings")
RadioButtons = st.sidebar.radio(
    'Select Dataset',
    ['Default Dataset', 'Upload Dataset']
)

if RadioButtons == 'Default Dataset':
    Url = 'https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv'
    Data = pd.read_csv(Url)
    st.sidebar.success("Default Dataset Loaded")
else:
    UploadedFile = st.sidebar.file_uploader(
        "Upload CSV File",
        type=['csv']
    )
    if UploadedFile is not None:
        Data = pd.read_csv(UploadedFile)
        st.sidebar.success("Dataset Uploaded Successfully")
    else:
        st.info("Please Upload a CSV File")
        st.stop()


Tab1, Tab2, Tab3, Tab4 = st.tabs([
    'Data Overview',
    'EDA',
    'Model Training',
    'Prediction'
])

with Tab1:
    st.header("Dataset Overview")
    Cl1, Cl2, Cl3, Cl4 = st.columns(4)
    Cl1.metric("Total Rows", Data.shape[0])
    Cl2.metric("Total Columns", Data.shape[1])
    Cl3.metric("Missing Values", Data.isnull().sum().sum())
    Cl4.metric("Duplicate Rows", Data.duplicated().sum())


    st.subheader("First 5 Records")
    st.dataframe(Data.head())


    st.subheader("Last 5 Records")
    st.dataframe(Data.tail())


    st.subheader("Data Types")
    st.dataframe(
        Data.dtypes.astype(str).to_frame("Data Type")
    )


    st.subheader("Statistical Summary")
    st.dataframe(Data.describe(include='all'))
    st.subheader("Missing Values")
    st.dataframe(
        Data.isnull().sum().to_frame("Missing Values")
    )

NewData = Data.copy()
NewData = NewData.replace([np.inf, -np.inf], np.nan)
NewData = NewData.drop_duplicates()
NewData = NewData.dropna()
NewData = NewData.reset_index(drop=True)


if len(NewData) < 30:
    st.warning("Dataset must have at least 30 clean records.")
    st.stop()


with Tab1:
    st.subheader("Data Cleaning")
    Cl1, Cl2 = st.columns(2)
    Cl1.metric("Before Cleaning", len(Data))
    Cl2.metric("After Cleaning", len(NewData))
    st.dataframe(NewData.head())
    st.success("Data Cleaning Completed")


st.sidebar.header("Feature Selection")

NumericalColumns = NewData.select_dtypes(
    include=np.number
).columns.tolist()

CategoricalColumns = NewData.select_dtypes(
    exclude=np.number
).columns.tolist()


if len(NumericalColumns) == 0:
    st.warning("Numerical Target Column Required")
    st.stop()


if 'median_house_value' in NumericalColumns:
    TargetIndex = NumericalColumns.index(
        'median_house_value'
    )
else:
    TargetIndex = 0


Target = st.sidebar.selectbox(
    "Select Target Column",
    NumericalColumns,
    index=TargetIndex
)



FeatureColumns = NewData.drop(
    columns=Target
).columns.tolist()


SelectedFeatures = st.sidebar.multiselect(
    "Select Independent Columns",
    FeatureColumns,
    default=FeatureColumns
)


if len(SelectedFeatures) == 0:
    st.warning("Please Select Independent Columns")
    st.stop()


if NewData[Target].nunique() < 2:
    st.warning("Target Column must contain different values")
    st.stop()



with Tab2:
    st.header("Exploratory Data Analysis")

    st.subheader("1. Univariate Analysis")

    Cl1, Cl2 = st.columns(2)
    with Cl1:
        Column1 = st.selectbox(
            "Select Column for Histogram",
            NumericalColumns
        )

        fig, ax = plt.subplots()
        sns.histplot(
            data=NewData,
            x=Column1,
            kde=True,
            ax=ax
        )
        ax.set_title(f'Distribution of {Column1}')
        st.pyplot(fig)
        plt.close(fig)


    with Cl2:
        Column2 = st.selectbox(
            "Select Column for Box Plot",
            NumericalColumns
        )

        fig, ax = plt.subplots()
        sns.boxplot(
            data=NewData,
            x=Column2,
            ax=ax
        )
        ax.set_title(f'Box Plot of {Column2}')
        st.pyplot(fig)
        plt.close(fig)


    st.subheader("2. Bivariate Analysis")

    Cl1, Cl2 = st.columns(2)
    with Cl1:

        XAxis = st.selectbox(
            "Select X Axis",
            NumericalColumns
        )
    with Cl2:
        YAxis = st.selectbox(
            "Select Y Axis",
            NumericalColumns,
            index=NumericalColumns.index(Target)
        )


    fig, ax = plt.subplots()
    sns.scatterplot(
        data=NewData,
        x=XAxis,
        y=YAxis,
        ax=ax
    )
    ax.set_title(f'{XAxis} vs {YAxis}')
    st.pyplot(fig)
    plt.close(fig)


    st.subheader("3. Multivariate Analysis")

    Correlation = NewData[NumericalColumns].corr()
    st.dataframe(Correlation)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        Correlation,
        annot=True,
        cmap='coolwarm',
        fmt='.2f',
        ax=ax
    )
    ax.set_title("Correlation Heatmap")
    st.pyplot(fig)
    plt.close(fig)

    if len(CategoricalColumns) > 0:
        st.subheader("4. Categorical Analysis")
        Column3 = st.selectbox(
            "Select Categorical Column",
            CategoricalColumns
        )
        st.bar_chart(
            NewData[Column3].value_counts().head(20)
        )


if len(NewData) > 2000:
    ModelData = NewData.sample(
        n=2000,
        random_state=42
    )
else:
    ModelData = NewData.copy()



X = ModelData[SelectedFeatures]
Y = ModelData[Target]


st.sidebar.header("Model Settings")

TestSize = st.sidebar.slider(
    "Test Size",
    min_value=0.10,
    max_value=0.40,
    value=0.20,
    step=0.05
)


XTrain, XTest, YTrain, YTest = train_test_split(
    X, Y,
    test_size=TestSize,
    random_state=42
)


NumCols = X.select_dtypes(
    include=np.number
).columns.tolist()
CatCols = X.select_dtypes(
    exclude=np.number
).columns.tolist()


ScalerSS = StandardScaler()
EncoderOHE = OneHotEncoder(
    sparse_output=False,
    handle_unknown='ignore'
)


Preprocess = ColumnTransformer([
    ('Scaling', ScalerSS, NumCols),
    ('Encoding', EncoderOHE, CatCols)
])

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
            PolynomialFeatures(
                degree=2,
                include_bias=False
            ),
            LinearRegression()
        )
}

DataKey = (
    pd.util.hash_pandas_object(
        NewData,
        index=True
    ).sum(),
    tuple(NewData.columns),
    tuple(NewData.dtypes.astype(str)),
    tuple(SelectedFeatures),
    Target,
    TestSize
)


SavedModel = None

if os.path.exists('best_regression_model.pkl'):
    SavedData = joblib.load(
        'best_regression_model.pkl'
    )
    if isinstance(SavedData, dict):
        if SavedData.get('DataKey') == DataKey:
            SavedModel = SavedData


with Tab3:
    st.header("Model Training")
    st.write("Target Column:", Target)
    st.write("Independent Columns:", SelectedFeatures)
    st.write("Numerical Columns:", NumCols)
    st.write("Categorical Columns:", CatCols)


    Cl1, Cl2 = st.columns(2)
    Cl1.metric("Training Records", len(XTrain))
    Cl2.metric("Testing Records", len(XTest))


    if len(NewData) > 2000:
        st.info(
            "2000 random records are used for model "
            "training and testing to improve speed."
        )

    if SavedModel is not None:
        st.success("Previously Trained Model Loaded")

    if st.button(
        "Train All Models",
        use_container_width=True
    ):
        Results = []
        TrainedModels = {}
        ProgressBar = st.progress(0)

        with st.spinner("Training Regression Models..."):
            for i, (ModelName, Model) in enumerate(Models.items()):
                Pipeline = make_pipeline(
                    clone(Preprocess),
                    clone(Model)
                )



                CVScore = cross_val_score(
                    Pipeline,
                    XTrain,
                    YTrain,
                    cv=5,
                    scoring='r2'
                ).mean()

                Pipeline.fit(XTrain, YTrain)
                Prediction = Pipeline.predict(XTest)


                MAE = mean_absolute_error(
                    YTest,
                    Prediction
                )
                MSE = mean_squared_error(
                    YTest,
                    Prediction
                )
                RMSE = np.sqrt(MSE)
                R2 = r2_score(
                    YTest,
                    Prediction
                )


                Results.append({
                    'Model': ModelName,
                    'MAE': MAE,
                    'MSE': MSE,
                    'RMSE': RMSE,
                    'R2 Score': R2,
                    'CV Score': CVScore
                })
                TrainedModels[ModelName] = Pipeline
                ProgressBar.progress(
                    (i + 1) / len(Models)
                )

        Results = pd.DataFrame(Results)
        Results = Results.sort_values(
            by='CV Score',
            ascending=False
        ).reset_index(drop=True)
        BestModelName = Results.iloc[0]['Model']
        BestModel = TrainedModels[BestModelName]
        SavedModel = {
            'Predicted_model': BestModel,
            'BestModelName': BestModelName,
            'Results': Results,
            'DataKey': DataKey,
            'Features': SelectedFeatures,
            'Target': Target
        }
        joblib.dump(
            SavedModel,
            'best_regression_model.pkl'
        )
        Results.to_csv(
            'regression_model_results.csv',
            index=False
        )
        st.success("All Models Trained Successfully")

    if SavedModel is not None:
        Results = SavedModel['Results']
        BestModel = SavedModel['Predicted_model']
        BestModelName = SavedModel['BestModelName']

        st.subheader("Model Comparison")
        st.dataframe(
            Results.round(4),
            use_container_width=True
        )


        st.subheader("Model Performance Chart")

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(
            data=Results,
            x='CV Score',
            y='Model',
            ax=ax
        )
        ax.set_title("Regression Model Comparison")
        st.pyplot(fig)
        plt.close(fig)


        st.subheader("Best Model")
        st.success(f'Best Model: {BestModelName}')

        Cl1, Cl2, Cl3, Cl4 = st.columns(4)
        Cl1.metric(
            "R2 Score",
            round(Results.iloc[0]['R2 Score'], 4)
        )
        Cl2.metric(
            "MAE",
            round(Results.iloc[0]['MAE'], 2)
        )
        Cl3.metric(
            "RMSE",
            round(Results.iloc[0]['RMSE'], 2)
        )
        Cl4.metric(
            "CV Score",
            round(Results.iloc[0]['CV Score'], 4)
        )

        st.subheader("Actual vs Predicted Values")

        Prediction = BestModel.predict(XTest)
        PredictionData = pd.DataFrame({
            'Actual': YTest.values,
            'Predicted': Prediction
        })


        st.dataframe(PredictionData.head(20))
        fig, ax = plt.subplots()
        sns.scatterplot(
            data=PredictionData,
            x='Actual',
            y='Predicted',
            ax=ax
        )

        MinValue = min(
            PredictionData['Actual'].min(),
            PredictionData['Predicted'].min()
        )

        MaxValue = max(
            PredictionData['Actual'].max(),
            PredictionData['Predicted'].max()
        )

        ax.plot(
            [MinValue, MaxValue],
            [MinValue, MaxValue],
            color='red',
            linestyle='--'
        )
        ax.set_title("Actual vs Predicted Values")
        st.pyplot(fig)
        plt.close(fig)


        st.subheader("Download Files")

        Cl1, Cl2 = st.columns(2)
        with Cl1:
            with open(
                'best_regression_model.pkl',
                'rb'
            ) as File:
                st.download_button(
                    label="Download Best Model",
                    data=File.read(),
                    file_name='best_regression_model.pkl',
                    mime='application/octet-stream'
                )
        with Cl2:
            st.download_button(
                label="Download Model Results",
                data=Results.to_csv(index=False),
                file_name='regression_model_results.csv',
                mime='text/csv'
            )
with Tab4:
    st.header("Prediction")
    if SavedModel is None:
        st.info("Please Train the Models First")
    else:
        BestModel = SavedModel['Predicted_model']
        BestModelName = SavedModel['BestModelName']

        st.write("Best Model:", BestModelName)
        st.write("Prediction Target:", Target)

        UserInput = {}
        Columns = st.columns(2)

        for i, Column in enumerate(SelectedFeatures):
            with Columns[i % 2]:
                if Column in NumCols:
                    UserInput[Column] = st.number_input(
                        Column,
                        value=float(
                            XTrain[Column].median()
                        ),
                        key='Prediction_' + Column
                    )
                else:
                    UserInput[Column] = st.selectbox(
                        Column,
                        XTrain[Column].unique().tolist(),
                        key='Prediction_' + Column
                    )

        if st.button(
            "Predict",
            use_container_width=True
        ):
            UserData = pd.DataFrame(
                [UserInput],
                columns=SelectedFeatures
            )
            Result = BestModel.predict(UserData)[0]
            st.success(
                f'Predicted {Target}: {Result:,.2f}'
            )