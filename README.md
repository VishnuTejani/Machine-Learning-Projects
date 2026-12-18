# Machine learning projects

Five Python and Streamlit apps for exploring datasets, comparing models and making predictions. Start with the **regression explorer** to try your own CSV, or open a project below to see how a specific model was selected.

| Project | What you can do | How models are compared |
| --- | --- | --- |
| [Regression explorer](Regression_Project_5/) | Upload a CSV or use California housing data. Pick features and a numeric target, then explore, train and predict. | Five-fold cross-validation using R² |
| [Customer churn](Classification_Project_2/) | Estimate whether a telecom customer will leave using the IBM Telco dataset. | Validation F1 across 10 classifiers |
| [Insurance costs](Regression_Project_3/) | Estimate insurance charges and compare two ways to tune model settings. | Grid and randomized search using five-fold R² |
| [Used car prices](Regression_Project_1/) | Estimate a selling price in lakhs of rupees from a car’s features. | R² on the test split |
| [Loan approval](Classification_Project_4/) | Explore classification using historical loan approval labels. | Grid and randomized search using five-fold F1 |

## A result worth exploring

For the insurance project, grid search selected a random forest with 200 trees and a maximum depth of 5. Its mean cross-validation R² was **0.8430**. Randomized search found a 100-tree model at the same depth with **0.8429**. The scores are close enough to make prediction time and model size useful next comparisons.

[View the tuning results](Regression_Project_3/insurance_tuning_results.csv) · [Read the training code](Regression_Project_3/Regression_all_model_project_3.py)

## Run a project

From the repository root, activate a Python virtual environment and choose a project folder. Each folder has its own dependency list. The scripts load their default datasets online.

To start the regression explorer, run the following commands.

```bash
cd Regression_Project_5
python -m pip install -r requirements.txt
python -m streamlit run Regression_full_streamlit_app_project_5.py
```

Choose **Model Training** and select **Train All Models** before using **Prediction**. Training time depends on the data size and selected features.

For another app, open the matching folder, install its requirements and use the corresponding command.

| Folder | Command |
| --- | --- |
| `Regression_Project_1` | `python -m streamlit run Regression_all_model_project_1.py` |
| `Classification_Project_2` | `python -m streamlit run Classification_all_model_project_2.py` |
| `Regression_Project_3` | `python -m streamlit run Regression_all_model_project_3.py` |
| `Classification_Project_4` | `python -m streamlit run Classification_all_model_project_4.py` |

## Reading the results

The insurance tuning scores summarize cross-validation on training data. The car project uses the test split to choose a model, so estimating its performance on new data would require a separate untouched sample. The loan and insurance apps are educational demonstrations and have not been validated for real decisions.
