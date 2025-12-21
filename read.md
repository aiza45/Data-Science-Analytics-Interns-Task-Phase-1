 Task 2: Credit Risk Prediction
Objective

The objective of this task is to predict whether a loan applicant is likely to default on a loan based on personal and financial information. This helps financial institutions assess credit risk and make informed lending decisions.

 Dataset

Name: Loan Prediction Dataset

Source: Kaggle

Description:
The dataset contains applicant details such as gender, education, income, loan amount, credit history, and loan status.
Tools & Technologies

Python

Pandas

Matplotlib

Seaborn

Scikit-learn
 Approach
1. Data Loading & Understanding

Loaded the dataset using pandas

Inspected structure using .head(), .shape(), and .info()

Identified missing values

2. Data Cleaning & Preparation

Filled numerical missing values using mean

Filled categorical missing values using mode

Converted categorical variables into numeric form for modeling

3. Exploratory Data Analysis (EDA)

Visualized loan amount distribution

Analyzed education level vs loan status

Examined applicant income distribution

Used histograms and count plots for insights

4. Model Training

Used Logistic Regression for binary classification

Split data into training and testing sets (80/20)

5. Model Evaluation

Evaluated model using:

Accuracy Score

Confusion Matrix
 Results

The Logistic Regression model achieved a reasonable accuracy in predicting loan default.

Credit history and applicant income showed strong influence on loan approval decisions.

The confusion matrix provided insight into correct and incorrect predictions.

 Key Insights

Applicants with a good credit history are more likely to get loan approval.

Higher income applicants have a lower risk of default.

Education level also plays a role in loan acceptance.
Conclusion

This task demonstrated the complete workflow of a credit risk prediction system, including data cleaning, visualization, classification modeling, and evaluation. Logistic Regression proved effective for predicting loan default and extracting meaningful financial insights.