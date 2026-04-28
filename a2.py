import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score

df=pd.read_excel("Concrete_Data.xls")
print(df.columns)
le=LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col]=le.fit_transform(df[col])
x=df.iloc[:,:-1]
y=df.iloc[:,-1]

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
print("MSE",mean_squared_error(y_test,y_pred))
print("r2 score",r2_score(y_test,y_pred))

"""Procedure
Import required libraries for data handling, preprocessing, model training, and evaluation.
Load the dataset from Excel file into a dataframe.
Display column names to verify dataset structure.
Apply Label Encoding to convert categorical columns into numerical values.
Separate the dataset into:
Independent variables (X) → all columns except target
Dependent variable (Y) → last column
Split the dataset into training and testing sets using 80:20 ratio.
Create a Linear Regression model.
Train the model using training data (fit).
Predict target values for test data.
Evaluate model performance using Mean Squared Error (MSE) and R² Score.

Inference
The dataset is prepared for supervised regression analysis.
Categorical values are encoded into numeric format for model compatibility.
Data is split into training and testing sets to validate model performance.
Linear Regression is used to model the relationship between features and target variable.
The model learns patterns from training data during fitting.
Predictions are generated for unseen test data.
Mean Squared Error measures average squared prediction error.
Lower MSE indicates better prediction accuracy.
R² Score indicates how well the model explains variance in target variable.
Higher R² value indicates better model performance and fit.

"""