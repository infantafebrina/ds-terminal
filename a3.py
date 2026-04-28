import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing  import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix

df=pd.read_excel("Concrete_Data.xls")
le=LabelEncoder()
for col in  df.select_dtypes(include='object').columns:
    df[col]=le.fit_transform(df[col])
x=df.iloc[:,:-1]
y=df.iloc[:,-1]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=LogisticRegression()
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
print("accuracuray",accuracy_score(y_test,y_pred))
print("confusion matrix",confusion_matrix(y_test,y_pred))


"""Procedure
Import required libraries for data handling, preprocessing, model training, and evaluation.
Load the dataset from Excel file into a dataframe.
Apply Label Encoding to convert categorical columns into numerical values.
Separate the dataset into:
Independent variables (X) → all columns except last
Dependent variable (Y) → last column
Split the dataset into training and testing sets using 80:20 ratio.
Create a Logistic Regression model.
Train the model using training data (fit).
Predict class labels for test data.
Calculate Accuracy Score to evaluate prediction performance.
Generate Confusion Matrix to analyze classification results.
Inference
The dataset is prepared for classification analysis.
Categorical data is converted into numeric form using Label Encoding.
Data is split into training and testing sets for unbiased evaluation.
Logistic Regression is used for supervised classification.
The model learns the relationship between features and class labels.
Predictions are made on unseen test data.
Accuracy score indicates the proportion of correct predictions.
Higher accuracy implies better classification performance.
Confusion matrix shows correct and incorrect class predictions.
The model’s effectiveness can be analyzed based on classification metrics."""