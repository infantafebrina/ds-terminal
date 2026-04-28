import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("Text_Preprocessing_Dataset.csv")

print("Shape:", df.shape)
print(df.head())
print(df.info())
print(df.describe())

print(df.isnull().sum())
df.fillna(df.mean(numeric_only=True), inplace=True)

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()

for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])

print("After Preprocessing:")
print(df.head())

sns.boxplot(data=df)
plt.show()

sns.heatmap(df.corr(), cmap='coolwarm')
plt.show()

df.hist()
plt.show()

target_col = df.columns[-1]
sns.countplot(x=df[target_col])
plt.show()

feature_col = df.columns[0]
sns.boxplot(x=df[target_col], y=df[feature_col])
plt.show()


"""Working of the Code
Import required libraries for data handling and visualization.
Load the dataset from CSV file into a dataframe.
Display dataset shape to know number of rows and columns.
View first few records of the dataset.
Display dataset information such as data types and non-null counts.
Generate statistical summary of numerical columns.
Check for missing/null values in each column.
Replace missing numerical values with column mean.
Convert categorical/text columns into numerical format using Label Encoding.
Display preprocessed dataset after transformations.
Plot boxplot to detect outliers in features.
Plot heatmap to analyze correlation among features.
Plot histogram to observe data distribution.
Plot countplot of target column to analyze target frequency.
Plot boxplot between one feature and target to study feature-target relationship.

Common Inferences (Reusable for Most Datasets)
Dataset contains multiple features and one target variable for analysis.
Missing values, if present, are handled using mean imputation.
Categorical attributes are converted into numerical form for processing.
Statistical summary helps understand mean, spread, and range of data.
Outliers can be identified using boxplot visualization.
Correlation heatmap helps identify strongly related features.
Histogram shows the distribution pattern of each feature.
Countplot indicates whether target classes are balanced or imbalanced.
Feature vs target boxplot helps identify influential features.
Overall preprocessing and visualization improve dataset understanding before model training.

"""