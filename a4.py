import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score,classification_report

df=pd.read_csv("SMSSpamCollection.csv",sep='\t',names=['label','text'])
b1_col=df.select_dtypes(include='object').columns
if len(b1_col)>=2:
    lab_col=b1_col[0]
    text_col=b1_col[1]
else:
    print("invalid no  file present")
    exit()
print("label column",lab_col)
print("text column",text_col)
x=df[text_col]
y=df[lab_col]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
tfidtf=TfidfVectorizer()
x_train_tfidtf=tfidtf.fit_transform(x_train)
x_test_tfidtf=tfidtf.transform(x_test)

model=MultinomialNB()
model.fit(x_train_tfidtf,y_train)

y_pred=model.predict(x_test_tfidtf)

print("accuracy :",accuracy_score(y_test,y_pred))
print(classification_report(y_test,y_pred))

"""Procedure
Import required libraries for data handling, text vectorization, model training, and evaluation.
Load the SMS spam dataset from CSV/TSV file.
Assign column names as label and text.
Detect object-type columns and identify:
Label column
Text column
Separate dataset into:
X → Text messages
Y → Spam/Ham labels
Split dataset into training and testing sets using 80:20 ratio.
Apply TF-IDF Vectorization to convert text into numerical feature vectors.
Train Multinomial Naive Bayes classifier using transformed training data.
Predict labels for test data.
Evaluate model using Accuracy Score and Classification Report.

Inference
The dataset is prepared for text classification.
SMS messages are converted from raw text into numeric TF-IDF vectors.
TF-IDF helps identify important words while reducing effect of common words.
Data is split into training and testing sets for evaluation.
Multinomial Naive Bayes is suitable for text classification problems.
The model learns spam/ham patterns from training messages.
Predictions are generated for unseen SMS messages.
Accuracy score indicates overall classification performance.
Classification report provides precision, recall, and F1-score for each class.
High accuracy indicates effective spam detection capability.