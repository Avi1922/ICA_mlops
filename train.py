import pandas as pd

import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier

data_types = {
    'Customer_ID': str,
    'Tenure_Months': int,
    'Monthly_Charges': float,
    'Data_Usage_GB':float,
    'Number_of_Complaints':int,
    'Customer_Support_Calls':int,
    'Contract_Type':str,
       'Payment_Method':str,
    'Customer_Satisfaction':int,
    'Auto_Payment':str,
    'Churn':int
}

df = pd.read_csv('customer_churn_prediction.csv',dtype=data_types)


features =['Tenure_Months', 'Monthly_Charges', 'Data_Usage_GB',
       'Number_of_Complaints', 'Customer_Support_Calls', 'Contract_Type',
       'Payment_Method', 'Customer_Satisfaction', 'Auto_Payment']

X = df[features]
y = df['Churn']

from sklearn.preprocessing import OneHotEncoder
categorical_columns = X.select_dtypes(include=['object']).columns

encoder = OneHotEncoder(sparse_output=False)

encoded_data = encoder.fit_transform(X[categorical_columns])

encoded_X = pd.DataFrame(
    encoded_data,
    columns=encoder.get_feature_names_out(categorical_columns)
)

final_X = pd.concat(
    [X.drop(columns=categorical_columns), encoded_X],
    axis=1
)



X_train,X_test,y_train,y_test = train_test_split(final_X,y,test_size=0.2,random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test,y_pred)

print("Model Accuracy",accuracy)

joblib.dump(model, 'model.pkl')
print("Model Pkl File Genrated Succesfully")
print("Changes to check version Control")
