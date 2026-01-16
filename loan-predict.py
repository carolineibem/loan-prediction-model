# Loan prediction code using Sklearn and LogisticRegression
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Load the dataset (replace 'loan_data.csv' with your actual dataset file)
# The dataset should contain features like 'ApplicantIncome', 'LoanAmount', 'Credit_History', etc.,
# and a target variable like 'Loan_Status' (e.g., 0 for rejected, 1 for approved).
df = pd.read_csv('loan-predictA.csv')

# 2. Data Preprocessing (Example - you will likely need more extensive preprocessing)
# Handle missing values (e.g., fill with mode or mean)
# Encode categorical variables (e.g., one-hot encoding for 'Gender', 'Married', 'Education', etc.)
# For simplicity, let's assume numerical features and 'Credit_History' are already in suitable format.
# Example: filling missing 'LoanAmount' with its mean
df['loan_amount'].fillna(df['loan_amount'].mean(), inplace=True)
# Example: filling missing 'Credit_History' with its mode
df['credit_history'].fillna(df['credit_history'].mode()[0], inplace=True)

# Convert categorical features to numerical using one-hot encoding
df = pd.get_dummies(df, columns=['gender', 'education', 'self_employed', 'property_area'], drop_first=True)


# 3. Define features (X) and target (y)
X = df.drop('loan_status', axis=1) # Features
y = df['loan_status'] # Target variable

# 4. Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Model Training (using Logistic Regression as an example)
model = LogisticRegression(solver='liblinear', random_state=42) # 'liblinear' solver is good for small datasets
model.fit(X_train, y_train)

# 6. Model Evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")

# 7. Make Predictions on New Data
# Create a sample new applicant's data (ensure it has the same features as X_train)
# Remember to apply the same preprocessing steps to new data as you did to the training data.
new_applicant_data = pd.DataFrame({
    'applicant_income': [60000000],
    'coapplicant_income': [1000000],
    'loan_amount': [15000],
    'loan_amount_term': [360],
    'credit_history': [0],
    'gender': [1], # If 'Gender' was one-hot encoded
    'married_status': [1], # If 'Married' was one-hot encoded
    'education': [0], # If 'Education' was one-hot encoded
    'self_employed': [0], # If 'Self_Employed' was one-hot encoded
    'property_area': [1], # If 'Property_Area' was one-hot encoded
    'loan_status': [0] # If 'Property_Area' was one-hot encoded
})

# Ensure the columns in new_applicant_data match the columns used for training
# You might need to reorder columns or add missing dummy columns with 0
missing_cols = set(X.columns) - set(new_applicant_data.columns)
for c in missing_cols:
    new_applicant_data[c] = 0
new_applicant_data = new_applicant_data[X.columns] # Ensure column order is consistent

prediction = model.predict(new_applicant_data)

if prediction[0] == 1:
    print("Loan is likely to be approved.")
else:
    print("Loan is likely to be rejected.")