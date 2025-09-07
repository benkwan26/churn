import joblib
import matplotlib.pyplot as plt
import pandas as pd
import warnings

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings('ignore')

# LOAD AND PROCESS
df = pd.read_csv('data/customer_churn_data.csv')
df['InternetService'] = df['InternetService'].fillna('')

numeric_columns_data = df.select_dtypes(include=['number'])
print(numeric_columns_data.corr())

# DATA ANALYSIS
df['Churn'].value_counts().plot(kind='pie')
plt.title('Churn (Yes/No)')
plt.ylabel('')
plt.show()

print(df.groupby('Churn')['MonthlyCharges'].mean())
print(df.groupby(['Churn', 'Gender'])['MonthlyCharges'].mean())
print(df.groupby('Churn')['Tenure'].mean())
print(df.groupby('Churn')['Age'].mean())

df.groupby('ContractType')['MonthlyCharges'].mean().plot(kind='bar')
plt.title("Average Price Per Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Mean Price")
plt.show()

plt.hist(df['MonthlyCharges'])
plt.title("Monthly Charges Distribution")
plt.xlabel("Charge")
plt.ylabel("Count")
plt.show()

plt.hist(df['Tenure'])
plt.title("Tenure Distribution")
plt.xlabel("Tenure")
plt.ylabel("Count")
plt.show()

# FEATURE ENGINEERING
y = df[['Churn']]
y['Churn'] = y['Churn'].apply(lambda x: True if x == "Yes" else False)
X = pd.get_dummies(df[['Age', 'Gender', 'Tenure', 'MonthlyCharges']])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)

joblib.dump(scaler, 'models/scaler.pkl')

X_test = scaler.fit_transform(X_test)

# MODELLING
def model_performance(predictions):
    print(f"Accuracy score: {accuracy_score(y_test, predictions):.2%}")

log_model = LogisticRegression()
log_model.fit(X_train, y_train)
y_pred = log_model.predict(X_test)
model_performance(y_pred)

param_grid = {
    'n_neighbors': [3, 5, 7, 9],
    'weights': ['uniform', 'distance']
}
gridkn = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5)
gridkn.fit(X_train, y_train)
y_pred = gridkn.predict(X_test)
model_performance(y_pred)

param_grid = {
    'C': [0.01, 0.1, 0.5, 1],
    'kernel': ['linear', 'rbf', 'poly']
}
gridsvc = GridSearchCV(SVC(), param_grid, cv=5)
gridsvc.fit(X_train, y_train)
y_pred = gridsvc.predict(X_test)
model_performance(y_pred)

param_grid = {
    'criterion': ['gini', 'entropy'],
    'splitter': ['best', 'random'],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}
grid_tree = GridSearchCV(DecisionTreeClassifier(), param_grid, cv=5)
grid_tree.fit(X_train, y_train)
y_pred = grid_tree.predict(X_test)
model_performance(y_pred)

param_grid = {
    'n_estimators': [4, 8, 16, 32, 64],
    'max_features': [1, 2, 3],
    'bootstrap': [True, False]
}
grid_rfc = GridSearchCV(RandomForestClassifier(), param_grid, cv=5)
grid_rfc.fit(X_train, y_train)
y_pred = grid_rfc.predict(X_test)
model_performance(y_pred)

joblib.dump(gridsvc.best_estimator_, 'models/model.pkl')