import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.feature_selection import SelectFromModel
import pickle

# Load your training data
data = pd.read_csv('parkinsons.csv')

# Drop the 'name' column as it's not needed for training
data = data.drop(columns=['name'])

# Define your feature matrix (X) and target vector (y)
X = data.drop(columns=['status'])  # Features
y = data['status']  # Target

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature selection
selector = SelectFromModel(RandomForestClassifier(random_state=42))
selector.fit(X_train, y_train)
X_train_selected = selector.transform(X_train)
X_test_selected = selector.transform(X_test)

# Initialize model
model = RandomForestClassifier(random_state=42)

# Hyperparameter tuning using GridSearchCV
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5, 10],
    'max_features': ['auto', 'sqrt', 'log2']
}

grid_search = GridSearchCV(model, param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train_selected, y_train)

# Best model from grid search
best_model = grid_search.best_estimator_

# Evaluate the model using cross-validation
scores = cross_val_score(best_model, X_train_selected, y_train, cv=5)
print("Cross-validation scores:", scores)
print("Mean cross-validation score:", scores.mean())

# Fit the best model
best_model.fit(X_train_selected, y_train)

# Save the model
with open('model.pkl', 'wb') as file:
    pickle.dump(best_model, file)

print("Model trained and saved successfully.")


