import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# 1. Load the dataset
# Ensure dataset.csv is in the same folder as this script
try:
    df = pd.read_csv('dataset.csv')
except FileNotFoundError:
    print("Error: 'dataset.csv' not found. Please ensure the file is in the project folder.")
    exit()

# 2. Define features and target
# Based on your CSV: 'price' is the target.
features = ['make', 'model', 'year', 'mileage', 'fuel', 'transmission', 'body']
target = 'price'

# Drop rows where the target (price) is missing or zero (cleaning data)
df = df.dropna(subset=[target])
df = df[df[target] > 0]

X = df[features]
y = df[target]

# 3. Preprocessing
# Categorical features need encoding; Numerical features need scaling and imputing
categorical_features = ['make', 'model', 'fuel', 'transmission', 'body']
numeric_features = ['year', 'mileage']

# Preprocessing for numerical data: Fill missing with median and scale
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Preprocessing for categorical data: Fill missing with 'missing' and encode
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Combine preprocessing steps
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# 4. Create and Train the Model Pipeline
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training model... please wait.")
model_pipeline.fit(X_train, y_train)

# 5. Save the Model
joblib.dump(model_pipeline, 'vehicle_price_model.pkl')
print("Success: Model trained and saved as 'vehicle_price_model.pkl'!")

# Optional: Print accuracy score
score = model_pipeline.score(X_test, y_test)
print(f"Model R^2 Accuracy: {score:.4f}")