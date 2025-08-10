# train_multi_city_models.py (Updated for smaller model size)

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
import joblib
import json
from clean_data import clean_unified_data

# Load and clean the data
df = clean_unified_data('India_House_Prices.csv')

CITIES = ['Bangalore', 'Chennai', 'Delhi', 'Hyderabad', 'Kolkata', 'Mumbai']

# --- CHANGE: Reduced the search range to create smaller models ---
param_dist = {
    'n_estimators': [50, 100, 150],           # Reduced max number of trees
    'max_features': ['sqrt', 'log2'],
    'max_depth': [10, 15, 20, None],          # Reduced max depth options
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

for city in CITIES:
    print(f"--- Processing and training for {city} ---")
    
    df_city = df[df['City'] == city].copy()
    
    location_stats = df_city['Location'].value_counts(ascending=False)
    locations_less_than_10 = location_stats[location_stats <= 10]
    df_city['Location'] = df_city['Location'].apply(lambda x: 'other' if x in locations_less_than_10 else x)
    
    dummies = pd.get_dummies(df_city.Location)
    df_city = pd.concat([df_city.drop('Location', axis='columns'), dummies], axis='columns')
    
    X = df_city.drop(['Price', 'City'], axis='columns')
    y = df_city['Price']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    rf = RandomForestRegressor(random_state=42)
    rf_random_search = RandomizedSearchCV(estimator=rf, 
                                          param_distributions=param_dist, 
                                          n_iter=10,
                                          cv=3,
                                          verbose=1,
                                          random_state=42, 
                                          n_jobs=-1) 

    print(f"Running RandomizedSearch for {city}...")
    rf_random_search.fit(X_train, y_train)

    model = rf_random_search.best_estimator_
    
    print(f"Best parameters found for {city}: {rf_random_search.best_params_}")
    print(f"Tuned model for {city} has R^2 score: {model.score(X_test, y_test):.2f}")
    
    city_name_lower = city.lower()
    joblib.dump(model, f'{city_name_lower}_model.pkl')
    
    columns_data = {'columns': list(X.columns)}
    with open(f'{city_name_lower}_columns.json', 'w') as f:
        json.dump(columns_data, f)

print("\nAll models have been tuned and re-trained successfully! ✅")