import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ... rest of the code

# ==========================================
# 1. Load the Prepared Dataset
# ==========================================
print("Loading GNB-ready dataset...")
df = pd.read_csv('GNB_Ready_BrighterTime_Data.csv')

# ==========================================
# 2. Define Features (X) and Target (y)
# ==========================================
# Independent variables: How long they've been awake, and the room lighting
X = df[['time_awake', 'ambient_light_log']]

# Dependent variable: The binary impairment classification we built
y = df['cognitive_state']

# ==========================================
# 3. Train / Test Split
# ==========================================
# We split the data: 80% to train the algorithm, 20% to test its accuracy.
# random_state=42 ensures your professor gets the exact same results if they run your code.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training records: {len(X_train)} | Testing records: {len(X_test)}\n")

# ==========================================
# 4. Initialize and Train Gaussian Naive Bayes
# ==========================================
gnb = GaussianNB()

# The model learns the statistical relationship between light, wakefulness, and impairment
gnb.fit(X_train, y_train)

# ==========================================
# 5. Make Predictions and Evaluate
# ==========================================
# Now we ask the model to predict the outcomes for the 20% of data it hasn't seen
y_pred = gnb.predict(X_test)

print("--- MODEL EVALUATION METRICS ---")
print(f"Overall Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=['0 (Optimal)', '1 (Impaired)']))

print("Confusion Matrix:")
# Top row: True 0s. Bottom row: True 1s.
print(confusion_matrix(y_test, y_pred))

# ==========================================
# 6. Hypothesis Testing: Perceived vs Actual Gap
# ==========================================
print("\n--- CRITICAL PROJECT FINDING ---")
# Attach predictions back to the test set features to analyze KSS scores
test_results = X_test.copy()
test_results['Actual_State'] = y_test
test_results['Predicted_State'] = y_pred
# Retrieve the kss_score from the original dataframe using the index
test_results['kss_score'] = df.loc[X_test.index, 'kss_score']

# Find the dangerous gap: Model correctly identifies impairment, 
# but the user reported feeling relatively alert (KSS score of 5 or lower)
unaware_fatigue = test_results[(test_results['Predicted_State'] == 1) & 
                               (test_results['Actual_State'] == 1) & 
                               (test_results['kss_score'] <= 5)]

total_impaired = len(test_results[test_results['Actual_State'] == 1])
blind_spot_percentage = (len(unaware_fatigue) / total_impaired) * 100 if total_impaired > 0 else 0

print(f"Total verified impaired instances in test set: {total_impaired}")
print(f"Instances where users were impaired but felt 'alert' (KSS <= 5): {len(unaware_fatigue)}")
print(f"Percentage of impaired users suffering from self-assessment failure: {blind_spot_percentage:.2f}%")
print("Conclusion: Self-reported fatigue is an insufficient safeguard for graveyard shift workers.")