import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

# ==========================================
# 1. Generate Mock Spotify Data
# ==========================================
# In a real scenario, you would load this from a CSV or the Spotify API
def generate_mock_data(n_samples=1000):
    np.random.seed(42)
    
    # Create "Pop" songs (High energy, high danceability)
    pop_songs = pd.DataFrame({
        'danceability': np.random.uniform(0.6, 0.9, n_samples // 2),
        'energy': np.random.uniform(0.6, 0.9, n_samples // 2),
        'acousticness': np.random.uniform(0.0, 0.3, n_samples // 2),
        'valence': np.random.uniform(0.5, 0.9, n_samples // 2),
        'tempo': np.random.uniform(100, 140, n_samples // 2),
        'genre': 'Pop'
    })
    
    # Create "Classical" songs (Low energy, high acousticness)
    classical_songs = pd.DataFrame({
        'danceability': np.random.uniform(0.1, 0.4, n_samples // 2),
        'energy': np.random.uniform(0.0, 0.4, n_samples // 2),
        'acousticness': np.random.uniform(0.7, 0.99, n_samples // 2),
        'valence': np.random.uniform(0.0, 0.4, n_samples // 2),
        'tempo': np.random.uniform(60, 100, n_samples // 2),
        'genre': 'Classical'
    })
    
    return pd.concat([pop_songs, classical_songs]).sample(frac=1).reset_index(drop=True)

# Load the data
df = generate_mock_data()
print(f"Dataset Shape: {df.shape}")
print(df.head())
print("-" * 30)

# ==========================================
# 2. Preprocessing
# ==========================================
# Features (X) and Target (y)
features = ['danceability', 'energy', 'acousticness', 'valence', 'tempo']
X = df[features]
y = df['genre']

# Split into Training and Testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# 3. Train the Model
# ==========================================
# We use Random Forest as it handles complex audio features well
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# ==========================================
# 4. Evaluation
# ==========================================
y_pred = clf.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ==========================================
# 5. Test with a New (Fake) Song
# ==========================================
# Let's predict a new song with: High Danceability (0.85), High Energy (0.75)
new_song = pd.DataFrame([[0.85, 0.75, 0.1, 0.8, 128]], columns=features)
prediction = clf.predict(new_song)

print(f"Prediction for new song: The model thinks this is **{prediction[0]}**")

# Optional: Visualize Feature Importance
plt.figure(figsize=(8, 5))
sns.barplot(x=clf.feature_importances_, y=features)
plt.title("Which Audio Features Matter Most?")
plt.show()