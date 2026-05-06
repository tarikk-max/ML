# =============================================================================
# Predicting Solar Energy Potential Using Machine Learning
# Aswan Weather Dataset — Full Pipeline (Final Revised Edition)
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from scipy import stats
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score,
                             confusion_matrix, classification_report)


# =============================================================================
1. LOAD DATASET
# =============================================================================
df = pd.read_csv('aswan_weather.csv')

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Shape: {df.shape}")
print(df.head())

# =============================================================================
# 2. STATISTICAL ANALYSIS
# =============================================================================
print("\n" + "=" * 60)
print("DESCRIPTIVE STATISTICS")
print("=" * 60)
print(df.describe())

print("\nSkewness:")
print(df.skew(numeric_only=True))

# Shapiro-Wilk Normality Test
solar_col = df.columns[df.columns.str.contains('Solar', case=False)][0]
stat, p_value = stats.shapiro(df[solar_col].dropna())
print(f"\nShapiro-Wilk Normality Test on {solar_col}:")
print(f"Test Statistic: {stat:.4f}, p-value: {p_value:.6e}")
if p_value < 0.05:
    print("Conclusion: The Solar PV distribution is NOT normally distributed (reject H0).")
else:
    print("Conclusion: The Solar PV distribution is normally distributed (fail to reject H0).")

# =============================================================================
# 3. TARGET VARIABLE PREPARATION
# =============================================================================
print("\n" + "=" * 60)
print("TARGET PREPARATION")
print("=" * 60)

# Create balanced Low / Medium / High classes (~33% each)
df['Solar_Class'] = pd.qcut(df[solar_col], q=3, labels=['Low', 'Medium', 'High'])

# Label Encoding
le = LabelEncoder()
df['Solar_Class_Encoded'] = le.fit_transform(df['Solar_Class'])
class_names = le.classes_
print(f"Class mapping: {dict(zip(class_names, le.transform(class_names)))}")

# =============================================================================
# 4. TRAIN/TEST SPLIT
# =============================================================================
feature_cols = ['AvgTemperture', 'DewPoint', 'Humidity', 'Wind', 'Pressure']
available_features = [c for c in feature_cols if c in df.columns]

X = df[available_features].values
y = df['Solar_Class_Encoded'].values

# Split FIRST, before any imputation or scaling to prevent data leakage
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\nTrain size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

# =============================================================================
# 5. CORRELATION HEATMAP & ANOVA (EXPLORATORY)
# =============================================================================
print("\n" + "=" * 60)
print("EXPLORATORY DATA ANALYSIS (CORRELATION & ANOVA)")
print("=" * 60)

# Pearson Correlation Heatmap
plt.figure(figsize=(10, 8))
corr_data = df[available_features + [solar_col]].corr()
sns.heatmap(corr_data, annot=True, fmt='.2f', cmap='coolwarm', center=0, linewidths=0.5)
plt.title('Pearson Correlation Heatmap — Aswan Weather Features')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=150)
plt.show()

# One-Way ANOVA
print("ONE-WAY ANOVA — FEATURE SIGNIFICANCE PER CLASS")
df_temp = df.copy()
df_temp['Solar_Class'] = df['Solar_Class'].astype(str)

for feat in available_features:
    groups = [df_temp[df_temp['Solar_Class'] == cls][feat].dropna().values for cls in ['Low', 'Medium', 'High']]
    f_stat, p_val = stats.f_oneway(*groups)
    sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else ""))
    print(f"  {feat:<20} F={f_stat:8.3f}  p={p_val:.6e}  {sig}")

# =============================================================================
# 6. LDA — DIMENSIONALITY REDUCTION + VISUALIZATION
# =============================================================================
print("\n" + "=" * 60)
print("LDA — FEATURE REDUCTION TO 2 COMPONENTS")
print("=" * 60)

# Note: We create a temporary processed dataset here purely for visual dimensionality reduction.
# This specific object is NOT used for model training or cross-validation.
viz_pipeline = Pipeline(steps=[('imputer', SimpleImputer(strategy='mean')), ('scaler', StandardScaler())])
X_train_viz = viz_pipeline.fit_transform(X_train)

lda_viz = LinearDiscriminantAnalysis(n_components=2)
X_lda = lda_viz.fit_transform(X_train_viz, y_train)

print(f"Explained variance ratio: {lda_viz.explained_variance_ratio_}")
print(f"LD1 accounts for: {lda_viz.explained_variance_ratio_[0]*100:.1f}% of variance")

plt.figure(figsize=(9, 6))
colors = {0: 'red', 1: 'orange', 2: 'green'}
for cls_idx, cls_name in enumerate(class_names):
    mask = y_train == cls_idx
    plt.scatter(X_lda[mask, 0], X_lda[mask, 1], label=cls_name, alpha=0.7,
                color=colors[cls_idx], edgecolors='k', linewidths=0.3)
plt.xlabel('LD1')
plt.ylabel('LD2')
plt.title('LDA Projection — Class Separability (Training Set)')
plt.legend()
plt.tight_layout()
plt.savefig('lda_projection.png', dpi=150)
plt.show()

# =============================================================================
# 7. CLASSIFICATION WITH CROSS-VALIDATION PIPELINES
# =============================================================================
classifiers = {
    'LDA': LinearDiscriminantAnalysis(),
    'Gaussian NB': GaussianNB(),
    'KNN (k=5)': KNeighborsClassifier(n_neighbors=5),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'MLP Classifier': MLPClassifier(hidden_layer_sizes=(100, 50), activation='relu', max_iter=500, random_state=42)
}

results = {}
cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n" + "=" * 60)
print("CLASSIFICATION & CROSS-VALIDATION RESULTS")
print("=" * 60)

for name, clf in classifiers.items():
    # Build a FRESH pipeline for every model to completely eliminate state-leakage across CV folds
    model_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler()),
        ('classifier', clf)
    ])
    
    # Cross-Validation
    cv_scores = cross_val_score(model_pipeline, X_train, y_train, cv=cv_strategy, scoring='accuracy')
    
    # Fit final model on full training set
    model_pipeline.fit(X_train, y_train)
    y_pred = model_pipeline.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average='macro') 
    cm  = confusion_matrix(y_test, y_pred)
    
    results[name] = {'accuracy': acc, 'f1': f1, 'cm': cm, 'y_pred': y_pred}
    
    print(f"\n--- {name} ---")
    print(f"  CV Mean Accuracy : {cv_scores.mean()*100:.1f}% (+/- {cv_scores.std()*100:.1f}%)")
    print(f"  Test Set Accuracy: {acc*100:.1f}%")
    print(f"  Test Set F1-Score: {f1:.4f}")

# =============================================================================
# 8. CONFUSION MATRIX — BEST MODEL (MLP)
# =============================================================================
best_cm = results['MLP Classifier']['cm']

plt.figure(figsize=(7, 5))
sns.heatmap(best_cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix — MLP Classifier (Best Model)')
plt.tight_layout()
plt.savefig('confusion_matrix_mlp.png', dpi=150)
plt.show()

print("\nDetailed Classification Report — MLP:")
print(classification_report(y_test, results['MLP Classifier']['y_pred'], target_names=class_names))

# =============================================================================
# 9. MODEL COMPARISON BAR CHART
# =============================================================================
model_names = list(results.keys())
accuracies  = [results[m]['accuracy'] * 100 for m in model_names]
f1_scores   = [results[m]['f1'] for m in model_names]

x = np.arange(len(model_names))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 6))
bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy (%)', color='steelblue')
bars2 = ax.bar(x + width/2, [f * 100 for f in f1_scores], width, label='F1-Score (%)', color='coral')

ax.set_xlabel('Model')
ax.set_ylabel('Score (%)')
ax.set_title('Model Comparison — Accuracy vs F1-Score')
ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=20, ha='right')
ax.legend()
ax.set_ylim(0, 100)

for bar in bars1:
    ax.annotate(f'{bar.get_height():.1f}',
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3), textcoords='offset points', ha='center', fontsize=8)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150)
plt.show()

print("\n" + "=" * 60)
print("PIPELINE COMPLETE")
print("=" * 60)