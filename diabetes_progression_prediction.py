import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)



# 1. LOAD THE DATASET


print("1. LOADING DATASET")


diabetes = load_diabetes()

df = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
df["target"] = diabetes.target

print(f"Shape: {df.shape}")
print("\nFirst 5 rows:")
print(df.head())

print("\nFeature descriptions (sklearn provides these 10 pre-processed columns):")
print(" age, sex, bmi, bp (blood pressure), s1-s6 (six blood serum measurements)")



# 2. EXPLORATORY DATA ANALYSIS (EDA)


print("2. EXPLORATORY DATA ANALYSIS")


print("\nData types & non-null counts:")
print(df.info())

print("\nSummary statistics:")
print(df.describe())

print("\nMissing values per column:")
print(df.isnull().sum())


plt.figure()
sns.histplot(df["target"], kde=True, color="steelblue")
plt.title("Distribution of Disease Progression (Target)")
plt.xlabel("Disease Progression Score")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()


fig, axes = plt.subplots(3, 4, figsize=(16, 10))
axes = axes.flatten()
for i, col in enumerate(df.columns[:-1]):
    sns.histplot(df[col], kde=True, ax=axes[i], color="darkorange")
    axes[i].set_title(col)
for j in range(len(df.columns) - 1, len(axes)):
    fig.delaxes(axes[j])
plt.tight_layout()
plt.show()



# 3. FEATURE CORRELATIONS


print("3. FEATURE CORRELATIONS")


corr_matrix = df.corr()
print("\nCorrelation with target (sorted):")
print(corr_matrix["target"].sort_values(ascending=False))

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", square=True)
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.show()



# 4. TRAIN A LINEAR REGRESSION MODEL


print("4. TRAINING LINEAR REGRESSION MODEL")


X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nModel trained successfully.")
print(f"Intercept: {model.intercept_:.3f}")



# 5. EVALUATE THE MODEL: R², MAE, RMSE


print("5. MODEL EVALUATION")


r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"R² Score : {r2:.4f}")
print(f"MAE      : {mae:.4f}")
print(f"RMSE     : {rmse:.4f}")



# 6. IDENTIFY THE MOST INFLUENTIAL FEATURES


print("6. MOST INFLUENTIAL FEATURES")


coef_df = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})
coef_df["Abs_Coefficient"] = coef_df["Coefficient"].abs()
coef_df = coef_df.sort_values(by="Abs_Coefficient", ascending=False).reset_index(drop=True)

print(coef_df[["Feature", "Coefficient"]])

plt.figure()
sns.barplot(
    data=coef_df, x="Coefficient", y="Feature",
    hue="Feature", palette="viridis", legend=False
)
plt.title("Feature Importance (Linear Regression Coefficients)")
plt.xlabel("Coefficient Value")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()



# 7. COMPARE ACTUAL VS PREDICTED VALUES


print("7. ACTUAL VS PREDICTED VALUES")


results_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred,
    "Difference": y_test.values - y_pred
})
print(results_df.head(10))

# Scatter plot: Actual vs Predicted
plt.figure()
plt.scatter(y_test, y_pred, alpha=0.6, color="teal", edgecolor="k")
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--", lw=2, label="Perfect Prediction"
)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Actual vs Predicted: Disease Progression")
plt.legend()
plt.tight_layout()
plt.show()

# Residual plot
plt.figure()
residuals = y_test.values - y_pred
plt.scatter(y_pred, residuals, alpha=0.6, color="purple", edgecolor="k")
plt.axhline(y=0, color="r", linestyle="--", lw=2)
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.tight_layout()
plt.show()


