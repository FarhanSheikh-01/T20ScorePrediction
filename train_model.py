import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
r2_score,
mean_absolute_error,
mean_squared_error
)

# =====================================

# LOAD DATA

# =====================================

df = pd.read_csv("newplayer.csv")

# =====================================

# CLEAN DATA

# =====================================

df["Opposition"] = (
df["Opposition"]
.str.replace("v ", "", regex=False)
)

df.dropna(inplace=True)

df = df[df["Overs"] >= 5]

# =====================================

# KEEP IMPORTANT COLUMNS

# =====================================

data = df[
[
"Player",
"Opposition",
"BF",
"Overs",
"Runs"
]
].copy()

# =====================================

# FEATURES & TARGET

# =====================================

X = data.drop("Runs", axis=1)

y = data["Runs"]

# =====================================

# TRAIN TEST SPLIT

# =====================================

X_train, X_test, y_train, y_test = train_test_split(
X,
y,
test_size=0.20,
random_state=42
)

# =====================================

# PREPROCESSOR

# =====================================

categorical_features = [
"Player",
"Opposition"
]

preprocessor = ColumnTransformer(
transformers=[
(
"cat",
OneHotEncoder(
handle_unknown="ignore"
),
categorical_features
)
],
remainder="passthrough"
)

# =====================================

# PIPELINE

# =====================================

pipeline = Pipeline(
steps=[
(
"preprocessor",
preprocessor
),
(
"model",
RandomForestRegressor(
n_estimators=200,
max_depth=15,
min_samples_split=5,
min_samples_leaf=2,
random_state=42,
n_jobs=-1
)
)
]
)

# =====================================

# TRAIN

# =====================================

pipeline.fit(
X_train,
y_train
)

# =====================================

# PREDICTION

# =====================================

predictions = pipeline.predict(
X_test
)

# =====================================

# METRICS

# =====================================

r2 = r2_score(
y_test,
predictions
)

mae = mean_absolute_error(
y_test,
predictions
)

rmse = mean_squared_error(
y_test,
predictions
) ** 0.5

print("\nMODEL PERFORMANCE")
print("-" * 30)
print(f"R2 Score : {r2:.4f}")
print(f"MAE      : {mae:.2f}")
print(f"RMSE     : {rmse:.2f}")

# =====================================

# FEATURE IMPORTANCE

# =====================================

feature_names = (
pipeline
.named_steps["preprocessor"]
.get_feature_names_out()
)

importances = (
pipeline
.named_steps["model"]
.feature_importances_
)

importance_df = pd.DataFrame(
{
"Feature": feature_names,
"Importance": importances
}
)

importance_df = (
importance_df
.sort_values(
by="Importance",
ascending=False
)
)

# =====================================

# SAVE FILES

# =====================================

joblib.dump(
pipeline,
"cricket_pipeline.joblib"
)

joblib.dump(
importance_df,
"feature_importance.joblib"
)

joblib.dump(
{
"r2": r2,
"mae": mae,
"rmse": rmse
},
"metrics.joblib"
)

print("\nPipeline Saved Successfully")
