"""
train_model.py
================
End-to-End training script for the Medical Insurance Cost Prediction project.

Steps performed:
1. Load dataset
2. Clean data (duplicates, missing values, dtypes)
3. Exploratory visualizations (heatmap, pairplot, distribution, boxplot)
4. Build preprocessing pipeline (ColumnTransformer: StandardScaler + OneHotEncoder)
5. Train & compare multiple regression models
6. Hyperparameter tuning (GridSearchCV) for tree-based models
7. Evaluate all models (R2, MAE, RMSE) and pick the best
8. Generate Actual vs Predicted, Residual, and Feature Importance plots
9. Save the best model and the preprocessor with joblib
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# ---------------------------------------------------------------
# Setup
# ---------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

DATA_PATH = os.path.join(BASE_DIR, "insurance.csv")
RANDOM_STATE = 42

sns.set_style("whitegrid")
plt.rcParams["figure.autolayout"] = True

NUMERIC_FEATURES = ["age", "bmi", "children"]
CATEGORICAL_FEATURES = ["sex", "smoker", "region"]
TARGET = "charges"


def load_and_clean_data():
    print("=" * 60)
    print("STEP 1: Loading & Cleaning Data")
    print("=" * 60)

    df = pd.read_csv(DATA_PATH)
    print(f"Initial shape: {df.shape}")

    # Handle duplicates
    dup_count = df.duplicated().sum()
    print(f"Duplicate rows found: {dup_count}")
    if dup_count > 0:
        df = df.drop_duplicates()
        print(f"Shape after removing duplicates: {df.shape}")

    # Handle missing values
    missing = df.isnull().sum()
    print("Missing values per column:")
    print(missing)
    if df.isnull().sum().sum() > 0:
        for col in NUMERIC_FEATURES:
            if df[col].isnull().sum() > 0:
                df[col] = df[col].fillna(df[col].median())
        for col in CATEGORICAL_FEATURES:
            if df[col].isnull().sum() > 0:
                df[col] = df[col].fillna(df[col].mode()[0])
        print("Missing values handled (numeric->median, categorical->mode).")
    else:
        print("No missing values found.")

    # Fix data types
    df["age"] = df["age"].astype(int)
    df["children"] = df["children"].astype(int)
    df["bmi"] = df["bmi"].astype(float)
    df["charges"] = df["charges"].astype(float)
    df["sex"] = df["sex"].astype(str).str.lower().str.strip()
    df["smoker"] = df["smoker"].astype(str).str.lower().str.strip()
    df["region"] = df["region"].astype(str).str.lower().str.strip()

    print("Data types after cleaning:")
    print(df.dtypes)
    print("Cleaning complete.\n")
    return df


def generate_visualizations(df):
    print("=" * 60)
    print("STEP 2: Generating Exploratory Visualizations")
    print("=" * 60)

    # Correlation Heatmap (numeric columns only, plus one-hot smoker for insight)
    plt.figure(figsize=(8, 6))
    corr_df = df.copy()
    corr_df["smoker_flag"] = (corr_df["smoker"] == "yes").astype(int)
    corr_cols = ["age", "bmi", "children", "smoker_flag", "charges"]
    corr = corr_df[corr_cols].corr()
    sns.heatmap(corr, annot=True, cmap="Blues", fmt=".2f", linewidths=0.5)
    plt.title("Correlation Heatmap")
    plt.savefig(os.path.join(PLOTS_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close()
    print("Saved: correlation_heatmap.png")

    # Pair Plot
    pair_df = df[["age", "bmi", "children", "charges", "smoker"]]
    pp = sns.pairplot(pair_df, hue="smoker", palette="Blues_d", corner=True)
    pp.fig.suptitle("Pair Plot of Numeric Features", y=1.02)
    pp.savefig(os.path.join(PLOTS_DIR, "pair_plot.png"), dpi=150)
    plt.close("all")
    print("Saved: pair_plot.png")

    # Distribution Plot (target)
    plt.figure(figsize=(8, 5))
    sns.histplot(df["charges"], kde=True, color="#1d4ed8")
    plt.title("Distribution of Medical Insurance Charges")
    plt.xlabel("Charges")
    plt.savefig(os.path.join(PLOTS_DIR, "distribution_plot.png"), dpi=150)
    plt.close()
    print("Saved: distribution_plot.png")

    # Box Plot (charges by smoker status)
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="smoker", y="charges", palette="Blues")
    plt.title("Charges Distribution by Smoking Status")
    plt.savefig(os.path.join(PLOTS_DIR, "box_plot.png"), dpi=150)
    plt.close()
    print("Saved: box_plot.png\n")


def build_preprocessor():
    numeric_pipeline = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])
    return preprocessor


def get_models_and_params():
    """Return base models plus hyperparameter grids for tunable models."""
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(random_state=RANDOM_STATE),
        "Lasso Regression": Lasso(random_state=RANDOM_STATE, max_iter=5000),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBRegressor(random_state=RANDOM_STATE, verbosity=0)

    param_grids = {
        "Decision Tree": {
            "model__max_depth": [3, 5, 7, 10, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
        },
        "Random Forest": {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [None, 5, 10, 15],
            "model__min_samples_split": [2, 5, 10],
        },
        "Gradient Boosting": {
            "model__n_estimators": [100, 200, 300],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__max_depth": [2, 3, 4],
        },
    }

    return models, param_grids


def evaluate(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return r2, mae, rmse


def train_and_compare_models(X_train, X_test, y_train, y_test, preprocessor):
    print("=" * 60)
    print("STEP 3: Training & Comparing Models")
    print("=" * 60)

    models, param_grids = get_models_and_params()
    results = []
    fitted_pipelines = {}

    for name, model in models.items():
        pipe = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ])

        if name in param_grids:
            print(f"\n>>> Hyperparameter tuning for {name} (GridSearchCV)...")
            grid = GridSearchCV(
                pipe,
                param_grid=param_grids[name],
                cv=5,
                scoring="r2",
                n_jobs=-1,
            )
            grid.fit(X_train, y_train)
            best_pipe = grid.best_estimator_
            print(f"Best params for {name}: {grid.best_params_}")
        else:
            print(f"\n>>> Training {name}...")
            best_pipe = pipe.fit(X_train, y_train)

        y_pred = best_pipe.predict(X_test)
        r2, mae, rmse = evaluate(y_test, y_pred)

        results.append({"Model": name, "R2 Score": r2, "MAE": mae, "RMSE": rmse})
        fitted_pipelines[name] = best_pipe

        print(f"{name} -> R2: {r2:.4f} | MAE: {mae:.2f} | RMSE: {rmse:.2f}")

    results_df = pd.DataFrame(results).sort_values(by="R2 Score", ascending=False).reset_index(drop=True)
    print("\n" + "=" * 60)
    print("MODEL COMPARISON RESULTS (sorted by R2 Score)")
    print("=" * 60)
    print(results_df.to_string(index=False))

    results_df.to_csv(os.path.join(BASE_DIR, "model_comparison_results.csv"), index=False)

    best_model_name = results_df.iloc[0]["Model"]
    best_pipeline = fitted_pipelines[best_model_name]
    print(f"\nBest Model Selected: {best_model_name}")

    return best_model_name, best_pipeline, results_df, y_test


def generate_result_visualizations(best_model_name, best_pipeline, X_test, y_test):
    print("\n" + "=" * 60)
    print("STEP 4: Generating Result Visualizations")
    print("=" * 60)

    y_pred = best_pipeline.predict(X_test)

    # Actual vs Predicted
    plt.figure(figsize=(7, 7))
    plt.scatter(y_test, y_pred, alpha=0.6, color="#2563eb", edgecolor="white")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    plt.plot(lims, lims, "--", color="red", linewidth=2)
    plt.xlabel("Actual Charges")
    plt.ylabel("Predicted Charges")
    plt.title(f"Actual vs Predicted Charges ({best_model_name})")
    plt.savefig(os.path.join(PLOTS_DIR, "actual_vs_predicted.png"), dpi=150)
    plt.close()
    print("Saved: actual_vs_predicted.png")

    # Residual Plot
    residuals = y_test - y_pred
    plt.figure(figsize=(8, 5))
    sns.scatterplot(x=y_pred, y=residuals, alpha=0.6, color="#1e40af")
    plt.axhline(0, color="red", linestyle="--", linewidth=2)
    plt.xlabel("Predicted Charges")
    plt.ylabel("Residuals")
    plt.title(f"Residual Plot ({best_model_name})")
    plt.savefig(os.path.join(PLOTS_DIR, "residual_plot.png"), dpi=150)
    plt.close()
    print("Saved: residual_plot.png")

    # Feature Importance (only for tree-based models)
    model = best_pipeline.named_steps["model"]
    preprocessor = best_pipeline.named_steps["preprocessor"]

    if hasattr(model, "feature_importances_"):
        cat_encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        cat_feature_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))
        all_feature_names = NUMERIC_FEATURES + cat_feature_names

        importances = model.feature_importances_
        imp_df = pd.DataFrame({
            "Feature": all_feature_names,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False)

        plt.figure(figsize=(8, 6))
        sns.barplot(data=imp_df, x="Importance", y="Feature", palette="Blues_r")
        plt.title(f"Feature Importance ({best_model_name})")
        plt.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"), dpi=150)
        plt.close()
        print("Saved: feature_importance.png")
    elif hasattr(model, "coef_"):
        cat_encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        cat_feature_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))
        all_feature_names = NUMERIC_FEATURES + cat_feature_names

        coefs = model.coef_
        imp_df = pd.DataFrame({
            "Feature": all_feature_names,
            "Importance": np.abs(coefs)
        }).sort_values(by="Importance", ascending=False)

        plt.figure(figsize=(8, 6))
        sns.barplot(data=imp_df, x="Importance", y="Feature", palette="Blues_r")
        plt.title(f"Feature Importance / |Coefficients| ({best_model_name})")
        plt.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"), dpi=150)
        plt.close()
        print("Saved: feature_importance.png")
    else:
        print("Feature importance not available for this model type.")


def save_artifacts(best_pipeline, best_model_name):
    print("\n" + "=" * 60)
    print("STEP 5: Saving Model Artifacts")
    print("=" * 60)

    # Save the full pipeline (preprocessor + model) as model.pkl for easy inference
    model_path = os.path.join(BASE_DIR, "model.pkl")
    joblib.dump(best_pipeline, model_path)
    print(f"Saved full pipeline to: {model_path}")

    # Also save just the preprocessor separately, as requested
    preprocessor_path = os.path.join(BASE_DIR, "preprocessor.pkl")
    joblib.dump(best_pipeline.named_steps["preprocessor"], preprocessor_path)
    print(f"Saved preprocessor to: {preprocessor_path}")

    with open(os.path.join(BASE_DIR, "best_model_info.txt"), "w") as f:
        f.write(f"Best Model: {best_model_name}\n")
    print(f"Best model info saved. Best Model: {best_model_name}")


def main():
    df = load_and_clean_data()
    generate_visualizations(df)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor()

    best_model_name, best_pipeline, results_df, y_test_out = train_and_compare_models(
        X_train, X_test, y_train, y_test, preprocessor
    )

    generate_result_visualizations(best_model_name, best_pipeline, X_test, y_test)
    save_artifacts(best_pipeline, best_model_name)

    print("\n" + "=" * 60)
    print("TRAINING PIPELINE COMPLETE")
    print("=" * 60)
    print(f"Best Model: {best_model_name}")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
