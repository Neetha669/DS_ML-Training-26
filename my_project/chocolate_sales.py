import pandas as pd
# pyrefly: ignore [missing-import]
import numpy as np
import os

from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

try:
    # pyrefly: ignore [missing-import]
    from category_encoders import TargetEncoder
except ImportError:
    TargetEncoder = None
    print("Warning: category_encoders not installed. Target Encoding skipped.")


def main():

    # ---------------- Load Dataset ----------------

    file_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "Chocolate_Sales.csv"
    )

    if not os.path.exists(file_path):
        print("Error: Chocolate_Sales.csv not found!")
        return

    df = pd.read_csv(file_path)

    print(f"Dataset Loaded Successfully")
    print(f"Rows : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}\n")

    # ---------------- Convert Numeric Columns ----------------

    numeric_cols = [
        "Marketing_Spend",
        "Price_per_Box",
        "Boxes_Shipped",
        "Discount_Pct",
        "Amount"
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # ---------------- Missing Value Handling ----------------

    print("Handling Missing Values")

    df.loc[0:15, "Marketing_Spend"] = np.nan

    imputer = SimpleImputer(strategy="median")

    df["Marketing_Spend"] = imputer.fit_transform(
        df[["Marketing_Spend"]]
    ).ravel()

    df["Amount"] = imputer.fit_transform(
        df[["Amount"]]
    ).ravel()

    print("Missing values handled successfully.\n")

    # ---------------- Log Transformation ----------------

    print("Applying Log Transformation")

    df["Log_Amount"] = np.log1p(df["Amount"])

    print("Log Transformation Completed")
    print(f"Skewness : {df['Log_Amount'].skew():.2f}\n")

    # ---------------- Target Encoding ----------------

    if TargetEncoder is not None:

        print("Applying Target Encoding")

        encoder = TargetEncoder()

        df["Product_Encoded"] = encoder.fit_transform(
            df[["Product"]],
            df["Amount"]
        )

    else:
        print("Target Encoder not installed.\n")

    # ---------------- Feature Selection ----------------

    print("Selecting Best Features")

    features = [
        "Price_per_Box",
        "Marketing_Spend",
        "Boxes_Shipped",
        "Discount_Pct"
    ]

    # Convert to numeric
    for col in features:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")

    # Fill missing values in all feature columns
    feature_imputer = SimpleImputer(strategy="median")

    df[features] = feature_imputer.fit_transform(df[features])

    # Fill missing values in target column
    df["Amount"] = SimpleImputer(strategy="median").fit_transform(
        df[["Amount"]]
    ).ravel()

    # Remove any remaining missing values
    df = df.dropna(subset=features + ["Amount"])

    X_features = df[features]
    y = df["Amount"]

    selector = SelectKBest(
        score_func=mutual_info_regression,
        k=2
    )

    selector.fit(X_features, y)

    best_features = X_features.columns[
        selector.get_support()
    ].tolist()

    print("Best Features Selected:")
    print(best_features)
    # ---------------- Train Test Split ----------------

    X = df[best_features]
    Y = df["Amount"]

    X_train, X_test, Y_train, Y_test = train_test_split(
        X,
        Y,
        test_size=0.20,
        random_state=42
    )

    print(f"\nTraining Data : {X_train.shape}")
    print(f"Testing Data : {X_test.shape}")

    # ---------------- Linear Regression ----------------

    print("\nTraining Linear Regression Model")

    model = LinearRegression()

    model.fit(X_train, Y_train)

    predictions = model.predict(X_test)

    print("\nFirst 5 Predictions")

    for i in range(5):

        predicted = round(predictions[i], 2)
        actual = round(Y_test.iloc[i], 2)

        print(f"\nRecord {i+1}")
        print(f"Predicted Amount : {predicted}")
        print(f"Actual Amount    : {actual}")
        print(f"Difference       : {abs(actual-predicted):.2f}")


if __name__ == "__main__":
    main()