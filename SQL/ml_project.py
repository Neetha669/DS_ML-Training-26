from sklearn.linear_model import LinearRegression
import pandas as pd
# pyrefly: ignore [missing-import]
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.model_selection import train_test_split
import os

try:
    # pyrefly: ignore [missing-import]
    from category_encoders import TargetEncoder
except ImportError:
    TargetEncoder = None
    print("Warning: category_encoders is not installed. Target Encoding will be skipped.")


def main():

    file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train.csv")

    if not os.path.exists(file_path):
        print("Error: train.csv not found!")
        return

    df = pd.read_csv(file_path)

    print(f"Loading dataset successfully. Rows:{df.shape[0]}, Features:{df.shape[1]}\n")

    # ---------------- Missing Value Handling ----------------
    print("Handling missing data")
    print("Artificially creating some 'Hits' (H) data to demonstrate filling")

    df["H"] = pd.to_numeric(df["H"], errors="coerce")

    df.loc[0:25, "H"] = np.nan

    imputer = SimpleImputer(strategy="median")
    df["H"] = imputer.fit_transform(df[["H"]]).ravel()

    print(f"Imputation complete. 'Hits'(H) now has {df['H'].isnull().sum()} missing values")

    # ---------------- Log Transformation ----------------
    print("Evaluating the skewness of the Runs(R) distribution...")

    df["R"] = pd.to_numeric(df["R"], errors="coerce")
    df["R"] = imputer.fit_transform(df[["R"]]).ravel()

    df["LogRuns"] = np.log1p(df["R"])

    print(f"Log Transformation applied. New skewness: {df['LogRuns'].skew():.2f}\n")

    # ---------------- Target Encoding ----------------
    #high cardinality
    df["Team_ID"] = ["Team_" + str(np.random.randint(1, 150))
    for _ in range(len(df))]

    if TargetEncoder is not None:

        print("Applying Target Encoder")

        encoder = TargetEncoder()

        df["Team_ID_Encoded"] = encoder.fit_transform(
            df["Team_ID"], df["W"]
        )

    else:
        print("Category Encoders not installed")

    # ---------------- Feature Selection ----------------

    features_to_test = ["R", "HR", "SO", "SB"]

    # Convert every column to numeric
    for col in features_to_test:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["W"] = pd.to_numeric(df["W"], errors="coerce")

    # Remove rows containing invalid values
    df = df.dropna(subset=features_to_test + ["W"])

    X_features = df[features_to_test]
    y_target = df["W"]

    selector = SelectKBest(score_func=mutual_info_regression, k=2)

    selector.fit(X_features, y_target)

    best_features = X_features.columns[selector.get_support()].tolist()

    print("\nBest Features Selected:")
    print(best_features)

    # ---------------- Splitting Data----------------
    X=df[best_features]
    Y=df["W"]

    X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)
    
    print(f"Training Data size:{X_train.shape}")
    print(f"Testing Data size:{Y_test.shape}")

    #---------------Training model-------------------
    model=LinearRegression()
    model.fit(X_train,Y_train)

    predictions=model.predict(X_test)
    print(predictions)

    actual_wins=Y_test.head(3).values
    predicted_wins=predictions[:3]
    for i in range(3):
        predicted=round(predicted_wins[i])
        actual=actual_wins[i]
        difference=abs(actual-predicted)
        print(f"Model Gussed:{predicted}")
        print(f"Real Answer:{actual}")
        print(f"Difference:{difference}")

if __name__ == "__main__":
    main()