from src.load_data import load_dataset
from src.preprocess import preprocess_data
from src.train_model import train_models
from src.evaluate import evaluate_models

def main():
    try:
        df = load_dataset("data/dataset.csv")
        print("Dataset:\n", df)

        X_train, X_test, y_train, y_test = preprocess_data(df)

        models = train_models(X_train, y_train)

        evaluate_models(models, X_test, y_test)

        print("\nAll outputs saved in 'output/' folder")

    except Exception as e:
        print("Error:", e)

if __name__ == "__main__":
    main()