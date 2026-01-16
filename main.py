import sys
import warnings
from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.models import get_models
from src.evaluation import evaluate_model, show_comparison

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

def main():
    print("Starting Student Depression Analysis Project...")

    # 1. Load Data
    data = load_data()

    # 2. Preprocess
    X_train, X_test, y_train, y_test = preprocess_data(data)

    # 3. Get Models
    models = get_models()

    # 4. Train and Evaluate Loop
    results = {}

    for name, model in models.items():
        try:
            acc = evaluate_model(model, X_train, y_train, X_test, y_test, model_name=name)
            results[name] = acc
        except Exception as e:
            print(f"Error training {name}: {e}")
            results[name] = 0.0

    # 5. Compare
    comparison_df = show_comparison(results)

if __name__ == "__main__":
    main()

