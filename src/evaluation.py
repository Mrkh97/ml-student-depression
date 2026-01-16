import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

def evaluate_model(model, X_train, y_train, X_test, y_test, model_name="Model"):
    """
    Trains, predicts, and prints evaluation metrics for a single model.
    Returns: accuracy (float)
    """
    print(f"\n{'='*10} Training {model_name} {'='*10}")

    # Train
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    class_report = classification_report(y_test, y_pred)

    # Print results
    print(f"Accuracy: {acc*100:.2f}%")
    print("Confusion Matrix:")
    print(conf_matrix)
    print("Classification Report:")
    print(class_report)

    return acc

def show_comparison(results):
    """
    Input: dictionary {'Model Name': accuracy_float}
    Prints/returns a DataFrame comparing models.
    """
    df = pd.DataFrame(list(results.items()), columns=['Model', 'Accuracy'])
    df['Accuracy (%)'] = df['Accuracy'] * 100
    df = df.sort_values(by='Accuracy', ascending=False).reset_index(drop=True)

    print("\n" + "#"*30)
    print("FINAL MODEL COMPARISON")
    print("#"*30)
    print(df[['Model', 'Accuracy (%)']])

    return df

