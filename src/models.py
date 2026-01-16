from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

def get_models():
    """
    Returns a dictionary of models to train.
    """

    # 1. Logistic Regression
    # Notebook used default then max_iter=1000. Using safer max_iter.
    logreg = LogisticRegression(max_iter=1000, random_state=42)

    # 2. KNN
    # Notebook optimized this to 5
    knn = KNeighborsClassifier(n_neighbors=5)

    # 3. Random Forest
    # Notebook: n_estimators=20, random_state=12, max_depth=7
    rf = RandomForestClassifier(n_estimators=20, random_state=12, max_depth=7)

    # 4. XGBoost
    # Using the better hyperparameters identified in previous investigation
    xgb = XGBClassifier(
        learning_rate=0.05,
        n_estimators=300,
        max_depth=6,
        gamma=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        seed=27,
        use_label_encoder=False,
        eval_metric='logloss'
    )

    # 5. Decision Tree
    # Notebook: criterion='entropy', random_state=0, max_depth=6
    dt = DecisionTreeClassifier(criterion='entropy', random_state=0, max_depth=6)

    # 6. Stacking Classifier
    # Notebook used [logreg, knn, naiveBayes, xgb, randomForest, decTree]
    # Final estimator was KNN
    estimators = [
        ('logreg', logreg),
        ('knn', knn),
        ('xgb', xgb),
        ('randomForest', rf),
        ('decTree', dt)
    ]

    stacking = StackingClassifier(
        estimators=estimators,
        final_estimator=KNeighborsClassifier(n_neighbors=20),
        cv=5
    )

    models = {
        "Logistic Regression": logreg,
        "K-Nearest Neighbors": knn,
        "Random Forest": rf,
        "XGBoost": xgb,
        "Decision Tree": dt,
        "Stacking Classifier": stacking
    }

    return models

