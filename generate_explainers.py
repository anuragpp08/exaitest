from pathlib import Path
from joblib import dump

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from explainerdashboard import (
    ClassifierExplainer,
    RegressionExplainer,
    ExplainerDashboard,
)
from explainerdashboard.datasets import *


# --------------------
# Create models folder
# --------------------
models_dir = Path("models")
models_dir.mkdir(exist_ok=True)

print("Generating Titanic models and explainers")


# --------------------
# CLASSIFIER
# --------------------
print("Training classifier model")
X_train, y_train, X_test, y_test = titanic_survive()

clf_model = RandomForestClassifier(
    n_estimators=50, max_depth=5
).fit(X_train, y_train)

dump(clf_model, models_dir / "clf_model.joblib")

clas_explainer = ClassifierExplainer(
    clf_model,
    X_test,
    y_test,
    cats=["Sex", "Deck", "Embarked"],
    descriptions=feature_descriptions,
    labels=["Not survived", "Survived"],
)

_ = ExplainerDashboard(clas_explainer)


# --------------------
# REGRESSION
# --------------------
print("Training regression model")
X_train, y_train, X_test, y_test = titanic_fare()

reg_model = RandomForestRegressor(
    n_estimators=50, max_depth=5
).fit(X_train, y_train)

dump(reg_model, models_dir / "reg_model.joblib")

reg_explainer = RegressionExplainer(
    reg_model,
    X_test,
    y_test,
    cats=["Sex", "Deck", "Embarked"],
    descriptions=feature_descriptions,
    units="$",
)

_ = ExplainerDashboard(reg_explainer)


# --------------------
# MULTICLASS
# --------------------
print("Training multiclass model")
X_train, y_train, X_test, y_test = titanic_embarked()

multi_model = RandomForestClassifier(
    n_estimators=50, max_depth=5
).fit(X_train, y_train)

dump(multi_model, models_dir / "multi_model.joblib")

multi_explainer = ClassifierExplainer(
    multi_model,
    X_test,
    y_test,
    cats=["Sex", "Deck"],
    descriptions=feature_descriptions,
    labels=["Queenstown", "Southampton", "Cherbourg"],
)

_ = ExplainerDashboard(multi_explainer)
