from unittest.mock import MagicMock
import sys
sys.modules["xgboost"] = MagicMock()

from flask import Flask
import dash
from dash_bootstrap_components.themes import BOOTSTRAP, FLATLY

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from explainerdashboard import (
    ClassifierExplainer,
    RegressionExplainer,
    ExplainerDashboard
)
from explainerdashboard.datasets import *

from index_layout import index_layout, register_callbacks
from custom import CustomModelTab, CustomPredictionsTab

app = Flask(__name__)

# ---------------- CLASSIFIER ----------------
X_train, y_train, X_test, y_test = titanic_survive()
clf = RandomForestClassifier(n_estimators=50, max_depth=5).fit(X_train, y_train)

clas_explainer = ClassifierExplainer(
    clf,
    X_test,
    y_test,
    cats=["Sex", "Deck", "Embarked"],
    descriptions=feature_descriptions,
    labels=["Not survived", "Survived"],
    shap=False,                 # 🔥 FINAL FIX
    shap_interaction=False
)

clas_dashboard = ExplainerDashboard(
    clas_explainer,
    title="Classifier Explainer: Titanic Survival",
    server=app,
    url_base_pathname="/classifier/",
    header_hide_selector=True
)

# ---------------- REGRESSION ----------------
X_train, y_train, X_test, y_test = titanic_fare()
reg = RandomForestRegressor(n_estimators=50, max_depth=5).fit(X_train, y_train)

reg_explainer = RegressionExplainer(
    reg,
    X_test,
    y_test,
    cats=["Sex", "Deck", "Embarked"],
    descriptions=feature_descriptions,
    units="$"
)

reg_dashboard = ExplainerDashboard(
    reg_explainer,
    title="Regression Explainer: Ticket Fare",
    server=app,
    url_base_pathname="/regression/"
)

# ---------------- MULTICLASS ----------------
X_train, y_train, X_test, y_test = titanic_embarked()
multi = RandomForestClassifier(n_estimators=50, max_depth=5).fit(X_train, y_train)

multi_explainer = ClassifierExplainer(
    multi,
    X_test,
    y_test,
    cats=["Sex", "Deck"],
    descriptions=feature_descriptions,
    labels=["Queenstown", "Southampton", "Cherbourg"],
    shap=False,                 # 🔥 FINAL FIX
    shap_interaction=False
)

multi_dashboard = ExplainerDashboard(
    multi_explainer,
    title="Multiclass Explainer: Departure Port",
    server=app,
    url_base_pathname="/multiclass/"
)

# ---------------- CUSTOM ----------------
custom_dashboard = ExplainerDashboard(
    clas_explainer,
    [CustomModelTab, CustomPredictionsTab],
    title="Titanic Explainer",
    bootstrap=FLATLY,
    server=app,
    url_base_pathname="/custom/"
)

# ---------------- INDEX ----------------
index_app = dash.Dash(
    __name__,
    server=app,
    url_base_pathname="/",
    external_stylesheets=[BOOTSTRAP]
)

index_app.title = "EXAI"
index_app.layout = index_layout
register_callbacks(index_app)

@app.route("/")
def index():
    return index_app.index()
