# Mock xgboost (not used but required by dtreeviz)
from unittest.mock import MagicMock
import sys
sys.modules["xgboost"] = MagicMock()

from flask import Flask
import dash
from dash_bootstrap_components.themes import FLATLY, BOOTSTRAP

from explainerdashboard import *
from explainerdashboard.datasets import *
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from index_layout import index_layout, register_callbacks
from custom import CustomModelTab, CustomPredictionsTab


# --------------------
# Flask server
# --------------------
app = Flask(__name__)
server = app   # 🔥 REQUIRED for gunicorn


# --------------------
# CLASSIFIER
# --------------------
X_train, y_train, X_test, y_test = titanic_survive()
clf_model = RandomForestClassifier(n_estimators=50, max_depth=5).fit(X_train, y_train)

clas_explainer = ClassifierExplainer(
    clf_model,
    X_test,
    y_test,
    cats=["Sex", "Deck", "Embarked"],
    descriptions=feature_descriptions,
    labels=["Not survived", "Survived"],
    model_output="logodds",   # 🔥 CRITICAL FIX
)


# --------------------
# REGRESSION
# --------------------
X_train, y_train, X_test, y_test = titanic_fare()
reg_model = RandomForestRegressor(n_estimators=50, max_depth=5).fit(X_train, y_train)

reg_explainer = RegressionExplainer(
    reg_model,
    X_test,
    y_test,
    cats=["Sex", "Deck", "Embarked"],
    descriptions=feature_descriptions,
    units="$",
)


# --------------------
# MULTICLASS
# --------------------
X_train, y_train, X_test, y_test = titanic_embarked()
multi_model = RandomForestClassifier(n_estimators=50, max_depth=5).fit(X_train, y_train)

multi_explainer = ClassifierExplainer(
    multi_model,
    X_test,
    y_test,
    cats=["Sex", "Deck"],
    descriptions=feature_descriptions,
    labels=["Queenstown", "Southampton", "Cherbourg"],
    model_output="logodds",
)




# --------------------
# DASHBOARDS
# --------------------
clas_dash = ExplainerDashboard(
    clas_explainer,
    tabs=[
        "model_summary",
        "importances",
        "contributions",
        "whatif",
        "predictions",
        "individual_predictions",
    ],
    title="Classifier Explainer: Predicting survival on the Titanic",
    server=app,
    url_base_pathname="/classifier/",
    header_hide_selector=True,
)


reg_dash = ExplainerDashboard(
    reg_explainer,
    title="Regression Explainer: Predicting ticket fare",
    server=app,
    url_base_pathname="/regression/",
)

multi_dash = ExplainerDashboard(
    multi_explainer,
    tabs=[
        "model_summary",
        "importances",
        "contributions",
        "whatif",
        "predictions",
        "individual_predictions",
    ],
    title="Multiclass Explainer: Predicting departure port",
    server=app,
    url_base_pathname="/multiclass/",
)



custom_dash = ExplainerDashboard(
    clas_explainer,
    [CustomModelTab, CustomPredictionsTab],
    title="Titanic Explainer",
    header_hide_selector=True,
    bootstrap=FLATLY,
    server=app,
    url_base_pathname="/custom/",
)

simple_clf_dash = ExplainerDashboard(
    clas_explainer,
    title="Simplified Classifier Dashboard",
    simple=True,
    server=app,
    url_base_pathname="/simple_classifier/",
)

simple_reg_dash = ExplainerDashboard(
    reg_explainer,
    title="Simplified Regression Dashboard",
    simple=True,
    server=app,
    url_base_pathname="/simple_regression/",
)


# --------------------
# INDEX DASH
# --------------------
index_app = dash.Dash(
    __name__,
    server=app,
    url_base_pathname="/",
    external_stylesheets=[BOOTSTRAP],
)

index_app.title = "EXAI"
index_app.layout = index_layout
register_callbacks(index_app)


# --------------------
# ROUTES
# --------------------
@app.route("/")
def index():
    return index_app.index()

@app.route("/classifier")
def classifier():
    return clas_dash.app.index()

@app.route("/regression")
def regression():
    return reg_dash.app.index()

@app.route("/multiclass")
def multiclass():
    return multi_dash.app.index()

@app.route("/custom")
def custom():
    return custom_dash.app.index()

@app.route("/simple_classifier")
def simple_classifier():
    return simple_clf_dash.app.index()

@app.route("/simple_regression")
def simple_regression():
    return simple_reg_dash.app.index()
