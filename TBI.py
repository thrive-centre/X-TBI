#!/usr/bin/env python
# coding: utf-8

# DATA

# In[39]:


import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
import random
import math
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# Classifiers used
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
features_l = {
    "Daley(2022)": [
    "GCSM0",
    "gender",
    "Hb",
    "pupil",
    "age",
    "INR",
    "1st BS",
    "IVH",
    "Shift",
    "SAH",
    "EDH",
    "SDH",
    "BSFx",
    "GCS",
    "Plt",
    "HCO3",
    "PH",
    "PCO2",
    "Be",
    "SPB on Adm",
    "SO2",
    "PTT",
    "mechanism"
  ],
   " Güler(2009)": [
    "GCSM0",
    "GCS",
    "age",
    "gender",
    "SPB on Adm"
  ],
    "Abujaber(2020)":[
    "age",
    "HTN",
    "DM",
    "SPB on Adm",
    "Shift",
    "SDH",
    "CVA/CVD",
    "EDH",
    "SAH",
    "ICH",
    "maxilo",
    "Pneumo",
    "GCS",
    "TXA",
    "mechanism"
  ],
    "Mekkodathil(2023)": [
    "age",
    "pupil",
    "Cisterns",
    "INR",
    "1st BS",
    "IVH",
    "SAH",
    "EDH",
    "SDH",
    "ICP-M",
    "GCS",
    "mechanism",
    "HCO3",
    "PTT",
    "Hb"
  ], "Lu(2015)": [
    "age",
    "pupil",
    "1st BS",
    "SAH",
    "EDH",
    "SDH",
    "gender",
    "WBC",
    "HTN",
    "DM",
    "GCS"
  ] ,
    "Dijkland(2021)": [
    "GCSM0",
    "pupil",
    "age",
    "Marshall",
    "Cisterns",
    "1st BS",
    "Shift",
    "SAH",
    "AVG BS",
    "EDH",
    "SPB on Adm",
    "GCS",
    "Plt",
    "Hb",
    "PTT"
  ] ,
    "Pourahmad(2016)": [
    "age",
    "pupil",
    "PO2",
    "PCO2",
    "PH",
    "Be",
    "ICH",
    "IVH",
    "SAH",
    "SDH",
    "BSFx",
    "DSFx",
    "Pneumo",
    "Shift",
    "gender",
    "GCS",
    "mechanism"
  ]
 ,
  "Reynolds(2011)": [
    "age",
    "pupil",
    "Marshall",
    "Cisterns",
    "1st BS",
    "SAH",
    "EDH",
    "Shift",
    "GCS",
    "GCSM0",
    "SPB on Adm",
    "Hb"
  ] ,
    "Rughani(2010)": [
    "age",
    "gender",
    "GCS",
    "GCSM0",
    "SPB on Adm"
  ] ,
    "Khalili(2023)": [
    "GCSM0",
    "pupil",
    "age",
    "Marshall",
    "Cisterns",
    "DC",
    "INR",
    "1st BS",
    "IVH",
    "Shift",
    "SAH",
    "EDH",
    "Hb",
    "SDH",
    "ICH",
    "TXA",
    "Addiction",
    "BSFx",
    "mechanism",
    "Fib level",
    "HTN",
    "DM",
    "CVA/CVD"
  ] ,
    "Liu (2024)": [
    "age",
    "pupil",
    "INR",
    "1st BS",
    "IVH",
    "SAH",
    "EDH",
    "SDH",
    "BSFx",
    "HTN",
    "DM",
    "GCS",
    "gender",
    "Plt",
    "RBC",
    "WBC",
    "PTT",
    "Fib level",
    "SPB on Adm",
    "Hb"
  ] ,
    "Shi(2013)": [
    "age",
    "gender",
    "Hos LOS"
  ] ,
  "Rostami": [
    "age",
    "gender",
    "mechanism",
    "pupil",
    "GCSM0",
    "Marshall",
    "GCS"
  ],
 "Clinical Opinion (Primary)": [
    "age",
    "GCSM0",
    "pupil",
    "INR",
    "Plt",
    "Rotterdam",
    "Shift",
    "Cisterns",
    "EDH",
    "SPB on Adm",
    "1st BS",
    "SDH",
    "Be",
    "Hct",
    "SAH",
    "IVH"
 ],
     "Clinical Opinion (Primary + Secondary)": [
    "age",
    "GCSM0",
    "pupil",
    "INR",
    "Plt",
    "Rotterdam",
    "Shift",
    "Cisterns",
    "EDH",
    "SPB on Adm",
    "1st BS",
    "SDH",
    "Be",
    "Hct",
    "SAH",
    "IVH",
    "DC",
    "ICU LOS",
    "ICP-M"
 ] ,
    "Clinical Opinion (Primary + Secondary + Mild )": [
    "age",
    "GCSM0",
    "pupil",
    "INR",
    "Plt",
    "Rotterdam",
    "Shift",
    "Cisterns",
    "EDH",
    "SPB on Adm",
    "1st BS",
    "SDH",
    "Be",
    "Hct",
    "SAH",
    "IVH",
    "DC",
    "ICU LOS",
    "ICP-M",
    "GCS",
    "Marshall",
    "ICH",
    "Fib level",
    "WBC",
    "gender",
    "AVG BS",
    "PTT",
    "PH"
 ]
}
import json
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
import json
with open('gose.json', 'r', encoding='utf-8') as f:
    feature_map = json.load(f)
genetic = feature_map['NeuralNetwork:ga']
gray_wolf = feature_map['GradientBoost:grey_wolf']
bayes = feature_map['GradientBoost:bayes']
whale = feature_map['GradientBoost:whale']
file_path = 'TBI_MA_processed.xlsx'
df = pd.read_excel(file_path)
y = df['fGOSE_5class']
X = df.drop(['GOSE_5class', 'fGOSE_5class', 'F-GOSE', 'GOSE0', 'ID'], axis=1)
#y_bin = (y == 1).astype(int)
# Encode labels
le = LabelEncoder()
#y_enc = le.fit_transform(y_bin)
y_enc = le.fit_transform(y)
# Scale features
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# Split into train and test (no SMOTE)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

# ----- Define classifiers -----
classifiers = {
    'DecisionTree': DecisionTreeClassifier(),
    'GradientBoost': GradientBoostingClassifier(),
    'KNN5': KNeighborsClassifier(n_neighbors=5),
    'KNN6': KNeighborsClassifier(n_neighbors=6),
    'NaiveBayes': GaussianNB(),
    'NeuralNetwork': MLPClassifier(max_iter=500),
    'RandomForest': RandomForestClassifier(),
    'RuleInduction': DecisionTreeClassifier()  # proxy
}
classes = [i for i in classifiers]
papers = [i for i in features_l]

# ----- Compute test set scores -----
test_results = pd.DataFrame(0.0, index=papers, columns=classes)
for i in classes:
    for j in papers:
        features = features_l.get(j, [])
        if not features:
            continue
        clf = classifiers[i]
        clf.fit(X_train[features], y_train)
        test_results.loc[j, i] = clf.score(X_test[features], y_test)
#test_results.to_csv('test_dead_compare.csv')
test_results


# Come here

# In[83]:


import json
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
import json
with open('gose.json', 'r', encoding='utf-8') as f:
    feature_map = json.load(f)
genetic = feature_map['NeuralNetwork:ga']
gray_wolf = feature_map['GradientBoost:grey_wolf']
bayes = feature_map['GradientBoost:bayes']
whale = feature_map['GradientBoost:whale']
file_path = 'TBI_MA_processed.xlsx'
df = pd.read_excel(file_path)
y = df['fGOSE_5class']
X = df.drop(['GOSE_5class', 'fGOSE_5class', 'F-GOSE', 'GOSE0', 'ID'], axis=1)
y_bin = (y == 1).astype(int)
# Encode labels
le = LabelEncoder()
y_enc = le.fit_transform(y)

# Scale features
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# Split into train and test (no SMOTE)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

# ----- Define classifiers -----
classifiers = {
    'DecisionTree': DecisionTreeClassifier(),
    'GradientBoost': GradientBoostingClassifier(),
    'KNN5': KNeighborsClassifier(n_neighbors=5),
    'KNN6': KNeighborsClassifier(n_neighbors=6),
    'NaiveBayes': GaussianNB(),
    'NeuralNetwork': MLPClassifier(max_iter=500),
    'RandomForest': RandomForestClassifier(),
    'RuleInduction': DecisionTreeClassifier()  # proxy
}
classes = [i for i in classifiers]
pp_name = {"genetic":genetic,"gray_wolf":gray_wolf,"bayes":bayes,"whale":whale}

# ----- Compute test set scores -----
test_results = pd.DataFrame(0.0, index=pp_name, columns=classes)
for i in classes:
    for j in pp_name:
        features = pp_name[j]
        if not features:
            continue
        clf = classifiers[i]
        clf.fit(X_train[features], y_train)
        test_results.loc[j, i] = clf.score(X_test[features], y_test)
test_results


# In[84]:


import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, auc
from sklearn.preprocessing import label_binarize
import scienceplots


# ----- ROC & AUC analysis (multiclass, one-vs-rest) -----
plt.style.use('default')
plt.style.use(['science','ieee','no-latex'])
# Number of classes (from your label encoder)
n_classes = len(le.classes_)

# Binarize y_test for ROC curves
y_test_bin = label_binarize(y_test, classes=range(n_classes))

# DataFrames to store AUC values (for your tables)
auc_macro = pd.DataFrame(index=pp_name, columns=classes, dtype=float)
auc_micro = pd.DataFrame(index=pp_name, columns=classes, dtype=float)

# Compute AUC for each classifier / feature-set combination
for clf_name, clf in classifiers.items():
    for fs_name, features in pp_name.items():
        if not features:
            continue

        # Fit model
        clf.fit(X_train[features], y_train)

        # Need predicted probabilities for ROC/AUC
        if hasattr(clf, "predict_proba"):
            y_score = clf.predict_proba(X_test[features])
        else:
            # Fallback: use decision_function if available
            if hasattr(clf, "decision_function"):
                y_score = clf.decision_function(X_test[features])
            else:
                # Skip if we cannot get scores
                continue

        # Macro and micro AUC (multiclass, one-vs-rest)
        auc_macro.loc[fs_name, clf_name] = roc_auc_score(
            y_test, y_score, multi_class="ovr", average="macro"
        )
        auc_micro.loc[fs_name, clf_name] = roc_auc_score(
            y_test, y_score, multi_class="ovr", average="micro"
        )

# At this point:
#   - auc_macro: macro-averaged ROC AUC table
#   - auc_micro: micro-averaged ROC AUC table
# You can export these to Excel/LaTeX/etc.:
# auc_macro.to_excel("auc_macro.xlsx")
# auc_micro.to_excel("auc_micro.xlsx")


# ----- Helper function to plot ROC curves for a selected model -----
# Colorblind-friendly scientific palette (Ok in grayscale too)

def plot_multiclass_roc(clf_name, fs_name):
    """
    Plot one-vs-rest ROC curves (per class + micro-average)
    for a given classifier and feature subset.
    No plot titles (for paper styling).
    """
    features = pp_name[fs_name]
    clf = classifiers[clf_name]

    # Fit on full training set for this feature subset
    clf.fit(X_train[features], y_train)

    if hasattr(clf, "predict_proba"):
        y_score = clf.predict_proba(X_test[features])
    else:
        if hasattr(clf, "decision_function"):
            y_score = clf.decision_function(X_test[features])
        else:
            raise ValueError(f"Classifier {clf_name} has no probability or decision scores.")

    # Binarize labels
    y_test_bin = label_binarize(y_test, classes=range(n_classes))

    fpr = {}
    tpr = {}
    roc_auc = {}

    # Per-class ROC
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Micro-average ROC
    fpr["micro"], tpr["micro"], _ = roc_curve(
        y_test_bin.ravel(), y_score.ravel()
    )
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    plt.figure()

    # Micro-average curve (black, thinner)
    plt.plot(
        fpr["micro"],
        tpr["micro"],
        linewidth=1.5,
        linestyle="-.",
        label=f"micro-average ROC (AUC = {roc_auc['micro']:.3f})"
    )

    # Curves for each class
    for i in range(n_classes):
        class_label = le.inverse_transform([i])[0]
        color = palette[(i + 1) % len(palette)]  # cycle through palette (skip black)
        plt.plot(
            fpr[i],
            tpr[i],
            linewidth=1.2,
            linestyle="-",
            label=f"Class {class_label} (AUC = {roc_auc[i]:.3f})"
        )

    # Chance line (grey, thin, dashed)
    plt.plot([0, 1], [0, 1], linewidth=0.5, color="0.5")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.grid(alpha=0.3)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.legend(
    frameon=True,
    loc='lower right',
    fontsize=6,   # or a number like 7 or 8
    handlelength=0.1,
    borderpad=0.3,
    labelspacing=0.3)
    plt.show()

    
# Example usage (no titles, nice colors):
plot_multiclass_roc("RandomForest", "genetic")
plot_multiclass_roc("RandomForest", "gray_wolf")
plot_multiclass_roc("RandomForest", "bayes")
plot_multiclass_roc("RandomForest", "whale")


# In[87]:


import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, auc

# ---------- Binary split (using y_bin as target) ----------
X_train_bin, X_test_bin, y_train_bin, y_test_bin = train_test_split(
    X_scaled, y_bin, test_size=0.2, random_state=42, stratify=y_bin
)

# ---------- AUC table for binary classification ----------
auc_bin = pd.DataFrame(index=pp_name, columns=classes, dtype=float)

for clf_name, clf in classifiers.items():
    for fs_name, features in pp_name.items():
        if not features:
            continue

        clf.fit(X_train_bin[features], y_train_bin)

        # Probabilities or decision scores
        if hasattr(clf, "predict_proba"):
            # Use probability of positive class (1)
            y_score = clf.predict_proba(X_test_bin[features])[:, 1]
        elif hasattr(clf, "decision_function"):
            y_score = clf.decision_function(X_test_bin[features])
        else:
            # Cannot compute ROC/AUC without a continuous score
            continue

        auc_bin.loc[fs_name, clf_name] = roc_auc_score(y_test_bin, y_score)

# Example export:
# auc_bin.to_excel("auc_binary.xlsx")


# ---------- ROC plotting for binary classification ----------

# Same colorblind-friendly palette as before
palette = [
    "#000000",  # black
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # green
    "#CC79A7",  # reddish purple
    "#F0E442",  # yellow
    "#56B4E9",  # light blue
]

def plot_binary_roc(clf_name, fs_name):
    """
    Plot binary ROC curve for a given classifier and feature subset.
    Uses y_bin as target. No title, thin lines, paper-friendly style.
    """
    features = pp_name[fs_name]
    clf = classifiers[clf_name]

    clf.fit(X_train_bin[features], y_train_bin)

    if hasattr(clf, "predict_proba"):
        y_score = clf.predict_proba(X_test_bin[features])[:, 1]
    elif hasattr(clf, "decision_function"):
        y_score = clf.decision_function(X_test_bin[features])
    else:
        raise ValueError(f"Classifier {clf_name} has no probability or decision scores.")

    fpr, tpr, _ = roc_curve(y_test_bin, y_score)
    roc_auc = auc(fpr, tpr)

    plt.figure()

    # Main ROC curve (thin line)
    plt.plot(
        fpr,
        tpr,
        color=palette[4],
        linewidth=1.5,
        label=f"ROC (AUC = {roc_auc:.3f})"
    )

    # Chance line
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=0.8, color="0.5")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.legend(frameon=False)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

# Example usage:
plot_binary_roc("GradientBoost", "genetic")
plot_binary_roc("GradientBoost", "gray_wolf")
plot_binary_roc("GradientBoost", "bayes")
plot_binary_roc("GradientBoost", "whale")


# In[38]:


import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, auc
from sklearn.model_selection import train_test_split

# ---------- Binary split (if not already done) ----------
X_train_bin, X_test_bin, y_train_bin, y_test_bin = train_test_split(
    X_scaled, y_bin, test_size=0.2, random_state=42, stratify=y_bin
)

# ---------- Colorblind-friendly palette ----------
palette = [
    "#000000",  # black
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # green
    "#CC79A7",  # reddish purple
    "#F0E442",  # yellow
    "#56B4E9",  # light blue
]

# ---------- Function to compare two algorithms ----------
def compare_two_algorithms(clf_name_1, clf_name_2, fs_name):
    """
    Compare two classifiers (by name) on a given feature subset.
    Uses y_bin as target.
    Outputs:
      - A small DataFrame with Accuracy and AUC for each algorithm
      - ROC curves of both algorithms on the same plot
    """
    features = pp_name[fs_name]

    # Prepare results container
    results = []

    plt.figure()

    for idx, clf_name in enumerate([clf_name_1, clf_name_2]):
        clf = classifiers[clf_name]

        # Fit on binary training set
        clf.fit(X_train_bin[features], y_train_bin)

        # Accuracy
        acc = clf.score(X_test_bin[features], y_test_bin)

        # Scores for ROC/AUC
        if hasattr(clf, "predict_proba"):
            y_score = clf.predict_proba(X_test_bin[features])[:, 1]
        elif hasattr(clf, "decision_function"):
            y_score = clf.decision_function(X_test_bin[features])
        else:
            raise ValueError(f"Classifier {clf_name} has no probability or decision scores.")

        # AUC
        auc_val = roc_auc_score(y_test_bin, y_score)

        # Store metrics
        results.append({
            "Algorithm": clf_name,
            "FeatureSet": fs_name,
            "Accuracy": acc,
            "AUC": auc_val
        })

        # ROC curve
        fpr, tpr, _ = roc_curve(y_test_bin, y_score)
        color = palette[idx + 1]  # use two different colors (e.g. blue and vermillion)
        plt.plot(
            fpr,
            tpr,
            color=color,
            linewidth=1.5,
            label=f"{clf_name} (AUC = {auc_val:.3f})"
        )

    # Chance line
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=0.8, color="0.5")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.legend(frameon=False)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Build and return comparison table
    results_df = pd.DataFrame(results).set_index("Algorithm")
    return results_df

# ---------- Example usage ----------
# Compare Gradient Boosting vs Random Forest using the "gray_wolf" feature subset:
# comparison_table = compare_two_algorithms("GradientBoost", "RandomForest", "gray_wolf")
# print(comparison_table)

# Compare Neural Network vs KNN5 using the "genetic" feature subset:
comparison_table = compare_two_algorithms("NeuralNetwork", "KNN5", "genetic")
print(comparison_table)


# In[25]:


auc_micro


# Explainable AI

# In[38]:


import lime
import lime.lime_tabular
from lime import submodular_pick
import json
import pandas as pd
import shap
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import xgboost

# 1) Load your mapping & data
with open('gose.json', 'r', encoding='utf-8') as f:
    feature_map = json.load(f)

df = pd.read_excel('TBI_MA_processed.xlsx')
genetic = feature_map['NeuralNetwork:ga']
gray_wolf = feature_map['GradientBoost:grey_wolf']
bayes = feature_map['GradientBoost:bayes']
whale = feature_map['GradientBoost:whale']
# 2) Prepare X and y (as you did)
y = df['fGOSE_5class']
X = df.drop(['GOSE_5class', 'fGOSE_5class', 'F-GOSE', 'GOSE0', 'ID'], axis=1)

y_bin = (y == 1).astype(int)
# Encode labels
le = LabelEncoder()
y_enc = le.fit_transform(y_bin)

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_enc,
    test_size=0.2,
    random_state=42,
    stratify=y_enc
)

# 3) Fit your RandomForest
model = xgboost.XGBClassifier()
model.fit(X_train[whale], y_train)
# build a Permutation explainer and explain the model predictions on the given dataset
explainer = shap.explainers.Permutation(model.predict_proba, X_train[whale])
shap_values = explainer(X_test[whale])
print("FS1 Dead")
shap_values_d = shap_values[..., 0]
shap.plots.waterfall(shap_values_d[0])
shap.plots.heatmap(shap_values_d)
shap.plots.beeswarm(shap_values_d)
print("FS1 Alive")
shap_values_a = shap_values[..., 1]
shap.plots.waterfall(shap_values_a[0])
shap.plots.heatmap(shap_values_a)
shap.plots.beeswarm(shap_values_a)


# In[30]:


# get just the explanations for the positive class
shap_values = shap_values[..., 0]
shap.plots.waterfall(shap_values[0])
shap.plots.heatmap(shap_values)


# In[25]:


# 1) Create a new Explainer on model.predict_proba
explainer = shap.Explainer(model.predict_proba, X_train)

# 2) Explain your test set: returns an Explanation object
shap_expl = explainer(X_test)
# shap_expl.values.shape == (n_samples, n_classes, n_features)

# 3) Index out the sample & class you want:
#    sample 0, class 1
sample_class1 = shap_expl[0, 1]

# 4) Plot the waterfall directly on that Explanation
shap.plots.waterfall(sample_class1)


# In[29]:


import json
with open('gose.json', 'r', encoding='utf-8') as f:
    feature_map = json.load(f)
genetic = feature_map['NeuralNetwork:ga']
gray_wolf = feature_map['GradientBoost:grey_wolf']
bayes = feature_map['GradientBoost:bayes']
whale = feature_map['GradientBoost:whale']


# In[21]:


feature_map['RandomForest:ga']


# In[2]:


import pandas as pd
file_path = 'TBI_MA_processed.xlsx'
try:
    df = pd.read_excel(file_path)
    print(df.head())
except FileNotFoundError:
    print(f"Error: File not found at {file_path}")
except Exception as e:
    print(f"An error occurred: {e}")


# In[4]:


df.columns


# Preprocessing

# In[19]:


import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
import random
import math
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# Classifiers used
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

class FeatureSelectionPipeline:
    def __init__(self, X: pd.DataFrame, y: pd.Series, classifiers: dict,
                 test_size: float = 0.3, random_state: int = 42):
        """
        X: Data features DataFrame (already preprocessed/drop columns)
        y: target Series
        classifiers: dict mapping name to sklearn-like estimator
        test_size: proportion of data to use as test set
        random_state: seed for reproducibility
        """
        # Encode labels
        self.le = LabelEncoder()
        y_encoded = self.le.fit_transform(y)

        # Normalize features
        self.scaler = StandardScaler()
        X_scaled = pd.DataFrame(self.scaler.fit_transform(X), columns=X.columns)

        # Split into train and test
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X_scaled, y_encoded,
            test_size=test_size,
            random_state=random_state,
            stratify=y_encoded
        )

        # Apply SMOTE to handle imbalance on training data
        smote = SMOTE(random_state=random_state)
        self.X_train, self.y_train = smote.fit_resample(self.X_train, self.y_train)

        self.classifiers = classifiers
        self.n_features = self.X_train.shape[1]

    def _evaluate(self, mask: np.ndarray, clf) -> float:
        # If no features selected, return worst score
        if mask.sum() == 0:
            return 0.0
        # Select features
        X_tr = self.X_train.iloc[:, mask.astype(bool)]
        X_te = self.X_test.iloc[:, mask.astype(bool)]
        # Train and test
        clf.fit(X_tr, self.y_train)
        return clf.score(X_te, self.y_test)

    def ga(self, clf, ngen=100, pop_size=20):
        """Genetic Algorithm-based feature selection"""
        from deap import base, creator, tools
        import random

        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        creator.create("Individual", list, fitness=creator.FitnessMax)

        toolbox = base.Toolbox()
        toolbox.register("attr_bool", random.randint, 0, 1)
        toolbox.register("individual", tools.initRepeat, creator.Individual,
                         toolbox.attr_bool, n=self.n_features)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        toolbox.register("evaluate", lambda ind: (self._evaluate(np.array(ind), clf),))
        toolbox.register("mate", tools.cxTwoPoint)
        toolbox.register("mutate", tools.mutFlipBit, indpb=0.05)
        toolbox.register("select", tools.selTournament, tournsize=3)

        print(f"GA: Starting evolution for {clf.__class__.__name__}")
        pop = toolbox.population(n=pop_size)
        for gen in range(ngen):
            offspring = toolbox.select(pop, len(pop))
            offspring = list(map(toolbox.clone, offspring))
            for child1, child2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < 0.7:
                    toolbox.mate(child1, child2)
                    del child1.fitness.values, child2.fitness.values
            for mutant in offspring:
                if random.random() < 0.2:
                    toolbox.mutate(mutant)
                    del mutant.fitness.values
            invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
            fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit
            pop[:] = offspring
            fits = [ind.fitness.values[0] for ind in pop]
            print(f"GA Generation {gen+1}/{ngen} Best Acc: {max(fits):.4f}")

        best_ind = tools.selBest(pop, 1)[0]
        return np.array(best_ind, dtype=int)

    def pso(self, clf, iters=100, swarm_size=20):
        """PSO-based feature selection"""
        import pyswarms as ps
        print(f"PSO: Starting swarm optimization for {clf.__class__.__name__}")

        def _obj_fn(z):
            return np.array([-self._evaluate((particle > 0.5).astype(int), clf) for particle in z])

        options = {'c1': 0.5, 'c2': 0.3, 'w': 0.9}
        optimizer = ps.single.GlobalBestPSO(n_particles=swarm_size,
                                            dimensions=self.n_features,
                                            options=options)
        best_cost, best_pos = optimizer.optimize(_obj_fn, iters=iters, verbose=False)
        print(f"PSO Finished Best Cost: {best_cost:.4f}")
        return (best_pos > 0.5).astype(int)

    def grey_wolf(self, clf, iters=100, pack_size=20):
        """Grey Wolf Optimizer-based feature selection"""
        print(f"Grey Wolf: Starting optimization for {clf.__class__.__name__}")
        wolves = [np.random.randint(0,2,self.n_features) for _ in range(pack_size)]
        alpha, beta, delta = None, None, None
        for t in range(iters):
            fitnesses = [self._evaluate(w, clf) for w in wolves]
            idx = np.argsort(fitnesses)[::-1]
            alpha, beta, delta = wolves[idx[0]], wolves[idx[1]], wolves[idx[2]]
            a = 2 - t * (2/iters)
            new_wolves = []
            for w in wolves:
                w_new = np.zeros_like(w, dtype=int)
                for i in range(self.n_features):
                    A1 = 2*a*random.random() - a
                    C1 = 2*random.random()
                    D_alpha = abs(C1*alpha[i] - w[i])
                    X1 = alpha[i] - A1*D_alpha
                    A2 = 2*a*random.random() - a
                    C2 = 2*random.random()
                    D_beta = abs(C2*beta[i] - w[i])
                    X2 = beta[i] - A2*D_beta
                    A3 = 2*a*random.random() - a
                    C3 = 2*random.random()
                    D_delta = abs(C3*delta[i] - w[i])
                    X3 = delta[i] - A3*D_delta
                    w_new[i] = 1 if np.mean([X1,X2,X3]) > 0.5 else 0
                new_wolves.append(w_new)
            wolves = new_wolves
            print(f"Grey Wolf Iter {t+1}/{iters} Best Acc: {fitnesses[idx[0]]:.4f}")
        return alpha.astype(int)

    def bayes(self, clf, n_calls=100, init_points=20):
        """Bayesian Optimization for feature selection"""
        from skopt import gp_minimize
        from skopt.space import Integer
        print(f"BayesOpt: Starting Bayesian search for {clf.__class__.__name__}")

        def _obj(params):
            return -self._evaluate(np.array(params), clf)

        space = [Integer(0,1, name=f"f{i}") for i in range(self.n_features)]
        res = gp_minimize(_obj, space, n_calls=n_calls, n_initial_points=init_points, verbose=False)
        best = np.array(res.x)
        best_score = -res.fun
        print(f"BayesOpt Finished Best Acc: {best_score:.4f}")
        return best.astype(int)

    def ant_colony(self, clf, iters=100, n_ants=20):
        """Ant Colony Optimization for feature selection"""
        print(f"Ant Colony: Starting ACO for {clf.__class__.__name__}")
        tau = np.ones(self.n_features)
        rho = 0.1
        best_mask = np.zeros(self.n_features, dtype=int)
        best_score = -np.inf
        for t in range(iters):
            masks = []
            scores = []
            for _ in range(n_ants):
                prob = tau / tau.sum()
                mask = np.random.rand(self.n_features) < prob
                masks.append(mask)
                scores.append(self._evaluate(mask.astype(int), clf))
            idx = np.argmax(scores)
            if scores[idx] > best_score:
                best_score = scores[idx]
                best_mask = masks[idx]
            tau = (1 - rho) * tau
            tau[best_mask.astype(bool)] += rho
            print(f"Ant Colony Iter {t+1}/{iters} Best Acc: {best_score:.4f}")
        return best_mask.astype(int)

    def whale(self, clf, iters=100, n_whales=20):
        """Whale Optimization Algorithm for feature selection"""
        print(f"Whale Optimization: Starting WOA for {clf.__class__.__name__}")
        b = 1
        p = 0.5
        X = np.random.rand(n_whales, self.n_features)
        best_pos = None
        best_score = -np.inf
        for t in range(iters):
            a = 2 - t * (2/iters)
            for i in range(n_whales):
                mask = (X[i] > 0.5).astype(int)
                score = self._evaluate(mask, clf)
                if score > best_score:
                    best_score = score
                    best_pos = X[i].copy()
            for i in range(n_whales):
                r = random.random()
                A = 2 * a * r - a
                C = 2 * random.random()
                if r < p:
                    D = abs(C * best_pos - X[i])
                    X[i] = best_pos - A * D
                else:
                    l = random.uniform(-1,1)
                    D = abs(best_pos - X[i])
                    X[i] = D * math.exp(b * l) * math.cos(2 * math.pi * l) + best_pos
                X[i] = np.clip(X[i], 0, 1)
            print(f"Whale Optimization Iter {t+1}/{iters} Best Acc: {best_score:.4f}")
        return (best_pos > 0.5).astype(int)

    def gradient_descent(self, clf, lr=0.1, epochs=50, eps=1e-2):
        """Gradient Descent-based feature selection via finite differences"""
        print(f"Gradient Descent: Starting GD for {clf.__class__.__name__}")
        w = np.random.rand(self.n_features)
        best_w = w.copy()
        best_score = -np.inf
        for e in range(epochs):
            mask = (w > 0.5).astype(int)
            score = self._evaluate(mask, clf)
            if score > best_score:
                best_score = score
                best_w = w.copy()
            grad = np.zeros(self.n_features)
            for i in range(self.n_features):
                w_eps = w.copy()
                w_eps[i] = np.clip(w_eps[i] + eps, 0, 1)
                mask_eps = (w_eps > 0.5).astype(int)
                score_eps = self._evaluate(mask_eps, clf)
                grad[i] = (score_eps - score) / eps
            w += lr * grad
            w = np.clip(w, 0, 1)
            print(f"Gradient Descent Epoch {e+1}/{epochs} Best Acc: {best_score:.4f}")
        return (best_w > 0.5).astype(int)

    def run(self):
        results = {}
        optimizers = ["ga","pso","grey_wolf","bayes","ant_colony","whale","gradient_descent"]
        for opt in optimizers:
            for name, clf in self.classifiers.items():
                print(f"\n--- Running {opt.upper()} for {name} ---")
                mask = getattr(self, opt)(clf)
                cols = list(self.X_train.columns[mask.astype(bool)])
                print(f"Best selected features for {name} using {opt}: {cols}\n")
                results[(name, opt)] = cols
        return results


# Example usage:
if __name__ == "__main__":
    file_path = 'TBI_MA_processed.xlsx'
    df = pd.read_excel(file_path)
    y = df['GOSE_5class']
    X = df.drop(['GOSE_5class', 'fGOSE_5class', 'F-GOSE', 'GOSE0', 'ID'], axis=1)
    classifiers = classifiers = {
        "RandomForest": RandomForestClassifier(n_estimators=100),
        "RuleInduction": DecisionTreeClassifier(),  # simple rule inducer
        "KNN5": KNeighborsClassifier(n_neighbors=5),
        "KNN6": KNeighborsClassifier(n_neighbors=6),
        "DecisionTree": DecisionTreeClassifier(),
        "NaiveBayes": GaussianNB(),
        "GradientBoost": XGBClassifier(
            tree_method='gpu_hist', predictor='gpu_predictor', gpu_id=0,
            use_label_encoder=False, eval_metric='logloss'),
        "NeuralNetwork": MLPClassifier(max_iter=200)
    }
    pipeline = FeatureSelectionPipeline(X, y, classifiers)
    results_gose = pipeline.run()
    file_path = 'TBI_MA_processed.xlsx'
    df = pd.read_excel(file_path)
    y = df['fGOSE_5class']
    X = df.drop(['GOSE_5class', 'fGOSE_5class', 'F-GOSE', 'GOSE0', 'ID'], axis=1)
    classifiers = classifiers = {
        "RandomForest": RandomForestClassifier(n_estimators=100),
        "RuleInduction": DecisionTreeClassifier(),  # simple rule inducer
        "KNN5": KNeighborsClassifier(n_neighbors=5),
        "KNN6": KNeighborsClassifier(n_neighbors=6),
        "DecisionTree": DecisionTreeClassifier(),
        "NaiveBayes": GaussianNB(),
        "GradientBoost": XGBClassifier(
            tree_method='gpu_hist', predictor='gpu_predictor', gpu_id=0,
            use_label_encoder=False, eval_metric='logloss'),
        "NeuralNetwork": MLPClassifier(max_iter=200)
    }
    pipeline = FeatureSelectionPipeline(X, y, classifiers)
    results_fgose = pipeline.run()
    import json
    with open('gose.json', 'w') as fp:
        json.dump(results_gose, fp)
    with open('fgose.json', 'w') as fp:
        json.dump(results_fgose, fp)


# In[25]:


data = dict((':'.join(k), v) for k,v in results_gose.items())
with open('gose.json', 'w') as fp:
    json.dump(data, fp)
data = dict((':'.join(k), v) for k,v in results_fgose.items())
with open('fgose.json', 'w') as fp:
    json.dump(data, fp)


# In[23]:


import json
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
# (Using DecisionTreeClassifier as a proxy for RuleInduction)

# ——— Load JSON mapping (features per ML:heuristic) ———
with open('gose.json', 'r', encoding='utf-8') as f:
    feature_map = json.load(f)

file_path = 'TBI_MA_processed.xlsx'
df = pd.read_excel(file_path)
y = df['GOSE_5class']
X = df.drop(['GOSE_5class', 'fGOSE_5class', 'F-GOSE', 'GOSE0', 'ID'], axis=1)

# ——— Identify unique ML methods and heuristics ———
ml_methods = sorted({k.split(':', 1)[0] for k in feature_map})
heuristics = sorted({k.split(':', 1)[1] for k in feature_map})

# ——— Prepare classifiers ———
classifiers = {
    'DecisionTree': DecisionTreeClassifier(),
    'GradientBoost': GradientBoostingClassifier(),
    'KNN5': KNeighborsClassifier(n_neighbors=5),
    'KNN6': KNeighborsClassifier(n_neighbors=6),
    'NaiveBayes': GaussianNB(),
    'NeuralNetwork': MLPClassifier(max_iter=500),
    'RandomForest': RandomForestClassifier(),
    'RuleInduction': DecisionTreeClassifier()  # proxy
}

# ——— Initialize results DataFrame ———
results = pd.DataFrame(0.0, index=ml_methods, columns=heuristics)

# ——— Run cross-validated scoring per cell ———
for ml in ml_methods:
    for heur in heuristics:
        key = f"{ml}:{heur}"
        features = feature_map.get(key, [])
        if not features:
            continue  # no features to train on
        X_sub = X[features]
        # 5‑fold cross‑validation (adjust cv or scoring as needed)
        scores = cross_val_score(classifiers[ml], X_sub, y, cv=5)
        results.loc[ml, heur] = scores.mean()
results[['ga','grey_wolf','bayes','whale']]


# In[24]:


import json
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

# ——— Load JSON mapping (features per ML:heuristic) ———
with open('gose.json', 'r', encoding='utf-8') as f:
    feature_map = json.load(f)

file_path = 'TBI_MA_processed.xlsx'
df = pd.read_excel(file_path)
y = df['GOSE_5class']
X = df.drop(['GOSE_5class', 'fGOSE_5class', 'F-GOSE', 'GOSE0', 'ID'], axis=1)

# Encode labels
le = LabelEncoder()
y_enc = le.fit_transform(y)

# Scale features
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# Split into train and test (no SMOTE)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

# ----- Define classifiers -----
classifiers = {
    'DecisionTree': DecisionTreeClassifier(),
    'GradientBoost': GradientBoostingClassifier(),
    'KNN5': KNeighborsClassifier(n_neighbors=5),
    'KNN6': KNeighborsClassifier(n_neighbors=6),
    'NaiveBayes': GaussianNB(),
    'NeuralNetwork': MLPClassifier(max_iter=500),
    'RandomForest': RandomForestClassifier(),
    'RuleInduction': DecisionTreeClassifier()  # proxy
}

# ----- Prepare ml methods and heuristics -----
ml_methods = sorted({k.split(':', 1)[0] for k in feature_map})
heuristics = sorted({k.split(':', 1)[1] for k in feature_map})

# ----- Compute test set scores -----
test_results = pd.DataFrame(0.0, index=ml_methods, columns=heuristics)
for ml in ml_methods:
    for heur in heuristics:
        key = f"{ml}:{heur}"
        features = feature_map.get(key, [])
        if not features:
            continue
        clf = classifiers[ml]
        clf.fit(X_train[features], y_train)
        test_results.loc[ml, heur] = clf.score(X_test[features], y_test)

print(test_results[['ga','grey_wolf','bayes','whale']])


# In[25]:


import json
import pandas as pd

# ——— Load the JSON mapping and the results DataFrame ———
with open('gose.json', 'r', encoding='utf-8') as f:
    feature_map = json.load(f)

# Assuming you've already created and saved the 'results' DataFrame from the previous step:
# If not, recreate it or load it here; for this snippet, we'll assume it's in memory.
results = test_results[['ga','grey_wolf','bayes','whale']]

# ——— Identify best ML method for each heuristic ———
best_features = {}
for heur in results.columns:
    best_ml = results[heur].idxmax()
    combo_key = f"{best_ml}:{heur}"
    best_features[combo_key] = feature_map.get(combo_key, [])

# ——— Union of all selected features ———
all_features = sorted({feat for feats in best_features.values() for feat in feats})

# ——— Build the binary inclusion DataFrame ———
binary_df = pd.DataFrame('', index=best_features.keys(), columns=all_features)
for combo_key, feats in best_features.items():
    binary_df.loc[combo_key, feats] = 'x'
binary_df.to_csv('final_f_featureset.csv', index=False)


# In[26]:


binary_df


# In[27]:


feature_map['NeuralNetwork:ga']


# In[33]:


import json
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

# ——— 1. Load your feature‐selection mapping ———
with open('fgose.json', 'r', encoding='utf-8') as f:
    feature_map = json.load(f)

file_path = 'TBI_MA_processed.xlsx'
df = pd.read_excel(file_path)
y = df['fGOSE_5class']
X = df.drop(['GOSE_5class', 'fGOSE_5class', 'F-GOSE', 'GOSE0', 'ID'], axis=1)

# ——— 3. Create binary labels: dead vs. alive ———
# (Assumes original classes are 1,2,3,4,5 with 1 = “dead”)
y_bin = (y == 1).astype(int)  # 1 → dead; 0 → alive

# ——— 4. Encode (optional for binary), scale, and split ———
le = LabelEncoder()
y_enc = le.fit_transform(y_bin)  # yields 0/1 again

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_enc,
    test_size=0.2,
    random_state=42,
    stratify=y_enc
)

# ——— 5. Define your classifiers ———
classifiers = {
    'DecisionTree': DecisionTreeClassifier(),
    'GradientBoost': GradientBoostingClassifier(),
    'KNN5': KNeighborsClassifier(n_neighbors=5),
    'KNN6': KNeighborsClassifier(n_neighbors=6),
    'NaiveBayes': GaussianNB(),
    'NeuralNetwork': MLPClassifier(max_iter=500),
    'RandomForest': RandomForestClassifier(),
    'RuleInduction': DecisionTreeClassifier()  # proxy for a rule learner
}

# ——— 6. Prepare ML‐methods & heuristics lists ———
ml_methods = sorted({key.split(':',1)[0] for key in feature_map})
heuristics = sorted({key.split(':',1)[1] for key in feature_map})

# ——— 7. Train on train‐set & evaluate on test‐set ———
test_results = pd.DataFrame(0.0, index=ml_methods, columns=heuristics)

for ml in ml_methods:
    for heur in heuristics:
        combo = f"{ml}:{heur}"
        feats = feature_map.get(combo, [])
        if not feats:
            continue
        clf = classifiers[ml]
        # train on selected features
        clf.fit(X_train[feats], y_train)
        # score on test set
        test_results.loc[ml, heur] = clf.score(X_test[feats], y_test)

# ——— 8. View the results ———
print("Binary Test-Set Accuracies (1=dead vs. 0=alive):")
print(test_results[['ga','grey_wolf','bayes','whale']])


# In[20]:


# Genetic algorithm feature selection for Naive Bayes

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import cross_val_score
from deap import base, creator, tools, algorithms
import random

X = X_scaled.values
y = df['GOSE_5class'].values
feature_names = list(X_scaled.columns)


n_features = X.shape[1]

# Genetic Algorithm parameters
POP_SIZE = 50          # population size
N_GEN    = 300          # number of generations
CXPB     = 0.5         # crossover probability
MUTPB    = 0.2         # mutation probability

# Set up DEAP framework
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()
# Attribute generator: 0 or 1 for each feature
toolbox.register("attr_bool", random.randint, 0, 1)
# Structure initializers
toolbox.register("individual", tools.initRepeat, creator.Individual,
                 toolbox.attr_bool, n=n_features)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

def evalIndividual(individual):
    # If no features selected, return worst fitness
    if sum(individual) == 0:
        return (0.0,)
    selected_indices = [i for i, bit in enumerate(individual) if bit == 1]
    X_sel = X[:, selected_indices]
    clf = GaussianNB()
    scores = cross_val_score(clf, X_sel, y, cv=5, scoring='accuracy')
    return (scores.mean(),)

toolbox.register("evaluate", evalIndividual)
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutFlipBit, indpb=1.0/n_features)
toolbox.register("select", tools.selTournament, tournsize=3)

def main():
    random.seed(42)
    pop = toolbox.population(n=POP_SIZE)
    hof = tools.HallOfFame(1)

    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("min", np.min)
    stats.register("max", np.max)

    pop, log = algorithms.eaSimple(pop, toolbox,
                                   cxpb=CXPB, mutpb=MUTPB,
                                   ngen=N_GEN, stats=stats,
                                   halloffame=hof, verbose=True)

    best = hof[0]
    best_score = best.fitness.values[0]
    selected_indices = [i for i, bit in enumerate(best) if bit == 1]
    selected_names = [feature_names[i] for i in selected_indices]

    print(f"Best accuracy: {best_score:.4f}")
    print(f"Selected feature indices: {selected_indices}")
    print(f"Selected feature names: {selected_names}")

if __name__ == "__main__":
    main()


# Genetic Algorithm - Random Forest

# In[ ]:


Genetic Algorithm - KNN(n=5) - ❌


# In[ ]:


# Genetic algorithm feature selection for Random Forest with train-test split

import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from deap import base, creator, tools, algorithms

X = df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).values
y = df['GOSE_5class'].values
feature_names = list(df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).columns)


n_features = X.shape[1]

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

n_features = X_train.shape[1]

# Genetic Algorithm parameters
POP_SIZE = 50         # population size
N_GEN    = 40         # number of generations
CXPB     = 0.5        # crossover probability
MUTPB    = 0.2        # mutation probability

# Set up DEAP framework for maximizing accuracy
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)
toolbox = base.Toolbox()

toolbox.register("attr_bool", random.randint, 0, 1)
toolbox.register("individual", tools.initRepeat, creator.Individual,
                 toolbox.attr_bool, n=n_features)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

# Evaluation: 5-fold CV accuracy on training set

def evalIndividual(individual):
    if sum(individual) == 0:
        return (0.0,)
    selected_idx = [i for i, bit in enumerate(individual) if bit]
    X_sel = X_train[:, selected_idx]
    clf = RandomForestClassifier(random_state=42)
    scores = cross_val_score(clf, X_sel, y_train, cv=5, scoring='accuracy')
    return (scores.mean(),)

toolbox.register("evaluate", evalIndividual)
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutFlipBit, indpb=1.0/n_features)
toolbox.register("select", tools.selTournament, tournsize=3)

def main():
    random.seed(42)
    pop = toolbox.population(n=POP_SIZE)
    hof = tools.HallOfFame(1)

    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("min", np.min)
    stats.register("max", np.max)

    # Run GA and collect logbook
    pop, logbook = algorithms.eaSimple(
        pop, toolbox, cxpb=CXPB, mutpb=MUTPB,
        ngen=N_GEN, stats=stats, halloffame=hof, verbose=True
    )

    # Extract statistics for plotting
    generations = logbook.select("gen")
    avg_fitness = logbook.select("avg")
    max_fitness = logbook.select("max")
    min_fitness = logbook.select("min")

    # Plot fitness evolution
    plt.figure()
    plt.plot(generations, avg_fitness, label='Avg Fitness')
    plt.plot(generations, max_fitness, label='Max Fitness')
    plt.plot(generations, min_fitness, label='Min Fitness')
    plt.xlabel('Generation')
    plt.ylabel('Fitness (CV Accuracy on Train)')
    plt.title('GA Feature Selection Progress')
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Best solution on training CV
    best = hof[0]
    best_score_train = best.fitness.values[0]
    selected_idx = [i for i, bit in enumerate(best) if bit]
    selected_names = [feature_names[i] for i in selected_idx]

    # Evaluate final model on test set
    clf_final = RandomForestClassifier(random_state=42)
    clf_final.fit(X_train[:, selected_idx], y_train)
    test_accuracy = clf_final.score(X_test[:, selected_idx], y_test)

    print(f"Best CV accuracy (train): {best_score_train:.4f}")
    print(f"Test set accuracy: {test_accuracy:.4f}")
    print(f"Selected feature indices: {selected_idx}")
    print(f"Selected feature names: {selected_names}")

if __name__ == "__main__":
    main()


# In[ ]:


import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from deap import base, creator, tools, algorithms

X = df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).values
y = df['GOSE_5class'].values
feature_names = list(df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).columns)


n_features = X.shape[1]

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

n_features = X_train.shape[1]

# Genetic Algorithm parameters
POP_SIZE = 50         # population size
N_GEN    = 100         # number of generations
CXPB     = 0.5        # crossover probability
MUTPB    = 0.2        # mutation probability

# Set up DEAP framework for maximizing accuracy
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)
toolbox = base.Toolbox()

toolbox.register("attr_bool", random.randint, 0, 1)
toolbox.register("individual", tools.initRepeat, creator.Individual,
                 toolbox.attr_bool, n=n_features)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

# Evaluation: 5-fold CV accuracy on training set

def evalIndividual(individual):
    if sum(individual) == 0:
        return (0.0,)
    selected_idx = [i for i, bit in enumerate(individual) if bit]
    X_sel = X_train[:, selected_idx]
    clf = KNeighborsClassifier(n_neighbors=5)
    scores = cross_val_score(clf, X_sel, y_train, cv=5, scoring='accuracy')
    return (scores.mean(),)

toolbox.register("evaluate", evalIndividual)
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutFlipBit, indpb=1.0/n_features)
toolbox.register("select", tools.selTournament, tournsize=3)

def main():
    random.seed(42)
    pop = toolbox.population(n=POP_SIZE)
    hof = tools.HallOfFame(1)

    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("min", np.min)
    stats.register("max", np.max)

    # Run GA and collect logbook
    pop, logbook = algorithms.eaSimple(
        pop, toolbox, cxpb=CXPB, mutpb=MUTPB,
        ngen=N_GEN, stats=stats, halloffame=hof, verbose=True
    )

    # Extract statistics for plotting
    generations = logbook.select("gen")
    avg_fitness = logbook.select("avg")
    max_fitness = logbook.select("max")
    min_fitness = logbook.select("min")

    # Plot fitness evolution
    plt.figure()
    plt.plot(generations, avg_fitness, label='Avg Fitness')
    plt.plot(generations, max_fitness, label='Max Fitness')
    plt.plot(generations, min_fitness, label='Min Fitness')
    plt.xlabel('Generation')
    plt.ylabel('Fitness (CV Accuracy on Train)')
    plt.title('GA Feature Selection Progress')
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Best solution on training CV
    best = hof[0]
    best_score_train = best.fitness.values[0]
    selected_idx = [i for i, bit in enumerate(best) if bit]
    selected_names = [feature_names[i] for i in selected_idx]

    # Evaluate final model on test set
    clf_final = KNeighborsClassifier(n_neighbors=5)
    clf_final.fit(X_train[:, selected_idx], y_train)
    test_accuracy = clf_final.score(X_test[:, selected_idx], y_test)

    print(f"Best CV accuracy (train): {best_score_train:.4f}")
    print(f"Test set accuracy: {test_accuracy:.4f}")
    print(f"Selected feature indices: {selected_idx}")
    print(f"Selected feature names: {selected_names}")

if __name__ == "__main__":
    main()


# Genetic Algorithm - KNN(n=6)

# In[39]:


import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from deap import base, creator, tools, algorithms

X = df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).values
y = df['GOSE_5class'].values
feature_names = list(df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).columns)


n_features = X.shape[1]

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

n_features = X_train.shape[1]

# Genetic Algorithm parameters
POP_SIZE = 50         # population size
N_GEN    = 100         # number of generations
CXPB     = 0.5        # crossover probability
MUTPB    = 0.2        # mutation probability

# Set up DEAP framework for maximizing accuracy
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)
toolbox = base.Toolbox()

toolbox.register("attr_bool", random.randint, 0, 1)
toolbox.register("individual", tools.initRepeat, creator.Individual,
                 toolbox.attr_bool, n=n_features)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

# Evaluation: 5-fold CV accuracy on training set

def evalIndividual(individual):
    if sum(individual) == 0:
        return (0.0,)
    selected_idx = [i for i, bit in enumerate(individual) if bit]
    X_sel = X_train[:, selected_idx]
    clf = KNeighborsClassifier(n_neighbors=6)
    scores = cross_val_score(clf, X_sel, y_train, cv=5, scoring='accuracy')
    return (scores.mean(),)

toolbox.register("evaluate", evalIndividual)
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutFlipBit, indpb=1.0/n_features)
toolbox.register("select", tools.selTournament, tournsize=3)

def main():
    random.seed(42)
    pop = toolbox.population(n=POP_SIZE)
    hof = tools.HallOfFame(1)

    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("min", np.min)
    stats.register("max", np.max)

    # Run GA and collect logbook
    pop, logbook = algorithms.eaSimple(
        pop, toolbox, cxpb=CXPB, mutpb=MUTPB,
        ngen=N_GEN, stats=stats, halloffame=hof, verbose=True
    )

    # Extract statistics for plotting
    generations = logbook.select("gen")
    avg_fitness = logbook.select("avg")
    max_fitness = logbook.select("max")
    min_fitness = logbook.select("min")

    # Plot fitness evolution
    plt.figure()
    plt.plot(generations, avg_fitness, label='Avg Fitness')
    plt.plot(generations, max_fitness, label='Max Fitness')
    plt.plot(generations, min_fitness, label='Min Fitness')
    plt.xlabel('Generation')
    plt.ylabel('Fitness (CV Accuracy on Train)')
    plt.title('GA Feature Selection Progress')
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Best solution on training CV
    best = hof[0]
    best_score_train = best.fitness.values[0]
    selected_idx = [i for i, bit in enumerate(best) if bit]
    selected_names = [feature_names[i] for i in selected_idx]

    # Evaluate final model on test set
    clf_final = KNeighborsClassifier(n_neighbors=6)
    clf_final.fit(X_train[:, selected_idx], y_train)
    test_accuracy = clf_final.score(X_test[:, selected_idx], y_test)

    print(f"Best CV accuracy (train): {best_score_train:.4f}")
    print(f"Test set accuracy: {test_accuracy:.4f}")
    print(f"Selected feature indices: {selected_idx}")
    print(f"Selected feature names: {selected_names}")

if __name__ == "__main__":
    main()


# Genetic Algorithm - Decision Tree

# In[2]:


import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import cross_val_score, train_test_split
from deap import base, creator, tools, algorithms

X = df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).values
y = df['GOSE_5class'].values
feature_names = list(df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).columns)


n_features = X.shape[1]

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

n_features = X_train.shape[1]

# Genetic Algorithm parameters
POP_SIZE = 50         # population size
N_GEN    = 300         # number of generations
CXPB     = 0.5        # crossover probability
MUTPB    = 0.2        # mutation probability

# Set up DEAP framework for maximizing accuracy
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)
toolbox = base.Toolbox()

toolbox.register("attr_bool", random.randint, 0, 1)
toolbox.register("individual", tools.initRepeat, creator.Individual,
                 toolbox.attr_bool, n=n_features)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

# Evaluation: 5-fold CV accuracy on training set

def evalIndividual(individual):
    if sum(individual) == 0:
        return (0.0,)
    selected_idx = [i for i, bit in enumerate(individual) if bit]
    X_sel = X_train[:, selected_idx]
    clf = DecisionTreeClassifier(random_state=42)
    scores = cross_val_score(clf, X_sel, y_train, cv=5, scoring='accuracy')
    return (scores.mean(),)

toolbox.register("evaluate", evalIndividual)
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutFlipBit, indpb=1.0/n_features)
toolbox.register("select", tools.selTournament, tournsize=3)

def main():
    random.seed(42)
    pop = toolbox.population(n=POP_SIZE)
    hof = tools.HallOfFame(1)

    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("min", np.min)
    stats.register("max", np.max)

    # Run GA and collect logbook
    pop, logbook = algorithms.eaSimple(
        pop, toolbox, cxpb=CXPB, mutpb=MUTPB,
        ngen=N_GEN, stats=stats, halloffame=hof, verbose=True
    )

    # Extract statistics for plotting
    generations = logbook.select("gen")
    avg_fitness = logbook.select("avg")
    max_fitness = logbook.select("max")
    min_fitness = logbook.select("min")

    # Plot fitness evolution
    plt.figure()
    plt.plot(generations, avg_fitness, label='Avg Fitness')
    plt.plot(generations, max_fitness, label='Max Fitness')
    plt.plot(generations, min_fitness, label='Min Fitness')
    plt.xlabel('Generation')
    plt.ylabel('Fitness (CV Accuracy on Train)')
    plt.title('GA Feature Selection Progress')
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Best solution on training CV
    best = hof[0]
    best_score_train = best.fitness.values[0]
    selected_idx = [i for i, bit in enumerate(best) if bit]
    selected_names = [feature_names[i] for i in selected_idx]

    # Evaluate final model on test set
    clf_final = DecisionTreeClassifier(random_state=42)
    clf_final.fit(X_train[:, selected_idx], y_train)
    test_accuracy = clf_final.score(X_test[:, selected_idx], y_test)

    print(f"Best CV accuracy (train): {best_score_train:.4f}")
    print(f"Test set accuracy: {test_accuracy:.4f}")
    print(f"Selected feature indices: {selected_idx}")
    print(f"Selected feature names: {selected_names}")

if __name__ == "__main__":
    main()


# Genetic Algorithm - GBT

# In[ ]:


# Genetic Algorithm feature selection for combined CNN-BiLSTM neural network with dynamic input shape

import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Bidirectional, LSTM, Dense, Dropout
from scikeras.wrappers import KerasClassifier
from deap import base, creator, tools, algorithms

# Load your dataset
# Replace 'data.csv' and 'target' appropriately
X = df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).values
y = df['GOSE_5class'].values
le = LabelEncoder()
y_enc = le.fit_transform(y)
feature_names = list(df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).columns)
n_features = X.shape[1]
num_classes = len(np.unique(y_enc))

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

# Genetic Algorithm parameters
POP_SIZE = 20       # population size (reduce for speed)
N_GEN    = 20       # generations
CXPB     = 0.5      # crossover probability
MUTPB    = 0.2      # mutation probability

# DEAP setup
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

# n_features from full dataset used to initialize individual length
toolbox = base.Toolbox()
toolbox.register("attr_bool", random.randint, 0, 1)
toolbox.register(
    "individual",
    tools.initRepeat,
    creator.Individual,
    toolbox.attr_bool,
    n=X_train.shape[1]
)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

# Model builder that accepts dynamic timesteps
def build_cnn_bilstm_model(timesteps):
    model = Sequential()
    model.add(
        Conv1D(
            filters=64,
            kernel_size=3,
            activation='relu',
            input_shape=(timesteps, 1)
        )
    )
    model.add(MaxPooling1D(pool_size=2))
    model.add(Bidirectional(LSTM(64, return_sequences=True)))
    model.add(Bidirectional(LSTM(32)))
    model.add(Dropout(0.5))
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation='softmax'))
    model.compile(
        loss='sparse_categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )
    return model

# Evaluation function using CNN-BiLSTM via KerasClassifier with dynamic input
def eval_individual(individual):
    # If no features selected, worst fitness
    if sum(individual) == 0:
        return (0.0,)
    sel_idx = [i for i, bit in enumerate(individual) if bit]
    timesteps = len(sel_idx)

    X_sel = X_train[:, sel_idx]
    # reshape for Conv1D/LSTM: (samples, timesteps, channels)
    X_sel = X_sel.reshape((X_sel.shape[0], timesteps, 1))

    # Wrap model builder capturing timesteps
    clf = KerasClassifier(
        model=lambda: build_cnn_bilstm_model(timesteps),
        epochs=15,
        batch_size=32,
        verbose=0
    )
    # 3-fold CV for speed
    scores = cross_val_score(clf, X_sel, y_train, cv=3)
    return (scores.mean(),)

toolbox.register("evaluate", eval_individual)
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register(
    "mutate", tools.mutFlipBit, indpb=1.0 / X_train.shape[1]
)
toolbox.register("select", tools.selTournament, tournsize=3)

# Main GA loop and final evaluation
def main():
    random.seed(42)
    pop = toolbox.population(n=POP_SIZE)
    hof = tools.HallOfFame(1)

    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("min", np.min)
    stats.register("max", np.max)

    # Run GA
    pop, logbook = algorithms.eaSimple(
        pop,
        toolbox,
        cxpb=CXPB,
        mutpb=MUTPB,
        ngen=N_GEN,
        stats=stats,
        halloffame=hof,
        verbose=True
    )

    # Extract logs
    gens = logbook.select("gen")
    avg_fit = logbook.select("avg")
    max_fit = logbook.select("max")

    # Plot GA progress
    plt.figure()
    plt.plot(gens, avg_fit, label='Avg Fitness')
    plt.plot(gens, max_fit, label='Max Fitness')
    plt.xlabel('Generation')
    plt.ylabel('CV Accuracy')
    plt.title('GA Feature Selection (CNN-BiLSTM)')
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Best individual
    best = hof[0]
    best_score = best.fitness.values[0]
    sel_idx = [i for i, bit in enumerate(best) if bit]
    sel_names = [feature_names[i] for i in sel_idx]
    timesteps = len(sel_idx)

    print(f"Best CV accuracy: {best_score:.4f}")
    print(f"Selected features ({len(sel_idx)}): {sel_names}")

    # Final model evaluation on test set
    X_test_sel = X_test[:, sel_idx].reshape((X_test.shape[0], timesteps, 1))
    final_model = build_cnn_bilstm_model(timesteps)
    final_model.fit(
        X_train[:, sel_idx].reshape((X_train.shape[0], timesteps, 1)),
        y_train,
        epochs=15,
        batch_size=32,
        verbose=0
    )
    loss, acc = final_model.evaluate(X_test_sel, y_test, verbose=0)
    print(f"Test set accuracy: {acc:.4f}")

if __name__ == '__main__':
    main()


# End of Experiments in GA

# PSO - Naive Bayes

# In[46]:


# Particle Swarm Optimization feature selection for Naive Bayes with train-test split

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import cross_val_score, train_test_split
from pyswarms.discrete import BinaryPSO


X = df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).values
y = df['GOSE_5class'].values
feature_names = list(df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).columns)


n_features = X.shape[1]



X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

n_features = X_train.shape[1]

# PSO parameters
n_particles = 40      # number of particles in the swarm
n_iterations = 100     # number of iterations
options = {
    'c1': 0.5,        # cognitive parameter
    'c2': 0.3,        # social parameter
    'w': 0.9,         # inertia weight
    'k': 30,          # number of neighbors (must be <= n_particles)
    'p': 2            # Minkowski p-norm (p=2 is Euclidean)
}

# Define objective function (to minimize): 1 - CV accuracy

def fitness_function(x):
    """
    x: binary matrix of shape (n_particles, n_features)
    returns: array of cost values (1 - accuracy) for each particle
    """
    costs = []
    for particle in x:
        mask = particle.astype(bool)
        if mask.sum() == 0:
            costs.append(1.0)
        else:
            X_sel = X_train[:, mask]
            clf = GaussianNB()
            scores = cross_val_score(clf, X_sel, y_train, cv=5, scoring='accuracy')
            costs.append(1 - scores.mean())
    return np.array(costs)

# Initialize Binary PSO optimizer
optimizer = BinaryPSO(
    n_particles=n_particles,
    dimensions=n_features,
    options=options
)

# Perform optimization
total_cost, best_pos = optimizer.optimize(fitness_function, iters=n_iterations, verbose=False)

# Best solution found
selected_mask = best_pos.astype(bool)
selected_indices = np.where(selected_mask)[0].tolist()
selected_names = [feature_names[i] for i in selected_indices]

# Plot cost (1 - accuracy) evolution
plt.figure()
plt.plot(optimizer.cost_history, label='Cost (1 - CV Acc)')
plt.xlabel('Iteration')
plt.ylabel('Cost')
plt.title('PSO Feature Selection Progress')
plt.legend()
plt.tight_layout()
plt.show()

# Evaluate final model on test set
gnb_final = GaussianNB()
gnb_final.fit(X_train[:, selected_mask], y_train)
test_accuracy = gnb_final.score(X_test[:, selected_mask], y_test)

print(f"Best CV accuracy (train): {(1 - total_cost):.4f}")
print(f"Test set accuracy: {test_accuracy:.4f}")
print(f"Selected feature indices: {selected_indices}")
print(f"Selected feature names: {selected_names}")


# PSO - Random Forest

# In[47]:


# Particle Swarm Optimization feature selection for Naive Bayes with train-test split

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from pyswarms.discrete import BinaryPSO


X = df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).values
y = df['GOSE_5class'].values
feature_names = list(df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).columns)


n_features = X.shape[1]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

n_features = X_train.shape[1]

# PSO parameters
n_particles = 40      # number of particles in the swarm
n_iterations = 100     # number of iterations
options = {
    'c1': 0.5,        # cognitive parameter
    'c2': 0.3,        # social parameter
    'w': 0.9,         # inertia weight
    'k': 30,          # number of neighbors (must be <= n_particles)
    'p': 2            # Minkowski p-norm (p=2 is Euclidean)
}

# Define objective function (to minimize): 1 - CV accuracy

def fitness_function(x):
    """
    x: binary matrix of shape (n_particles, n_features)
    returns: array of cost values (1 - accuracy) for each particle
    """
    costs = []
    for particle in x:
        mask = particle.astype(bool)
        if mask.sum() == 0:
            costs.append(1.0)
        else:
            X_sel = X_train[:, mask]
            clf = RandomForestClassifier(random_state=42)
            scores = cross_val_score(clf, X_sel, y_train, cv=5, scoring='accuracy')
            costs.append(1 - scores.mean())
    return np.array(costs)

# Initialize Binary PSO optimizer
optimizer = BinaryPSO(
    n_particles=n_particles,
    dimensions=n_features,
    options=options
)

# Perform optimization
total_cost, best_pos = optimizer.optimize(fitness_function, iters=n_iterations, verbose=False)

# Best solution found
selected_mask = best_pos.astype(bool)
selected_indices = np.where(selected_mask)[0].tolist()
selected_names = [feature_names[i] for i in selected_indices]

# Plot cost (1 - accuracy) evolution
plt.figure()
plt.plot(optimizer.cost_history, label='Cost (1 - CV Acc)')
plt.xlabel('Iteration')
plt.ylabel('Cost')
plt.title('PSO Feature Selection Progress')
plt.legend()
plt.tight_layout()
plt.show()

# Evaluate final model on test set
gnb_final = RandomForestClassifier(random_state=42)
gnb_final.fit(X_train[:, selected_mask], y_train)
test_accuracy = gnb_final.score(X_test[:, selected_mask], y_test)

print(f"Best CV accuracy (train): {(1 - total_cost):.4f}")
print(f"Test set accuracy: {test_accuracy:.4f}")
print(f"Selected feature indices: {selected_indices}")
print(f"Selected feature names: {selected_names}")


# PSO - KNN (n=5) - xxxxxxxx not completed

# In[48]:


# Particle Swarm Optimization feature selection for Naive Bayes with train-test split

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from pyswarms.discrete import BinaryPSO


X = df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).values
y = df['GOSE_5class'].values
feature_names = list(df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).columns)


n_features = X.shape[1]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

n_features = X_train.shape[1]

# PSO parameters
n_particles = 40      # number of particles in the swarm
n_iterations = 100     # number of iterations
options = {
    'c1': 0.5,        # cognitive parameter
    'c2': 0.3,        # social parameter
    'w': 0.9,         # inertia weight
    'k': 30,          # number of neighbors (must be <= n_particles)
    'p': 2            # Minkowski p-norm (p=2 is Euclidean)
}

# Define objective function (to minimize): 1 - CV accuracy

def fitness_function(x):
    """
    x: binary matrix of shape (n_particles, n_features)
    returns: array of cost values (1 - accuracy) for each particle
    """
    costs = []
    for particle in x:
        mask = particle.astype(bool)
        if mask.sum() == 0:
            costs.append(1.0)
        else:
            X_sel = X_train[:, mask]
            clf = KNeighborsClassifier(n_neighbors=5)
            scores = cross_val_score(clf, X_sel, y_train, cv=5, scoring='accuracy')
            costs.append(1 - scores.mean())
    return np.array(costs)

# Initialize Binary PSO optimizer
optimizer = BinaryPSO(
    n_particles=n_particles,
    dimensions=n_features,
    options=options
)

# Perform optimization
total_cost, best_pos = optimizer.optimize(fitness_function, iters=n_iterations, verbose=False)

# Best solution found
selected_mask = best_pos.astype(bool)
selected_indices = np.where(selected_mask)[0].tolist()
selected_names = [feature_names[i] for i in selected_indices]

# Plot cost (1 - accuracy) evolution
plt.figure()
plt.plot(optimizer.cost_history, label='Cost (1 - CV Acc)')
plt.xlabel('Iteration')
plt.ylabel('Cost')
plt.title('PSO Feature Selection Progress')
plt.legend()
plt.tight_layout()
plt.show()

# Evaluate final model on test set
gnb_final = KNeighborsClassifier(n_neighbors=5)
gnb_final.fit(X_train[:, selected_mask], y_train)
test_accuracy = gnb_final.score(X_test[:, selected_mask], y_test)

print(f"Best CV accuracy (train): {(1 - total_cost):.4f}")
print(f"Test set accuracy: {test_accuracy:.4f}")
print(f"Selected feature indices: {selected_indices}")
print(f"Selected feature names: {selected_names}")


# PSO - KNN(n=6)

# In[49]:


# Particle Swarm Optimization feature selection for Naive Bayes with train-test split

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from pyswarms.discrete import BinaryPSO


X = df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).values
y = df['GOSE_5class'].values
feature_names = list(df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).columns)


n_features = X.shape[1]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

n_features = X_train.shape[1]

# PSO parameters
n_particles = 40      # number of particles in the swarm
n_iterations = 100     # number of iterations
options = {
    'c1': 0.5,        # cognitive parameter
    'c2': 0.3,        # social parameter
    'w': 0.9,         # inertia weight
    'k': 30,          # number of neighbors (must be <= n_particles)
    'p': 2            # Minkowski p-norm (p=2 is Euclidean)
}

# Define objective function (to minimize): 1 - CV accuracy

def fitness_function(x):
    """
    x: binary matrix of shape (n_particles, n_features)
    returns: array of cost values (1 - accuracy) for each particle
    """
    costs = []
    for particle in x:
        mask = particle.astype(bool)
        if mask.sum() == 0:
            costs.append(1.0)
        else:
            X_sel = X_train[:, mask]
            clf = KNeighborsClassifier(n_neighbors=6)
            scores = cross_val_score(clf, X_sel, y_train, cv=5, scoring='accuracy')
            costs.append(1 - scores.mean())
    return np.array(costs)

# Initialize Binary PSO optimizer
optimizer = BinaryPSO(
    n_particles=n_particles,
    dimensions=n_features,
    options=options
)

# Perform optimization
total_cost, best_pos = optimizer.optimize(fitness_function, iters=n_iterations, verbose=False)

# Best solution found
selected_mask = best_pos.astype(bool)
selected_indices = np.where(selected_mask)[0].tolist()
selected_names = [feature_names[i] for i in selected_indices]

# Plot cost (1 - accuracy) evolution
plt.figure()
plt.plot(optimizer.cost_history, label='Cost (1 - CV Acc)')
plt.xlabel('Iteration')
plt.ylabel('Cost')
plt.title('PSO Feature Selection Progress')
plt.legend()
plt.tight_layout()
plt.show()

# Evaluate final model on test set
gnb_final = KNeighborsClassifier(n_neighbors=6)
gnb_final.fit(X_train[:, selected_mask], y_train)
test_accuracy = gnb_final.score(X_test[:, selected_mask], y_test)

print(f"Best CV accuracy (train): {(1 - total_cost):.4f}")
print(f"Test set accuracy: {test_accuracy:.4f}")
print(f"Selected feature indices: {selected_indices}")
print(f"Selected feature names: {selected_names}")


# PSO - Decision Tree

# In[50]:


# Particle Swarm Optimization feature selection for Naive Bayes with train-test split

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import cross_val_score, train_test_split
from pyswarms.discrete import BinaryPSO


X = df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).values
y = df['GOSE_5class'].values
feature_names = list(df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).columns)


n_features = X.shape[1]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

n_features = X_train.shape[1]

# PSO parameters
n_particles = 40      # number of particles in the swarm
n_iterations = 100     # number of iterations
options = {
    'c1': 0.5,        # cognitive parameter
    'c2': 0.3,        # social parameter
    'w': 0.9,         # inertia weight
    'k': 30,          # number of neighbors (must be <= n_particles)
    'p': 2            # Minkowski p-norm (p=2 is Euclidean)
}

# Define objective function (to minimize): 1 - CV accuracy

def fitness_function(x):
    """
    x: binary matrix of shape (n_particles, n_features)
    returns: array of cost values (1 - accuracy) for each particle
    """
    costs = []
    for particle in x:
        mask = particle.astype(bool)
        if mask.sum() == 0:
            costs.append(1.0)
        else:
            X_sel = X_train[:, mask]
            clf = DecisionTreeClassifier(random_state=42)
            scores = cross_val_score(clf, X_sel, y_train, cv=5, scoring='accuracy')
            costs.append(1 - scores.mean())
    return np.array(costs)

# Initialize Binary PSO optimizer
optimizer = BinaryPSO(
    n_particles=n_particles,
    dimensions=n_features,
    options=options
)

# Perform optimization
total_cost, best_pos = optimizer.optimize(fitness_function, iters=n_iterations, verbose=False)

# Best solution found
selected_mask = best_pos.astype(bool)
selected_indices = np.where(selected_mask)[0].tolist()
selected_names = [feature_names[i] for i in selected_indices]

# Plot cost (1 - accuracy) evolution
plt.figure()
plt.plot(optimizer.cost_history, label='Cost (1 - CV Acc)')
plt.xlabel('Iteration')
plt.ylabel('Cost')
plt.title('PSO Feature Selection Progress')
plt.legend()
plt.tight_layout()
plt.show()

# Evaluate final model on test set
gnb_final = DecisionTreeClassifier(random_state=42)
gnb_final.fit(X_train[:, selected_mask], y_train)
test_accuracy = gnb_final.score(X_test[:, selected_mask], y_test)

print(f"Best CV accuracy (train): {(1 - total_cost):.4f}")
print(f"Test set accuracy: {test_accuracy:.4f}")
print(f"Selected feature indices: {selected_indices}")
print(f"Selected feature names: {selected_names}")


# PSO - Gradient Boosting

# In[2]:


import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from hyperopt import fmin, tpe, hp, Trials
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score, train_test_split
from pyswarms.discrete import BinaryPSO



X = df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).values
y = df['GOSE_5class'].values
le = LabelEncoder()
y_enc = le.fit_transform(y)
feature_names = list(df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0','ID'], axis=1).columns)


n_features = X.shape[1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

# PSO parameters
n_particles = 40      # number of particles in the swarm
n_iterations = 100     # number of iterations
options = {
    'c1': 0.5,        # cognitive parameter
    'c2': 0.3,        # social parameter
    'w': 0.9,         # inertia weight
    'k': 30,          # number of neighbors (must be <= n_particles)
    'p': 2            # Minkowski p-norm (p=2 is Euclidean)
}

# Define objective function (to minimize): 1 - CV accuracy

def fitness_function(x):
    """
    x: binary matrix of shape (n_particles, n_features)
    returns: array of cost values (1 - accuracy) for each particle
    """
    costs = []
    for particle in x:
        mask = particle.astype(bool)
        if mask.sum() == 0:
            costs.append(1.0)
        else:
            X_sel = X_train[:, mask]
            clf = XGBClassifier(
        tree_method='gpu_hist', predictor='gpu_predictor',
        random_state=42, use_label_encoder=False, eval_metric='mlogloss'
    )
            scores = cross_val_score(clf, X_sel, y_train, cv=5, scoring='accuracy')
            costs.append(1 - scores.mean())
    return np.array(costs)

# Initialize Binary PSO optimizer
optimizer = BinaryPSO(
    n_particles=n_particles,
    dimensions=n_features,
    options=options
)

# Perform optimization
total_cost, best_pos = optimizer.optimize(fitness_function, iters=n_iterations, verbose=True)

# Best solution found
selected_mask = best_pos.astype(bool)
selected_indices = np.where(selected_mask)[0].tolist()
selected_names = [feature_names[i] for i in selected_indices]

# Plot cost (1 - accuracy) evolution
plt.figure()
plt.plot(optimizer.cost_history, label='Cost (1 - CV Acc)')
plt.xlabel('Iteration')
plt.ylabel('Cost')
plt.title('PSO Feature Selection Progress')
plt.legend()
plt.tight_layout()
plt.show()

# Evaluate final model on test set
gnb_final = XGBClassifier(
        tree_method='gpu_hist', predictor='gpu_predictor',
        random_state=42, use_label_encoder=False, eval_metric='mlogloss'
    )
gnb_final.fit(X_train[:, selected_mask], y_train)
test_accuracy = gnb_final.score(X_test[:, selected_mask], y_test)

print(f"Best CV accuracy (train): {(1 - total_cost):.4f}")
print(f"Test set accuracy: {test_accuracy:.4f}")
print(f"Selected feature indices: {selected_indices}")
print(f"Selected feature names: {selected_names}")


# In[ ]:


#not complete


# In[18]:


# Feature selection via Bayesian Optimization (Hyperopt) for GPU XGBoost with train-test split and warning suppression

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from hyperopt import fmin, tpe, hp, Trials
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder


X = df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0'], axis=1).values
y = df['GOSE_5class'].values
le = LabelEncoder()
y_enc = le.fit_transform(y)
feature_names = list(df.drop(['GOSE_5class','fGOSE_5class','F-GOSE','GOSE0'], axis=1).columns)


n_features = X.shape[1]

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

n_features = X_train.shape[1]

# Define search space: binary choice for each feature
space = {f'feat_{i}': hp.choice(f'feat_{i}', [0, 1]) for i in range(n_features)}

# Objective: minimize 1 - CV accuracy of GPU XGBoost

def objective(params):
    mask = np.array([params[f'feat_{i}'] for i in range(n_features)], dtype=bool)
    if not mask.any():
        return {'loss': 1.0, 'status': 'ok'}
    X_sel = X_train[:, mask]
    clf = XGBClassifier(
        tree_method='gpu_hist', predictor='gpu_predictor',
        random_state=42, use_label_encoder=False, eval_metric='mlogloss'
    )
    scores = cross_val_score(clf, X_sel, y_train, cv=5, scoring='accuracy')
    loss = 1 - scores.mean()
    return {'loss': loss, 'status': 'ok'}

# Run Bayesian optimization
trials = Trials()
best = fmin(
    fn=objective,
    space=space,
    algo=tpe.suggest,
    max_evals=50,
    trials=trials,
    rstate=np.random.default_rng(42))

# Extract best mask
best_mask = np.array([best[f'feat_{i}'] for i in range(n_features)], dtype=bool)
selected_indices = np.where(best_mask)[0].tolist()
selected_names = [feature_names[i] for i in selected_indices]

# Plot loss evolution
losses = [t['result']['loss'] for t in trials.trials]
plt.figure()
plt.plot(range(1, len(losses)+1), losses, marker='o')
plt.xlabel('Iteration')
plt.ylabel('Loss (1 - CV Accuracy)')
plt.title('Bayesian Optimization Progress')
plt.tight_layout()
plt.show()

# Train final GPU XGBoost model on selected features
gpu_clf = XGBClassifier(
    tree_method='gpu_hist', predictor='gpu_predictor',
    random_state=42, use_label_encoder=False, eval_metric='mlogloss'
)
gpu_clf.fit(X_train[:, best_mask], y_train)

y_pred_enc = gpu_clf.predict(X_test[:, best_mask])
# Decode predictions back to original labels
y_pred = LabelEncoder().fit(y).inverse_transform(y_pred_enc)
y_true = LabelEncoder().fit(y).inverse_transform(y_test)

# Metrics
train_cv_acc = 1 - min(losses)
test_accuracy = (y_pred == y_true).mean()
print(f"Best CV accuracy (train): {train_cv_acc:.4f}")
print(f"Test set accuracy: {test_accuracy:.4f}")
print(f"Selected feature indices: {selected_indices}")
print(f"Selected feature names: {selected_names}")

# Feature importances from GPU XGBoost
importances = gpu_clf.feature_importances_
for name, importance in zip(selected_names, importances):
    print(f"{name}: {importance:.4f}")

# Confusion matrix
gpu_cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=gpu_cm, display_labels=np.unique(y))
fig, ax = plt.subplots(figsize=(8, 6))
disp.plot(ax=ax)
plt.title('Confusion Matrix on Test Set (GPU XGBoost)')
plt.tight_layout()
plt.show()


# In[11]:


from functools import reduce

all_lists = [a, b, c, d, e, f]

union_feats = sorted(
    reduce(lambda acc, lst: acc.union(lst), all_lists, set())
)
intersection_feats = sorted(
    reduce(lambda acc, lst: acc.intersection(lst), all_lists, set(all_lists[0]))
)

print(f"{len(union_feats)} features in UNION")
print(f"{len(intersection_feats)} features in INTERSECTION")


# In[19]:


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import shap
import matplotlib.pyplot as plt

# 1. Load your data
# df = pd.read_csv("your_data.csv")
# y = df["target"]
# d = [...]   # your list of features in set d
# X = df[d]

# For illustration, let’s pretend you have df, d, and y already:
# X = df[d]
# y = df["target"]

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# It’s best to scale for models like Ridge, KNN, NN:
scaler = StandardScaler().fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# 2. Define your models
models = {
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "Naive Bayes":         GaussianNB(),
    "KNN (k=5)":           KNeighborsClassifier(n_neighbors=5),
    "KNN (k=6)":           KNeighborsClassifier(n_neighbors=6),
    "Neural Net":          MLPClassifier(max_iter=500, random_state=42)
}

# 3. Train & SHAP‐explain
# Prepare a small background dataset for KernelExplainer:
background = shap.sample(X_train_scaled if "scaled" in locals() else X_train, 100)

for name, clf in models.items():
    print(f"\n=== {name} ===")
    # choose appropriate data
    use_scaled = name in ["Ridge", "KNN (k=5)", "KNN (k=6)", "Neural Net"]
    Xtr = X_train_scaled if use_scaled else X_train
    Xte = X_test_scaled  if use_scaled else X_test

    # fit
    clf.fit(Xtr, y_train)

    # 3a. SHAP Explainer
    if hasattr(shap, "TreeExplainer") and isinstance(clf, (RandomForestClassifier, GradientBoostingClassifier)):
        explainer = shap.TreeExplainer(clf)
    else:
        # KernelExplainer can be slow—limit to a subset if needed
        explainer = shap.KernelExplainer(clf.predict_proba, background)

    # compute SHAP values on a subset of test data
    shap_values = explainer.shap_values(Xte[:200])

    # 4. Plot summary
    # for multiclass, shap_values is a list; choose class 1
    vals = shap_values[1] if isinstance(shap_values, list) else shap_values
    shap.summary_plot(vals, Xte[:200], feature_names=d, show=False)
    plt.title(f"SHAP Summary for {name}")
    plt.tight_layout()
    plt.show()


# Results

# In[6]:


import matplotlib
print(matplotlib.get_configdir())
matplotlib.style.available


# In[ ]:




