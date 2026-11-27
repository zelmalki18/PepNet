import pandas as pd
import numpy as np
from sklearn.model_selection import ParameterGrid
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

# Import data
df = pd.read_csv('../data/cycpeptdb_clean.csv', header=0)
filtered_df = df[df['Permeability'] != -10]

# Use the canonical train/val/test split (data/split_assignment.csv, written by
# 00_Split_Assignment.py) so the descriptor baseline is evaluated on the exact
# same held-out peptides as PepNet and ViT, not an independently-drawn split.
split_df = pd.read_csv('../data/split_assignment.csv')[['ID', 'split']]
filtered_df = filtered_df.merge(split_df, on='ID', how='inner')
assert len(filtered_df) == len(split_df), (
    "cycpeptdb_clean.csv and split_assignment.csv disagree on which peptides have "
    "Permeability != -10 - rerun 00_Split_Assignment.py"
)

# Select the desired columns. Beyond the original hand-picked descriptors and
# functional-group counts, this adds CHCl3_3DPSA/H2O_3DPSA (the 3D polar surface area of
# the lowest-energy conformer in a membrane-like vs. aqueous environment) and their
# difference, a proxy for the well-documented "chameleonic" behavior of cyclic peptides
# (intramolecular H-bonding lets them bury polar groups and present a much smaller PSA to
# a membrane than to water - see e.g. the CycPeptMPDB paper this dataset comes from, Li
# et al. 2023, J. Chem. Inf. Model. 63(7), 2240-2250). An ablation (see
# scripts/10_Descriptor_Ablation.py, results/metrics_Descriptor_Ablation.txt) found this
# feature set beats both the original hand-picked set alone and a kitchen-sink set of
# all 215 available descriptor columns, and that CHCl3_3DPSA/H2O_3DPSA are the two most
# important features in a Random Forest trained on the full descriptor set - despite
# having ~0 linear correlation with the target on their own, consistent with a real but
# conditional/nonlinear effect rather than coincidence.
columns = ['TPSA',
           'MolWt',
           'NumHAcceptors',
           'NumHDonors',
           'NumRotatableBonds',
           'MaxPartialCharge',
           'MinPartialCharge',
           'NHOHCount',
           'NOCount',
           'NumHeteroatoms',
           'NumSaturatedCarbocycles',
           'NumSaturatedHeterocycles',
           'NumSaturatedRings',
           'RingCount',
           'CHCl3_3DPSA',
           'H2O_3DPSA',
           'qed',
           'PC1',
           'PC2',
           'MolLogP'] + [col for col in filtered_df.columns if col.startswith('fr_')]

filtered_df = filtered_df.copy()
filtered_df['chameleonicity_delta'] = filtered_df['H2O_3DPSA'] - filtered_df['CHCl3_3DPSA']
columns = columns + ['chameleonicity_delta']

# Create the feature matrix and target vector
X = filtered_df[columns].values
y = filtered_df['Permeability'].values
split = filtered_df['split'].values

# Split the data into train, validation, and test sets using the canonical assignment
X_train, y_train = X[split == 'train'], y[split == 'train']
X_val, y_val = X[split == 'val'], y[split == 'val']
X_test, y_test = X[split == 'test'], y[split == 'test']

# CHCl3_3DPSA/H2O_3DPSA are ~8% missing (not every peptide in CycPeptMPDB has a
# computed 3D conformer); median-impute using train statistics only.
imputer = SimpleImputer(strategy='median')
X_train = imputer.fit_transform(X_train)
X_val = imputer.transform(X_val)
X_test = imputer.transform(X_test)

# Standardize the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

param_grids = {
    'Ridge': {
        'alpha': [0.01, 0.1, 1, 10, 100]
    },
    'Lasso': {
        'alpha': [0.01, 0.1, 1, 10, 100]
    },
    'Random Forest Regressor': {
        'n_estimators': [50, 100, 200],
        'max_features': ['sqrt', 'log2', None],
        'max_depth': [None, 10, 20, 30]
    },
    'Gradient Boosting Regressor': {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 5, 7],
        'max_leaf_nodes': [None, 10, 20],
    }
}

models = {
    'Linear Regression': LinearRegression(),
    'Ridge': Ridge(),
    'Lasso': Lasso(),
    'Random Forest Regressor': RandomForestRegressor(random_state=42),
    'Gradient Boosting Regressor': GradientBoostingRegressor(random_state=42)
}

# Initialize a dictionary to store results
results = {}
fitted_models = {}

# Train and evaluate each model. Hyperparameters are selected by explicit validation-set
# MSE (fit each candidate config on X_train, score it on X_val, keep the best) rather than
# GridSearchCV's internal k-fold CV on the training set alone: the latter picks whichever
# config generalizes best *within* the training folds, which isn't guaranteed to be the
# config that generalizes best to our actual held-out validation set, and we already have
# a dedicated validation split for exactly this purpose. This also matches how
# hyperparameters are selected for PepNet/GNN elsewhere in this repo (05_Train_PepNet.py,
# 09_Train_GNN.py): fit on train, pick the config with the best validation score, touch
# the test set only once at the end.
for name, model in models.items():
    if name in param_grids:
        print(f"Searching hyperparameters for {name}...")
        best_model, best_params, best_val_mse = None, None, float('inf')
        for params in ParameterGrid(param_grids[name]):
            candidate = model.__class__(random_state=42, **params) if hasattr(model, 'random_state') else model.__class__(**params)
            candidate.fit(X_train, y_train)
            val_mse = mean_squared_error(y_val, candidate.predict(X_val))
            if val_mse < best_val_mse:
                best_model, best_params, best_val_mse = candidate, params, val_mse
        print(f"Best parameters for {name}: {best_params}")
    else:
        best_model = model
        best_model.fit(X_train, y_train)  # Fit the model if no hyperparameter tuning is needed

    fitted_models[name] = best_model

    # Predict on validation set
    y_val_pred = best_model.predict(X_val)

    # Calculate metrics
    mse = mean_squared_error(y_val, y_val_pred)
    mae = mean_absolute_error(y_val, y_val_pred)
    r2 = r2_score(y_val, y_val_pred)

    # Store the results
    results[name] = {"MSE": mse, "MAE": mae, "R2": r2}

# Print the results
for name, metrics in results.items():
    print(f"{name}:")
    print(f"  MSE: {metrics['MSE']}")
    print(f"  MAE: {metrics['MAE']}")
    print(f"  R2: {metrics['R2']}")
    print()

# Select the model with the lowest validation MSE across ALL candidates (not just
# whichever model happened to be fit last in the dict), then evaluate it once on
# the held-out test set.
best_name = min(results, key=lambda n: results[n]["MSE"])
best_model = fitted_models[best_name]
y_test_pred = best_model.predict(X_test)
test_mse = mean_squared_error(y_test, y_test_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)
test_r2 = r2_score(y_test, y_test_pred)
test_acc = np.mean(np.abs(y_test_pred - y_test) < 0.15 * np.abs(y_test))

print(f"Best model by validation MSE: {best_name}")
print("Test set evaluation (Best Model):")
print(f"  MSE: {test_mse}")
print(f"  MAE: {test_mae}")
print(f"  R2: {test_r2}")
print(f"  Accuracy (within 15%): {test_acc * 100:.2f}%")

with open('../results/metrics_Baseline.txt', 'w') as f:
    f.write(f"Best model (selected by validation MSE): {best_name}\n")
    f.write(f"Test MSE: {test_mse:.4f}\n")
    f.write(f"Test MAE: {test_mae:.4f}\n")
    f.write(f"Test R2: {test_r2:.4f}\n")
    f.write(f"Test accuracy (within 15%): {test_acc * 100:.2f}%\n\n")
    f.write("Validation metrics for all candidate models:\n")
    for name, metrics in results.items():
        f.write(f"  {name}: MSE={metrics['MSE']:.4f}, MAE={metrics['MAE']:.4f}, R2={metrics['R2']:.4f}\n")

pd.DataFrame({"True Values": y_test, "Predicted Values": y_test_pred}).to_csv(
    '../results/predictions_Baseline.csv', index=False
)

