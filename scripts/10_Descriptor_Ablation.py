"""Follow-up to the baseline/GNN comparison in the README: does the hand-picked 14
descriptors + functional-group counts used by 07_Baseline.py leave real signal on the
table? The cleaned CSV actually carries 230+ RDKit descriptors (Chi/Kappa shape indices,
PEOE/SMR/SlogP/EState VSA bins, BCUT2D, and a few descriptors specific to the
cyclic-peptide permeability literature) that the original baseline never used.

Of particular interest are CHCl3_3DPSA and H2O_3DPSA: the 3D polar surface area of the
lowest-energy conformer in a low-dielectric (membrane-mimetic) vs. high-dielectric
(aqueous) environment. These track the well-documented "chameleonic" behavior of cyclic
peptides, where intramolecular H-bonding lets a peptide bury polar groups and present a
much smaller PSA to a membrane than it does to water (see e.g. the bRo5/flexibility
literature on macrocycle permeability). The hypothesis: a peptide that can shrink its PSA
a lot going from water to a membrane-like environment should be a better permeator than
one whose PSA stays large and exposed either way, even if neither raw value alone is
very informative.

Before building anything, we checked for two integrity issues:
  - Permeability is a *consolidated* assay column (corr=0.996, 99.1% exact match with
    PAMPA; also derived from Caco2/MDCK/RRCK). Those four columns (plus R_Caco2/R_RRCK)
    are therefore excluded from every feature set below - using them would mean
    predicting Permeability from itself.
  - _3DPSA, EPSA and PSA are >99% missing in this cleaned CSV and are dropped outright;
    CHCl3_3DPSA/H2O_3DPSA are ~92% populated and are median-imputed (fit on the train
    split only).

On a first look, CHCl3_3DPSA, H2O_3DPSA and their delta (H2O - CHCl3, a proxy for
"chameleonicity") each have essentially zero *linear* correlation with Permeability in
this dataset (|r| < 0.02) - much weaker than the single-assay literature would suggest.
Our working explanation is assay heterogeneity: this dataset aggregates ~45 papers and
2 patents across different assay types/protocols (PAMPA dominates at ~90%, but Caco2/
MDCK/RRCK are mixed in), which plausibly dilutes a real but assay-protocol-sensitive
effect. Rather than taking the weak univariate correlation at face value, this script
tests the hypothesis properly: does a nonlinear, multivariate model (Random Forest /
Gradient Boosting, which can pick up interactions a Pearson correlation would miss)
actually benefit from these descriptors once it also has everything else to work with?

Compares three feature sets, evaluated on the same canonical test split as every other
model in this repo:
  A) hand-picked   - the original 07_Baseline.py feature set (14 descriptors + fr_*)
  B) + chameleonic - A, plus CHCl3_3DPSA, H2O_3DPSA, their delta, qed, PC1, PC2, MolLogP
  C) full          - all 217 safe numeric descriptor columns in the cleaned CSV
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('../data/cycpeptdb_clean.csv')
df = df[df['Permeability'] != -10]

split_df = pd.read_csv('../data/split_assignment.csv')[['ID', 'split']]
df = df.merge(split_df, on='ID', how='inner')
assert len(df) == len(split_df)

HANDPICKED = ['TPSA', 'MolWt', 'NumHAcceptors', 'NumHDonors', 'NumRotatableBonds',
              'MaxPartialCharge', 'MinPartialCharge', 'NHOHCount', 'NOCount',
              'NumHeteroatoms', 'NumSaturatedCarbocycles', 'NumSaturatedHeterocycles',
              'NumSaturatedRings', 'RingCount'] + [c for c in df.columns if c.startswith('fr_')]

CHAMELEONIC_EXTRA = ['CHCl3_3DPSA', 'H2O_3DPSA', 'qed', 'PC1', 'PC2', 'MolLogP']

META_AND_LEAKY = {'ID', 'Version', 'Structurally_Unique_ID', 'SMILES', 'HELM', 'HELM_URL',
                  'Sequence', 'Molecule_Shape', 'Permeability', 'split',
                  'PAMPA', 'Caco2', 'MDCK', 'RRCK', 'R_Caco2', 'R_RRCK',
                  'Sequence_LogP', 'Sequence_TPSA',  # per-monomer list-valued, not scalar
                  '_3DPSA', 'EPSA', 'PSA'}  # >99% missing
FULL = [c for c in df.columns if c not in META_AND_LEAKY]

df['chameleonicity_delta'] = df['H2O_3DPSA'] - df['CHCl3_3DPSA']
CHAMELEONIC_EXTRA = CHAMELEONIC_EXTRA + ['chameleonicity_delta']
FULL = FULL + ['chameleonicity_delta']

feature_sets = {
    'A_handpicked': HANDPICKED,
    'B_plus_chameleonic': HANDPICKED + CHAMELEONIC_EXTRA,
    'C_full': FULL,
}

param_grids = {
    'Random Forest': {
        'n_estimators': [100, 200],
        'max_features': ['sqrt', None],
        'max_depth': [None, 20],
    },
    'Gradient Boosting': {
        'n_estimators': [100, 200],
        'learning_rate': [0.05, 0.1],
        'max_depth': [3, 5],
    },
}
models = {
    'Random Forest': RandomForestRegressor(random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(random_state=42),
}


def split_xy(frame, cols):
    X = frame[cols].values
    y = frame['Permeability'].values
    split = frame['split'].values
    return X, y, split


results_summary = []

with open('../results/metrics_Descriptor_Ablation.txt', 'w') as log:
    for set_name, cols in feature_sets.items():
        X, y, split = split_xy(df, cols)
        X_train, y_train = X[split == 'train'], y[split == 'train']
        X_val, y_val = X[split == 'val'], y[split == 'val']
        X_test, y_test = X[split == 'test'], y[split == 'test']

        imputer = SimpleImputer(strategy='median').fit(X_train)
        X_train = imputer.transform(X_train)
        X_val = imputer.transform(X_val)
        X_test = imputer.transform(X_test)

        scaler = StandardScaler().fit(X_train)
        X_train = scaler.transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)

        print(f"\n=== Feature set {set_name} ({len(cols)} features) ===")
        log.write(f"\n=== Feature set {set_name} ({len(cols)} features) ===\n")

        # Hyperparameters are selected by explicit validation-set MSE (fit each candidate
        # config on X_train, score on X_val), not GridSearchCV's internal k-fold CV on
        # the training set - the latter can select a config that doesn't generalize as
        # well to our actual held-out validation/test split. This matches the selection
        # protocol used everywhere else in this repo (07_Baseline.py, 05_Train_PepNet.py,
        # 09_Train_GNN.py).
        best_name, best_val_mse, best_model = None, float('inf'), None
        for name, model in models.items():
            model_best, model_best_params, model_best_val_mse = None, None, float('inf')
            for params in ParameterGrid(param_grids[name]):
                candidate = model.__class__(random_state=42, **params)
                candidate.fit(X_train, y_train)
                val_mse = mean_squared_error(y_val, candidate.predict(X_val))
                if val_mse < model_best_val_mse:
                    model_best, model_best_params, model_best_val_mse = candidate, params, val_mse
            print(f"  {name}: val MSE={model_best_val_mse:.4f}, best params={model_best_params}")
            log.write(f"  {name}: val MSE={model_best_val_mse:.4f}, best params={model_best_params}\n")
            if model_best_val_mse < best_val_mse:
                best_name, best_val_mse, best_model = name, model_best_val_mse, model_best

        test_pred = best_model.predict(X_test)
        test_mse = mean_squared_error(y_test, test_pred)
        test_mae = mean_absolute_error(y_test, test_pred)
        test_r2 = r2_score(y_test, test_pred)
        test_acc = np.mean(np.abs(test_pred - y_test) < 0.15 * np.abs(y_test))

        line = (f"  -> best: {best_name} (val MSE={best_val_mse:.4f}) | "
                f"test MSE={test_mse:.4f} MAE={test_mae:.4f} R2={test_r2:.4f} "
                f"acc(15%)={test_acc*100:.2f}%")
        print(line)
        log.write(line + "\n")

        results_summary.append({
            'feature_set': set_name, 'n_features': len(cols), 'best_model': best_name,
            'val_mse': best_val_mse, 'test_mse': test_mse, 'test_mae': test_mae,
            'test_r2': test_r2, 'test_acc_15pct': test_acc,
        })

        if set_name == 'C_full':
            importances = pd.Series(best_model.feature_importances_, index=cols).sort_values(ascending=False)
            print("\n  Top 15 feature importances (full model):")
            log.write("\n  Top 15 feature importances (full model):\n")
            for feat, imp in importances.head(15).items():
                print(f"    {feat}: {imp:.4f}")
                log.write(f"    {feat}: {imp:.4f}\n")
            importances.to_csv('../results/feature_importance_full.csv', header=['importance'])

pd.DataFrame(results_summary).to_csv('../results/metrics_Descriptor_Ablation_summary.csv', index=False)
print("\nSaved results/metrics_Descriptor_Ablation.txt, "
      "results/metrics_Descriptor_Ablation_summary.csv, "
      "results/feature_importance_full.csv")
