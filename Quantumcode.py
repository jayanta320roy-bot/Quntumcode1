"""Reproduction script for: Feature Scaling Governs Quantum Kernel SVM Performance
for Sentinel-2 LULC Classification (Nadia District).
Usage: python repro.py CSV_DATA_BY_GEE.csv
Requires: numpy, pandas, scipy, scikit-learn, qiskit, qiskit-machine-learning
Regenerates Tables 1-6 and the sensitivity analysis (Section 5.5)."""
import sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, cohen_kappa_score, f1_score
from scipy.stats import binomtest
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityStatevectorKernel

df = pd.read_csv(sys.argv[1]); F = ['NDVI', 'NDBI', 'NDWI']
X = df[F].values; y = df['landcover'].values
NAMES = ['Water', 'Vegetation', 'Built-up', 'Agriculture', 'Bare land']

def K(a, b=None, reps=2):
    return FidelityStatevectorKernel(feature_map=ZZFeatureMap(3, reps=reps)).evaluate(a, b)
def qsvm(a, b, ya, s, reps=2, C=1):
    a, b = a * s, b * s
    return SVC(kernel='precomputed', C=C).fit(K(a, reps=reps), ya).predict(K(b, a, reps=reps))
def report(name, t, p):
    cm = confusion_matrix(t, p)
    print(f"\n{name}: OA={100*accuracy_score(t,p):.2f}%  kappa={cohen_kappa_score(t,p):.3f}  macroF1={f1_score(t,p,average='macro'):.3f}")
    print("  PA%:", np.round(100*np.diag(cm)/cm.sum(1), 1)); print("  UA%:", np.round(100*np.diag(cm)/cm.sum(0), 1)); print(cm)
def mcnemar(t, p1, p2):
    a, b = int(np.sum((p1 == t) & (p2 != t))), int(np.sum((p1 != t) & (p2 == t)))
    return a, b, (binomtest(a, a + b).pvalue if a + b else 1.0)

print("=== Table 1: samples and index means ===")
print(df.groupby('landcover')[F].agg(['count', 'mean', 'std']).round(3))

print("\n=== Tables 2-4: original split (seed 42) ===")
Xs = StandardScaler().fit_transform(X)            # original notebook: scaler on all data
a, b, ya, yb = train_test_split(Xs, y, test_size=0.3, random_state=42, stratify=y)
p_svm = SVC(kernel='rbf').fit(a, ya).predict(b); p_q1 = qsvm(a, b, ya, 1.0)
report("RBF-SVM (original)", yb, p_svm); report("QSVM original s=1", yb, p_q1)
off = K(a); print("mean off-diagonal kernel (s=1):", round(off[~np.eye(len(off), dtype=bool)].mean(), 3))
a, b, ya, yb = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
sc = StandardScaler().fit(a); a, b = sc.transform(a), sc.transform(b)  # leakage-free
p_q3 = qsvm(a, b, ya, 0.3); report("QSVM tuned s=0.3", yb, p_q3)
print("McNemar SVM vs QSVM s=1 (svm-only, q-only, p):", mcnemar(yb, p_svm, p_q1))
print("McNemar SVM vs QSVM s=0.3:", mcnemar(yb, p_svm, p_q3))

def splits(XX, yy, n=10):
    for seed in range(n):
        a, b, ya, yb = train_test_split(XX, yy, test_size=0.3, random_state=seed, stratify=yy)
        sc = StandardScaler().fit(a); yield sc.transform(a), sc.transform(b), ya, yb

print("\n=== Table 5: scaling sweep (10 splits) ===")
for C in [1, 10]:
    for s in [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]:
        for r in [1, 2]:
            acc, offd = [], []
            for a, b, ya, yb in splits(X, y):
                acc.append(accuracy_score(yb, qsvm(a, b, ya, s, r, C)))
                Ka = K(a * s, reps=r); offd.append(Ka[~np.eye(len(Ka), dtype=bool)].mean())
            print(f"C={C:<2} s={s:<4} r={r}  OA={100*np.mean(acc):.1f} ± {100*np.std(acc):.1f}  offdiag={np.mean(offd):.3f}")

print("\n=== Table 6: classifier comparison (10 splits) ===")
models = {"RBF-SVM C=1": lambda a, b, ya: SVC().fit(a, ya).predict(b),
          "RBF-SVM C=10": lambda a, b, ya: SVC(C=10).fit(a, ya).predict(b),
          "Random forest": lambda a, b, ya: RandomForestClassifier(300, random_state=0).fit(a, ya).predict(b),
          "QSVM s=1 r=2 C=1": lambda a, b, ya: qsvm(a, b, ya, 1.0),
          "QSVM s=0.3 r=2 C=1": lambda a, b, ya: qsvm(a, b, ya, 0.3),
          "QSVM s=0.1 r=1 C=10": lambda a, b, ya: qsvm(a, b, ya, 0.1, 1, 10)}
for n, m in models.items():
    acc, kap = [], []
    for a, b, ya, yb in splits(X, y):
        p = m(a, b, ya); acc.append(accuracy_score(yb, p)); kap.append(cohen_kappa_score(yb, p))
    print(f"{n:<22} OA={100*np.mean(acc):.1f} ± {100*np.std(acc):.1f}  kappa={np.mean(kap):.3f}")

print("\n=== Section 5.5: sensitivity (doubtful Water samples removed) ===")
bad = (df.landcover == 0) & ((df.NDWI < 0) | (df.NDVI > 0.2)); d = df[~bad]
X2, y2 = d[F].values, d.landcover.values; print("removed:", int(bad.sum()), "remaining:", len(d))
for n in ["RBF-SVM C=1", "QSVM s=0.3 r=2 C=1"]:
    acc = [accuracy_score(yb, models[n](a, b, ya)) for a, b, ya, yb in splits(X2, y2)]
    print(f"{n:<22} OA={100*np.mean(acc):.1f} ± {100*np.std(acc):.1f}")
