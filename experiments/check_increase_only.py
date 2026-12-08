import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import numpy as np, json, joblib, torch
from src.schema import Schema
from src import constraints as C, attacks as A
from src.models_neural import MLP

R, EPS, STEPS, SEED = "results/cicids2017", 0.1, 40, 42
names = json.load(open(f"{R}/processed/feature_names.json"))
sc = joblib.load(f"{R}/processed/scaler.joblib"); B = joblib.load(f"{R}/processed/bounds.joblib")
s = Schema(names); space = A.Space(sc)
X = np.load(f"{R}/processed/x_test.npy").astype(np.float64)
y = np.load(f"{R}/processed/y_test.npy")
fam = np.load(f"{R}/processed/attack_type_test.npy", allow_pickle=True)
nov = np.load(f"{R}/processed/novelty_test.npy")

dev = torch.device("cpu")
arch = json.load(open(f"{R}/models/MLP_arch.json"))
net = MLP(arch["in_dim"], arch["n_classes"], tuple(arch["hidden"]), arch["dropout"]).to(dev)
net.load_state_dict(torch.load(f"{R}/models/MLP.pt", map_location=dev)); mlp = A.TorchModel(net, dev)

sel, _ = A.stratified_attack_sample(X, y, fam, n_total=5000, cap=600, seed=SEED)
x0, y0, f0, n0 = X[sel], y[sel], fam[sel], nov[sel]
thr = float(np.nanmedian(nov[y == 1]))


class IncreaseOnlyBudget(C.RelativeBudget):
    """Attacker may only ADD packets/bytes/time, never remove them.

    Tests whether evasion depends on shrinking flows. If ASR collapses here,
    the leaky lower bound in repair_inequalities is doing real work and must
    be fixed; if ASR is unchanged, it can be documented as a limitation.
    """
    def clamp(self, x_adv, x_orig, bounds):
        out = np.array(x_adv, dtype=np.float64, copy=True)
        for f in self.schema.tier_a:
            j = self.schema.idx[f]
            o = x_orig[:, j]
            out[:, j] = np.clip(out[:, j], o, o * self.k + 1.0)
        return out


for k in (1.5, 5.0):
    for label, cls in (("both directions", C.RelativeBudget),
                       ("increase only ", IncreaseOnlyBudget)):
        bud = cls(s, k=k)
        proj = A.make_projector("consistent", s, B, space, budget=bud)
        adv = A.pgd(mlp, x0, y0, proj, eps=EPS, steps=STEPS, seed=SEED)
        r = A.evaluate_attack(mlp, adv, x0, y0, s, B, space, f0, n0, thr)
        print(f"  k={k:<5} {label}  ASR={r['overall']['asr']:.4f}  "
              f"valid={r['valid_fraction']:.4f}")