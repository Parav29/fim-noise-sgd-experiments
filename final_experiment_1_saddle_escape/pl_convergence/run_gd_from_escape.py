"""PL-convergence test for Final Experiment 1.
Re-trains Eq. (1) exactly as in run_exp1.sh up to iteration --start (inside the region where R_PL >= 0.14), then switches
all noise off and runs full-batch gradient descent, logging L and |grad L|^2 at every step.
If L is PL near these iterates, L_k - L* decays at least like (1 - eta*mu)^k."""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from fim_noise_sgd import SmallCNN, FIMNoiseSGD, load_cifar, full_train_loss

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--start", type=int, default=3000)
ap.add_argument("--eta", type=float, default=0.05)
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
here = os.path.dirname(os.path.abspath(__file__))
X, Y = load_cifar(os.path.join(here, "..", "..", "data"), dev)

# --- identical to fim_noise_sgd.main / train for method fim_noise (init_scale 0.1, lr 0.01, rho1 1e-7, rho2 1e-6, bs 128)
torch.manual_seed(a.seed)
init = {k: 0.1 * v for k, v in SmallCNN().state_dict().items()}
rng = np.random.default_rng(a.seed)
nb = len(X) // 128
batches = [torch.from_numpy(p[i * 128:(i + 1) * 128]).to(dev) for _ in range(50) for p in [rng.permutation(len(X))] for i in range(nb)]
model = SmallCNN("avg").to(dev); model.load_state_dict(init)
opt = FIMNoiseSGD(model.parameters(), lr=0.01, rho1=1e-7, rho2=1e-6, generator=torch.Generator(device=dev).manual_seed(a.seed + 1))
for n in range(a.start):
    if n % 100 == 0:
        full_train_loss(model, X, Y)  # the original run evaluated here; harmless, kept so nothing else differs
    loss = F.cross_entropy(model(X[batches[n]]), Y[batches[n]])
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
L_start = full_train_loss(model, X, Y)
ref = json.load(open(os.path.join(here, "..", "raw_pl", f"E1_smallinit_seed{a.seed}.json")))["fim_noise"]
L_ref = ref["eval_loss"][ref["eval_iters"].index(a.start)]
print(f"L at n={a.start}: {L_start:.6f} (original run {L_ref:.6f})", flush=True)

# --- noise off, full-batch gradient descent
loss_k, g2_k, t0 = [], [], time.time()
for k in range(a.steps + 1):
    model.zero_grad(set_to_none=True)
    L = 0.0
    for i in range(0, len(X), 5000):
        l = F.cross_entropy(model(X[i:i + 5000]), Y[i:i + 5000], reduction="sum") / len(X)
        l.backward(); L += l.item()
    g2 = sum((p.grad ** 2).sum() for p in model.parameters()).item()
    loss_k.append(L); g2_k.append(g2)
    if k % 100 == 0:
        print(f"GD step {k:5d}  L {L:.5f}  |g|^2 {g2:.3e}  R_PL {g2 / (2 * L):.3f}  ({time.time() - t0:.0f}s)", flush=True)
    if k < a.steps:
        with torch.no_grad():
            for p in model.parameters():
                p.sub_(a.eta * p.grad)
json.dump(dict(args=vars(a), L_start=L_start, L_ref=L_ref, loss=loss_k, grad_sq=g2_k), open(a.out, "w"))
