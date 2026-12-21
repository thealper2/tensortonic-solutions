import numpy as np
from sae_lab import STORIES, VOCAB, D_MLP, run_model, average_loss, loss_change, context

print(f"{len(STORIES)} short stories, {STORIES.shape[1]} tokens each")
print(f"The model has one layer with {D_MLP} MLP neurons")
print("".join(VOCAB[t] for t in STORIES[0][:40]))

def collect_mlp_activations(batch=32):
    pieces = []
    for start in range(0, len(STORIES), batch):
        chunk = STORIES[start:start + batch]
        _, acts = run_model(chunk, stop_at_mlp=True)
        pieces.append(acts.reshape(-1, D_MLP).astype(np.float32))
    return np.concatenate(pieces, axis=0)


ACTS = collect_mlp_activations()
assert ACTS.shape == (STORIES.size, D_MLP), "Expected one row of 512 values per token"
assert ACTS.dtype == np.float32, "Return float32 activations"
print("Activation matrix:", ACTS.shape)
print(f"Neurons above zero per token: {(ACTS > 0).sum(1).mean():.0f} of {D_MLP}")

# Rescale so an average activation vector has squared length D_MLP; this keeps the
# sparsity coefficient meaningful whatever the model's raw activation size is.
SCALE = float(np.sqrt(D_MLP / (ACTS ** 2).sum(1).mean()))
X = ACTS * SCALE
LOCS = np.indices(STORIES.shape).reshape(2, -1).T  # row i of X is token LOCS[i] = (story, position)
print(f"Scale {SCALE:.3f}; mean squared length is now {(X ** 2).sum(1).mean():.0f}")

def sae_forward(x, w_enc, b_enc, w_dec, b_dec):
    centered = x - b_dec
    pre_activation = centered @ w_enc + b_enc
    features = np.maximum(0.0, pre_activation)
    reconstruction = features @ w_dec + b_dec

    return {
        "features": features.astype(np.float64),
        "reconstruction": reconstruction.astype(np.float64),
    }

_out = sae_forward(np.array([[2.0, 0.0]]), np.array([[1.0, -1.0], [0.0, 1.0]]), np.zeros(2),
                   np.eye(2), np.array([1.0, 0.0]))
assert np.allclose(_out["features"], [[1.0, 0.0]]), "Check the encoder: subtract b_dec, project, add b_enc, ReLU"
assert np.allclose(_out["reconstruction"], [[2.0, 0.0]]), "Check the decoder: features @ w_dec + b_dec"
print("sae_forward matches the worked example")

def sae_loss(x, reconstruction, features, l1_coefficient):
    recon_loss = float(np.mean((x - reconstruction) ** 2))
    sparse_loss = float(np.mean(np.sum(np.abs(features), axis=1)))
    total = recon_loss + float(l1_coefficient) * sparse_loss

    return {
        "reconstruction": recon_loss,
        "sparsity": sparse_loss,
        "total": total,
    }


_l = sae_loss(np.array([[1.0, 2.0]]), np.array([[0.0, 2.0]]), np.array([[2.0, 0.0, 1.0]]), 0.1)
assert abs(_l["reconstruction"] - 0.5) < 1e-9, "Average the squared error over every entry"
assert abs(_l["sparsity"] - 3.0) < 1e-9, "Sum features per sample, then average over samples"
assert abs(_l["total"] - 0.8) < 1e-9, "Add the weighted sparsity term to the reconstruction term"
print("sae_loss matches the worked example")

from sae_lab import init_sae, sae_gradients, adam_step

N_FEATURES, L1, STEPS, BATCH = 256, 0.004, 80, 256
params, optimizer = init_sae(N_FEATURES, X)
rng = np.random.default_rng(0)

for step in range(1, STEPS + 1):
    x = X[rng.integers(0, len(X), BATCH)]
    out = sae_forward(x, **params)
    adam_step(params, optimizer, sae_gradients(x, params, out, L1), step)
    if step % 16 == 0:
        l = sae_loss(x, out["reconstruction"], out["features"], L1)
        print(f"step {step:3d}  reconstruction {l['reconstruction']:.4f}  sparsity {l['sparsity']:5.1f}  total {l['total']:.4f}")
        
from sae_lab import load_full_sae

# Same code as above, 1024 features, trained for much longer on more stories.
params = load_full_sae()
N_FEATURES = params["w_enc"].shape[1]
print(f"Full SAE: {N_FEATURES} features")

def activation_statistics(features, threshold):
    firing = (features > threshold).astype(np.float64)
    frequency = firing.mean(axis=0)
    dead_features = [int(i) for i in np.flatnonzero(frequency == 0.0)]
    return {
        "frequency": frequency.astype(np.float64),
        "dead_features": dead_features,
    }

H = np.empty((len(X), N_FEATURES), np.float32)  # feature strengths for every token
for i in range(0, len(X), 4096):
    H[i:i + 4096] = sae_forward(X[i:i + 4096], **params)["features"]

stats = activation_statistics(H, 0.0)
FREQ = stats["frequency"]
assert FREQ.shape == (N_FEATURES,), "Return one frequency per feature"
assert FREQ.min() >= 0 and FREQ.max() <= 1, "Frequencies are fractions between 0 and 1"
print(f"Dead features: {len(stats['dead_features'])} of {N_FEATURES}")
print(f"The most common feature fires on {FREQ.max():.1%} of tokens")

l0 = float((H > 0).sum(axis=1).mean())
assert l0 is not None and 1 <= l0 <= 100, "Average the number of positive entries in each row of H"

x_hat = H[::5] @ params["w_dec"] + params["b_dec"]
explained = 1 - ((X[::5] - x_hat) ** 2).sum() / ((X[::5] - X.mean(0)) ** 2).sum()


def replace_mlp_with_sae(acts):
    flat = acts.reshape(-1, D_MLP) * SCALE
    return (sae_forward(flat, **params)["reconstruction"] / SCALE).reshape(acts.shape)


base = average_loss()
with_sae = average_loss(replace_mlp_with_sae)
without_mlp = average_loss(lambda acts: np.zeros_like(acts))
recovered = (without_mlp - with_sae) / (without_mlp - base)

print(f"Active features per token (L0): {l0:.1f} of {N_FEATURES}")
print(f"Variance explained:             {explained:.1%}")
print(f"Loss  model {base:.3f}  |  MLP replaced by SAE {with_sae:.3f}  |  MLP removed {without_mlp:.3f}")
print(f"Loss recovered by the SAE:      {recovered:.1%}")

def top_activating_examples(features, texts, feature_index, k, min_activation):
    column = features[:, feature_index]
    eligible = []
    for i in range(column.shape[0]):
        score = float(column[i])
        if score > min_activation:
            eligible.append((i, score))
    eligible.sort(key=lambda pair: (-pair[1], pair[0]))
    eligible = eligible[:k]
    return [
        {"index": int(i), "text": texts[i], "activation": float(score)}
        for i, score in eligible
    ]


_top = top_activating_examples(np.array([[0.0, 2.0], [1.0, 3.0], [4.0, 3.0]]), ["a", "b", "c"], 1, 2, 0.0)
assert [r["index"] for r in _top] == [1, 2], "Sort by activation, breaking ties by the earlier row"
TEXTS = [context(s, p) for s, p in LOCS]  # the text around every token
print("top_activating_examples matches the worked example")

from sae_lab import candidate_features

print("Features worth reading:", candidate_features(H, FREQ))

FEATURE = 92
print(f"\nFeature {FEATURE} fires on {FREQ[FEATURE]:.2%} of tokens. Its strongest examples:")
shown = set()
for ex in top_activating_examples(H, TEXTS, FEATURE, 60, 0.0):
    if ex["text"] not in shown and len(shown) < 12:
        shown.add(ex["text"])
        print(f"  {ex['activation']:6.2f}  {ex['text']}")
        
LABEL = "tokens that directly follow the word 'not' or negation word"


def matches_label(story, pos):
    if pos == 0:
        return False
    prev_id = STORIES[story][pos - 1]
    prev_word = VOCAB[prev_id].strip().lower()
    return prev_word in {"not", "n't", "no", "never", "nothing", "none", "neither", "nor"}


assert LABEL, "Write one sentence describing what the feature detects"
_i = int(np.argmax(H[:, FEATURE]))
print(f'Label: "{LABEL}"')
print(f"Strongest example: {TEXTS[_i]}  ->  matches_label = {matches_label(*LOCS[_i])}")

fires = H[:, FEATURE] > 0.2 * H[:, FEATURE].max()  # strong firings; weak ones are mostly noise
predicted = np.array([matches_label(s, p) for s, p in LOCS])
precision = (fires & predicted).sum() / max(fires.sum(), 1)
recall = (fires & predicted).sum() / max(predicted.sum(), 1)

print(f"Precision (strong firings that match the label): {precision:.1%}")
print(f"Recall (label tokens where the feature fires):   {recall:.1%}")
print("\nFires strongly, but does not match the label:")
for i in np.flatnonzero(fires & ~predicted)[:5]:
    print(f"  {H[i, FEATURE]:6.2f}  {TEXTS[i]}")
print("\nMatches the label, but does not fire:")
for i in np.flatnonzero(~fires & predicted)[:5]:
    print(f"          {TEXTS[i]}")
    
def ablate(feature):
    """Returns an mlp_hook that removes one feature and keeps everything else, including the SAE's error.

    Decoding with that feature set to zero and adding the error back equals the original activation
    minus h_f * w_dec[f], so only the feature's own encoder column is needed."""
    def hook(acts):
        flat = acts.reshape(-1, D_MLP) * SCALE
        encoder_col = params["w_enc"][:, feature]
        decoder_row = params["w_dec"][feature]
        h_f = np.maximum(0.0, (flat - params["b_dec"]) @ encoder_col + params["b_enc"][feature])
        edited = flat - np.outer(h_f, decoder_row)
        return (edited / SCALE).reshape(acts.shape)
    return hook


_acts = np.random.default_rng(0).normal(size=(1, 4, D_MLP)).astype(np.float32)
assert ablate(FEATURE)(_acts).shape == _acts.shape, "Return activations with the original shape"
print("ablate returns edited activations of the right shape")

def ablation_effect(feature):
    """Average loss change at the tokens where the feature fires strongly."""
    return loss_change(ablate(feature), H[:, feature] > 0.2 * H[:, feature].max())


effect = ablation_effect(FEATURE)
print(f"Feature {FEATURE}:  loss change where it fires {effect:+.3f}")
print(f"Feature 198 (fires on upon in Once upon a time): {ablation_effect(198):+.3f}")

rng = np.random.default_rng(1)
similar = np.flatnonzero((np.abs(FREQ - FREQ[FEATURE]) < FREQ[FEATURE]) & (np.arange(N_FEATURES) != FEATURE))
controls = [ablation_effect(int(f)) for f in rng.choice(similar, 3, replace=False)]
print(f"Random features that fire about as often: {', '.join(f'{c:+.3f}' for c in controls)}")

VERDICT = "unclear"
REASON = (
    f"Precision {precision:.3f} and recall {recall:.3f} show the label does not cleanly match "
    f"where feature {FEATURE} fires, and its ablation effect {effect:.3f} is close to the random "
    f"controls {[round(c, 3) for c in controls]}, so the evidence is isconclusive."
)

assert VERDICT in ("supported", "refuted", "unclear"), 'Choose "supported", "refuted", or "unclear"'
assert REASON, "Explain the verdict in one sentence using your numbers"
print({"feature": FEATURE, "label": LABEL, "precision": round(float(precision), 3),
       "recall": round(float(recall), 3), "ablation_effect": round(effect, 3),
       "random_controls": [round(c, 3) for c in controls], "verdict": VERDICT, "reason": REASON})