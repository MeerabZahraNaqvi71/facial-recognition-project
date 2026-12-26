"""Part C: testing only, no training."""
import json, os, random
import cv2, numpy as np, matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.manifold import TSNE
from face import embed, centroid, save_person

random.seed(42)
os.makedirs("results", exist_ok=True)
split = json.load(open("saved_model/split.json"))
DATA = "data/lfw_cropped"

def load(person):
    folder = os.path.join(DATA, person)
    files = sorted(os.listdir(folder))[:20]
    return embed([cv2.imread(os.path.join(folder, f)) for f in files])

def pairs(data, n=3000):               # half same-person, half different
    many = [p for p in data if len(data[p]) > 1]
    dist, same = [], []
    for _ in range(n):
        a, b = random.sample(list(data[random.choice(many)]), 2)
        dist.append(np.linalg.norm(a - b)); same.append(1)
        p, q = random.sample(list(data), 2)
        dist.append(np.linalg.norm(random.choice(data[p]) - random.choice(data[q]))); same.append(0)
    return np.array(dist), np.array(same)

val = {p: load(p) for p in split["val"]}
test = {p: load(p) for p in split["test"]}

# Verification: choose threshold on VAL, report on TEST
d, s = pairs(val)
thr = float(max(np.linspace(0, 2, 401), key=lambda t: ((d <= t) == s).mean()))
json.dump({"threshold": thr}, open("saved_model/threshold.json", "w"))
d, s = pairs(test)
auc = roc_auc_score(s, -d)
print(f"threshold {thr:.3f} | test accuracy {((d <= thr) == s).mean():.3f} | AUC {auc:.3f}")

fpr, tpr, _ = roc_curve(s, -d)
plt.plot(fpr, tpr); plt.plot([0, 1], [0, 1], "--")
plt.title(f"ROC, AUC={auc:.3f}"); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.savefig("results/roc.png"); plt.close()
plt.hist(d[s == 1], 50, alpha=0.6, label="same"); plt.hist(d[s == 0], 50, alpha=0.6, label="different")
plt.axvline(thr, color="k"); plt.legend(); plt.savefig("results/distances.png"); plt.close()

# Identification: gallery = centroid of 5 images, query = the rest
gallery = {p: centroid(e[:5]) for p, e in test.items() if len(e) > 5}
names, cents = list(gallery), np.array(list(gallery.values()))
def nearest(e):
    dd = np.linalg.norm(cents - e, axis=1); i = dd.argmin()
    return (names[i] if dd[i] <= thr else "Unknown"), dd[i]
queries = [(p, e) for p in names for e in test[p][5:]]
print("known identification accuracy:", round(np.mean([nearest(e)[0] == p for p, e in queries]), 3))
strangers = random.sample(split["unknown"], min(300, len(split["unknown"])))
print("unknown rejected:", round(np.mean([nearest(load(p)[0])[0] == "Unknown" for p in strangers]), 3))

# Threshold for naming people, using a small gallery like the app's
pool = random.sample(split["unknown"], 600)
tune = [load(p)[0] for p in pool[:300]]
check = [load(p)[0] for p in pool[300:]]

def score(data, others, t):
    rng = random.Random(0)
    people = [p for p in data if len(data[p]) > 5]
    known, unknown = [], []
    for _ in range(50):
        chosen = rng.sample(people, min(6, len(people)))
        cents = np.array([centroid(data[p][:5]) for p in chosen])
        for i, p in enumerate(chosen):
            for e in data[p][5:]:
                d = np.linalg.norm(cents - e, axis=1)
                known.append(d.argmin() == i and d.min() <= t)
        for e in rng.sample(others, 20):
            unknown.append(np.linalg.norm(cents - e, axis=1).min() > t)
    return np.mean(known), np.mean(unknown)

id_thr = float(max(np.linspace(0.3, 1.2, 91), key=lambda t: sum(score(val, tune, t))))
k, u = score(test, check, id_thr)
print(f"naming threshold {id_thr:.2f} | known correct {k:.3f} | unknown rejected {u:.3f}")
json.dump({"threshold": id_thr, "verification_threshold": thr}, open("saved_model/threshold.json", "w"))
# t-SNE of the 8 test people with most images
top = sorted(test, key=lambda p: -len(test[p]))[:8]
points = TSNE(perplexity=15, random_state=42).fit_transform(np.vstack([test[p] for p in top]))
start = 0
for p in top:
    n = len(test[p]); plt.scatter(*points[start:start+n].T, label=p, s=12); start += n
plt.legend(fontsize=6); plt.savefig("results/tsne.png"); plt.close()

# Correct and wrong verification examples
files = {p: sorted(os.listdir(os.path.join(DATA, p)))[:20] for p in test}
found = {True: [], False: []}
people = [p for p in test if len(test[p]) > 1]
for _ in range(3000):
    same = random.random() < 0.5
    p = random.choice(people); q = p if same else random.choice([x for x in test if x != p])
    i = random.randrange(len(test[p])); j = random.randrange(len(test[q]))
    if same and i == j: continue
    dist = np.linalg.norm(test[p][i] - test[q][j])
    ok = (dist <= thr) == same
    if len(found[ok]) < 4:
        found[ok].append((os.path.join(DATA, p, files[p][i]), os.path.join(DATA, q, files[q][j]), dist, same))
for ok, label in [(True, "correct"), (False, "wrong")]:
    fig, ax = plt.subplots(4, 2, figsize=(5, 10))
    for row, (a, b, dist, same) in zip(ax, found[ok]):
        for axis, path in zip(row, (a, b)):
            axis.imshow(cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)); axis.axis("off")
        row[0].set_title(f"{'same' if same else 'different'}, d={dist:.2f}")
    plt.savefig(f"results/{label}.png"); plt.close()

# Your own 5 people
if os.path.isdir("my_gallery"):
    for person in os.listdir("my_gallery"):
        folder = os.path.join("my_gallery", person)
        used = save_person(person, [cv2.imread(os.path.join(folder, f)) for f in os.listdir(folder)])
        print(person, "enrolled with", used, "faces")