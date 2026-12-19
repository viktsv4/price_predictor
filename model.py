import os
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "2"

from copy import copy
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier
import csv
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from features import extract


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load():
    train, val, test = [read(name + ".csv") for name in ("train", "val", "test")]
    excluded = {r["payload"] for r in val + test}
    seen = set()
    unique = []
    for r in train:
        if r["payload"] not in excluded and r["payload"] not in seen:
            unique.append(r)
            seen.add(r["payload"])
    print("Диалоги после исключения повторов:", len(unique), len(val), len(test))
    return unique, val, test


class Data:
    def __init__(self, rows, extractor=extract):
        self.rows = rows
        self.vertical = np.array([r["vertical"] for r in rows])
        self.target = np.array([r.get("target", "NONE") for r in rows], dtype=object)
        self.index, candidates = [], []
        for i, row in enumerate(rows):
            for x in extractor(row):
                self.index.append(i)
                candidates.append(x)
        self.index = np.asarray(self.index, dtype=int)
        self.raw = np.array([x.raw for x in candidates], dtype=object)
        self.y = self.raw == self.target[self.index]
        self.numeric = np.asarray([x.numeric for x in candidates], dtype=float)
        self.cats = np.array([x.categorical for x in candidates], dtype=object)
        self.chars = np.array([x.chars for x in candidates], dtype=object)
        self.words = np.array([x.words for x in candidates], dtype=object)
        self.starts = np.flatnonzero(np.diff(self.index, prepend=-1))

    def best(self, scores):
        maxima = np.full(len(self.rows), -1.)
        maxima[self.index[self.starts]] = np.maximum.reduceat(scores, self.starts)
        chosen = scores == maxima[self.index]
        answer = np.full(len(self.rows), "NONE", dtype=object)
        answer[self.index[chosen]] = self.raw[chosen]
        return maxima, answer


def fit_predict(data, train, predict):
    x = data.numeric
    y = data.y[train]
    scaler = StandardScaler().fit(x[train])
    num = csr_matrix(np.clip(scaler.transform(x), -4, 4) * 0.13)
    encoder = DictVectorizer().fit(data.cats[train])
    cats = encoder.transform(data.cats) * 0.35
    columns = []
    for text, analyzer, ngrams, scale in [(data.chars, "char", (2, 5), 2.8),
                                         (data.words, "word", (1, 2), 2.0)]:
        vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngrams,
                                     min_df=3, sublinear_tf=True)
        vectorizer.fit(text[train])
        def matrix(idx):
            return hstack([vectorizer.transform(text[idx])*scale, cats[idx], num[idx]],
                          format="csr")
        model = LogisticRegression(C=2, solver="liblinear", max_iter=300, random_state=42)
        model.fit(matrix(train), y)
        columns.append(model.predict_proba(matrix(predict))[:, 1])
    trees = HistGradientBoostingClassifier(max_iter=220, learning_rate=.075,
                  max_leaf_nodes=20, l2_regularization=2, early_stopping=False, random_state=42)
    trees.fit(x[train], y)
    columns.append(trees.predict_proba(x[predict])[:, 1])
    return np.column_stack(columns)


def base(data, tr, te):
    first = fit_predict(data, tr, te)
    model = ExtraTreesClassifier(n_estimators=220, max_features="sqrt", min_samples_leaf=2,
                                 random_state=17, n_jobs=3)
    model.fit(data.numeric[tr], data.y[tr])
    return np.column_stack((first, model.predict_proba(data.numeric[te])[:, 1]))


def meta_features(data, p):
    avg = p.mean(axis=1)
    rivals = np.zeros((len(p), 12))
    for start, stop in zip(data.starts, np.r_[data.starts[1:], len(p)]):
        if stop - start < 2:
            continue
        order = np.argsort(-avg[start:stop]) + start
        first = order[0]
        second = next((j for j in order if data.raw[j]!=data.raw[first]), None)
        if second is None:
            continue
        for i in range(start, stop):
            j = first if data.raw[i]!=data.raw[first] else second
            delta = data.numeric[i, 6] - data.numeric[j, 6]
            rivals[i] = [*p[j], avg[j], avg[i]-avg[j], float(i>j), delta, abs(delta),
                         float(delta>0), float(abs(delta)<.7), float(delta>0 and delta<.7)]
    return np.column_stack([p, avg, p.std(axis=1), logit(np.clip(p,.001,.999)),
                            rivals, data.numeric[:,:4], data.numeric[:,6]])


def subset(data, start, stop):
    part = copy(data)
    bounds = slice(*np.searchsorted(data.index, [start,stop]))
    for key in ("numeric", "raw", "y", "cats", "chars", "words"):
        setattr(part, key, getattr(data, key)[bounds])
    part.index = data.index[bounds]-start
    part.starts = np.flatnonzero(np.diff(part.index, prepend=-1))
    part.rows = data.rows[start:stop]
    part.target = data.target[start:stop]
    part.vertical = data.vertical[start:stop]
    return part


def stack(data, pred, model):
    return expit(meta_features(data, pred) @ model["coef"] + model["intercept"])
