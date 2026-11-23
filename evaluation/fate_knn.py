"""The kNN fate classifier, shared by the scTNT fate readouts and the scNODE baselines."""
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier

KNN_K = 25
KNN_PCA = 50
SEED = 42


def build_knn_classifier(ref_expr, ref_labels, k=KNN_K, n_pcs=KNN_PCA, seed=SEED):
    """The kNN classifier on the PCA of the reference expression, with its PCA and classes."""
    pca = PCA(n_components=n_pcs, random_state=seed)
    ref_pca = pca.fit_transform(ref_expr)
    knn = KNeighborsClassifier(n_neighbors=k, weights='distance').fit(ref_pca, ref_labels)
    return {'pca': pca, 'knn': knn, 'classes_': knn.classes_}


def score_cells(clf, expr, target_class):
    """Per row, P(target_class) from the kNN classifier `clf`."""
    proba = clf['knn'].predict_proba(clf['pca'].transform(expr))
    return proba[:, list(clf['classes_']).index(target_class)]
