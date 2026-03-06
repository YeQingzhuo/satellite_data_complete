

import numpy as np
from scipy.cluster.vq import kmeans2, vq
from scipy.stats import pearsonr, spearmanr, kendalltau
from scipy.spatial.distance import cdist
import time
import matplotlib.pyplot as plt

# 
def dist_l2(q, x):
    return np.linalg.norm(q - x, ord=2, axis=1) ** 2

def dist_dot(q, x):
    return np.dot(q, x.T)

def dist_cosine(q, x):
    """：1 - """
    q_norm = np.linalg.norm(q)
    x_norm = np.linalg.norm(x, axis=1)
    cos_sim = np.dot(q, x.T) / (q_norm * x_norm + 1e-8)
    return 1 - cos_sim

def dist_manhattan(q, x):
    """"""
    return np.sum(np.abs(q - x), axis=1)

# 
def dist_chebyshev(q, x):
    """："""
    return np.max(np.abs(q - x), axis=1)

def dist_minkowski(q, x, p=3):
    """：Lp，p=1，p=2"""
    return np.sum(np.abs(q - x)**p, axis=1)**(1/p)

def dist_braycurtis(q, x):
    """："""
    numerator = np.sum(np.abs(q - x), axis=1)
    denominator = np.sum(np.abs(q + x), axis=1)
    return numerator / (denominator + 1e-8)

def dist_canberra(q, x):
    """："""
    numerator = np.abs(q - x)
    denominator = np.abs(q) + np.abs(x)
    return np.sum(numerator / (denominator + 1e-8), axis=1)

def dist_correlation(q, x):
    """：1 - """
    # 
    corrs = np.array([pearsonr(q, xi)[0] for xi in x])
    # NaN（）
    corrs = np.nan_to_num(corrs, nan=1.0)
    return 1 - corrs

def dist_jaccard(q, x):
    """Jaccard："""
    # （01，0）
    q_bin = (q > 0).astype(int)
    x_bin = (x > 0).astype(int)
    # 
    intersection = np.sum(q_bin * x_bin, axis=1)
    union = np.sum(np.maximum(q_bin, x_bin), axis=1)
    return 1 - (intersection / (union + 1e-8))

def dist_hamming(q, x):
    """："""
    q_bin = (q > 0).astype(int)
    x_bin = (x > 0).astype(int)
    return np.mean(q_bin != x_bin, axis=1)

def dist_spearman(q, x):
    """Spearman：1 - Spearman"""
    # Spearman
    corrs = np.array([spearmanr(q, xi)[0] for xi in x])
    corrs = np.nan_to_num(corrs, nan=1.0)
    return 1 - corrs

def dist_kendall(q, x):
    """Kendall：1 - Kendall"""
    # Kendall
    corrs = np.array([kendalltau(q, xi)[0] for xi in x])
    corrs = np.nan_to_num(corrs, nan=1.0)
    return 1 - corrs

def dist_mahalanobis(q, x, cov=None):
    """："""
    if cov is None:
        # ，（）
        cov = np.eye(q.shape[0])
    
    # 
    inv_cov = np.linalg.inv(cov)
    q_reshaped = q.reshape(1, -1)
    dists = cdist(q_reshaped, x, 'mahalanobis', VI=inv_cov)[0]
    return dists**2  # ，

def dist_wasserstein(q, x):
    """Wasserstein（Earth Mover's Distance）："""
    # ：（）
    q_norm = q / (np.sum(q) + 1e-8)
    x_norm = x / (np.sum(x, axis=1, keepdims=True) + 1e-8)
    
    # 
    q_cdf = np.cumsum(q_norm)
    x_cdfs = np.cumsum(x_norm, axis=1)
    
    # CDF（Wasserstein）
    dists = np.sum(np.abs(q_cdf - x_cdfs), axis=1)
    return dists

# 
metric_function_map = {
    "l2": dist_l2,
    "dot": dist_dot,
    "cosine": dist_cosine,
    "manhattan": dist_manhattan,
    "chebyshev": dist_chebyshev,
    "minkowski": lambda q, x: dist_minkowski(q, x, p=3),  # p=3
    "braycurtis": dist_braycurtis,
    "canberra": dist_canberra,
    "correlation": dist_correlation,
    "jaccard": dist_jaccard,
    "hamming": dist_hamming,
    "spearman": dist_spearman,
    "kendall": dist_kendall,
    "mahalanobis": lambda q, x: dist_mahalanobis(q, x),  # 
    "wasserstein": dist_wasserstein,
}

# DistanceTable
class CustomDistanceTable:
    """DistanceTable，object"""
    
    def __init__(self, dtable, metric="l2"):
        assert dtable.ndim == 2
        assert dtable.dtype == np.float32
        # metric，
        self.dtable = dtable
        self.metric = metric

    def adist(self, codes):
        """"""
        assert codes.ndim == 2
        N, M = codes.shape
        assert M == self.dtable.shape[0]
        
        # ：
        dists = np.sum(self.dtable[range(M), codes], axis=1)
        
        # ：
        if self.metric == "cosine":
            # dtableM
            dists = dists / (2 * self.dtable.shape[0])  # [0, 1]
        
        return dists

# PQ（nanopq.PQ）
class CustomPQ:
    """PQ"""
    
    def __init__(self, M, Ks=256, metric="l2", verbose=True):
        # metric
        valid_metrics = list(metric_function_map.keys())
        assert metric in valid_metrics, f"metric must be in {valid_metrics}"
        
        # 
        self.M, self.Ks, self.metric, self.verbose = M, Ks, metric, verbose
        self.code_dtype = (
            np.uint8 if Ks <= 2**8 else (np.uint16 if Ks <= 2**16 else np.uint32)
        )
        self.codewords = None
        self.Ds = None
        
        if verbose:
            print(
                "M: {}, Ks: {}, metric: {}, code_dtype: {}".format(
                    M, Ks, self.code_dtype, metric
                )
            )
    
    def fit(self, vecs, iter=20, seed=123):
        """"""
        assert vecs.dtype == np.float32
        assert vecs.ndim == 2
        N, D = vecs.shape
        assert self.Ks < N, "the number of training vector should be more than Ks"
        assert D % self.M == 0, "input dimension must be dividable by M"
        
        np.random.seed(seed)
        if self.verbose:
            print("iter: {}, seed: {}".format(iter, seed))
        
        self.Ds = int(D / self.M)
        self.codewords = np.zeros((self.M, self.Ks, self.Ds), dtype=np.float32)
        
        for m in range(self.M):
            if self.verbose:
                print("Training the subspace: {} / {}".format(m, self.M))
            vecs_sub = vecs[:, m * self.Ds : (m + 1) * self.Ds]
            self.codewords[m], _ = kmeans2(vecs_sub, self.Ks, iter=iter, minit='points')
        
        return self
    
    def encode(self, vecs):
        """PQ"""
        assert vecs.dtype == np.float32
        assert vecs.ndim == 2
        N, D = vecs.shape
        assert D == self.Ds * self.M, "input dimension must be Ds * M"
        
        codes = np.empty((N, self.M), dtype=self.code_dtype)
        for m in range(self.M):
            if self.verbose:
                print("Encoding the subspace: {} / {}".format(m, self.M))
            vecs_sub = vecs[:, m * self.Ds : (m + 1) * self.Ds]
            codes[:, m], _ = vq(vecs_sub, self.codewords[m])
        
        return codes
    
    def decode(self, codes):
        """PQ"""
        assert codes.ndim == 2
        N, M = codes.shape
        assert M == self.M
        assert codes.dtype == self.code_dtype
        
        vecs = np.empty((N, self.Ds * self.M), dtype=np.float32)
        for m in range(self.M):
            vecs[:, m * self.Ds : (m + 1) * self.Ds] = self.codewords[m][codes[:, m], :]
        
        return vecs
    
    def dtable(self, query):
        """"""
        assert query.dtype == np.float32
        assert query.ndim == 1, "input must be a single vector"
        (D,) = query.shape
        assert D == self.Ds * self.M, "input dimension must be Ds * M"
        
        dtable = np.empty((self.M, self.Ks), dtype=np.float32)
        for m in range(self.M):
            query_sub = query[m * self.Ds : (m + 1) * self.Ds]
            dtable[m, :] = metric_function_map[self.metric](query_sub, self.codewords[m])
            
            # 
            if self.metric == "cosine":
                dtable[m, :] = np.maximum(dtable[m, :], 0)
        
        return CustomDistanceTable(dtable, metric=self.metric)





def test_all_metrics(X_3d, query=None):
    """
    PQ
    
    :
        X_3d: ， [batch_size, num_vectors, vector_dim]
        query: ，None
    
    :
        results: 
        query: 
    """
    # 
    np.random.seed(42)
    print("...")
    
    # 
    if X_3d.ndim != 3:
        raise ValueError("X [batch_size, num_vectors, vector_dim]")
    
    batch_size, num_vectors, vector_dim = X_3d.shape
    
    # ，
    # 
    X = X_3d[0].astype(np.float32)
    
    # ，
    if query is None:
        query = np.random.random(vector_dim).astype(np.float32)
    
    # 
    metrics_to_test = [
        "l2", "dot", "cosine", "manhattan", 
        "chebyshev", "minkowski", "braycurtis", "canberra",
        "correlation", "jaccard", "hamming", 
        "spearman", "kendall", "wasserstein"
    ]
    
    # Mahalanobis，
    mahalanobis_cov = np.cov(X.T)
    
    results = {}
    
    for metric in metrics_to_test:
        print(f"\n===  {metric}  ===")
        
        # PQ
        start_time = time.time()
        pq = CustomPQ(M=8, Ks=256, metric=metric, verbose=False)
        
        # 
        pq.fit(X)
        codes = pq.encode(X)
        
        # 
        dtable = pq.dtable(query)
        distances = dtable.adist(codes)
        
        # 
        nearest_indices = np.argsort(distances)[:5]
        nearest_distances = distances[nearest_indices]
        
        elapsed_time = time.time() - start_time
        
        # 
        results[metric] = {
            "nearest_indices": nearest_indices,
            "nearest_distances": nearest_distances,
            "time": elapsed_time
        }
        
        print(f"+: {elapsed_time:.4f}")
        print(":", nearest_indices)
        print(":", [f"{d:.4f}" for d in nearest_distances])
    
    # Mahalanobis
    print(f"\n===  mahalanobis  ===")
    pq = CustomPQ(M=8, Ks=256, metric="l2", verbose=False)  # L2
    pq.fit(X)
    codes = pq.encode(X)
    
    # 
    dtable = np.empty((pq.M, pq.Ks), dtype=np.float32)
    for m in range(pq.M):
        query_sub = query[m * pq.Ds : (m + 1) * pq.Ds]
        # 
        sub_cov = np.cov(pq.codewords[m].T)
        dtable[m, :] = dist_mahalanobis(query_sub, pq.codewords[m], cov=sub_cov)
    
    custom_dtable = CustomDistanceTable(dtable, metric="mahalanobis")
    distances = custom_dtable.adist(codes)
    
    nearest_indices = np.argsort(distances)[:5]
    nearest_distances = distances[nearest_indices]
    elapsed_time = time.time() - start_time
    
    results["mahalanobis"] = {
        "nearest_indices": nearest_indices,
        "nearest_distances": nearest_distances,
        "time": elapsed_time
    }
    
    print(f"+: {elapsed_time:.4f}")
    print(":", nearest_indices)
    print(":", [f"{d:.4f}" for d in nearest_distances])
    
    # 
    return results, query


def calculate_ground_truth(X, query, k=5):
    """L2"""
    distances = cdist([query], X, 'euclidean')[0]
    return np.argsort(distances)[:k], distances[np.argsort(distances)[:k]]

def evaluate_performance(pred_indices, gt_indices, pred_distances, gt_distances):
    """"""
    accuracy = len(set(pred_indices) & set(gt_indices)) / len(gt_indices)
    common_indices = set(pred_indices) & set(gt_indices)
    
    if common_indices:
        pred_dists = np.array([pred_distances[np.where(pred_indices == i)[0][0]] for i in common_indices])
        gt_dists = np.array([gt_distances[np.where(gt_indices == i)[0][0]] for i in common_indices])
        dist_error = np.mean(np.abs(pred_dists - gt_dists))
    else:
        dist_error = np.inf
    
    return {"accuracy": accuracy, "distance_error": dist_error}

def test_all_metrics(X_3d, query=None, k=5):
    """"""
    np.random.seed(42)
    print("...")
    if X_3d.ndim != 3:
        raise ValueError(" [batch_size, num_vectors, vector_dim]")
    
    batch_size, num_vectors, vector_dim = X_3d.shape
    X = X_3d[0].astype(np.float32)
    if query is None:
        query = np.random.random(vector_dim).astype(np.float32)
    
    gt_indices, gt_distances = calculate_ground_truth(X, query, k)
    print(f"L2: {gt_indices}")
    print(f"L2: {[f'{d:.4f}' for d in gt_distances]}")
    
    # l2dot
    metrics = [
        "l2", "dot", "cosine", "manhattan", 
        "chebyshev", "minkowski", "braycurtis", "canberra",
        "correlation", "jaccard", "hamming", 
        "spearman", "kendall", "mahalanobis"
    ]
    
    results = []
    for metric in metrics:
        print(f"\n===  {metric}  ===")
        start_time = time.time()
        
        pq = CustomPQ(M=8, Ks=128, metric=metric, verbose=False)
        pq.fit(X)
        codes = pq.encode(X)
        dtable = pq.dtable(query)
        distances = dtable.adist(codes)
        
        pred_indices = np.argsort(distances)[:k]
        pred_distances = distances[pred_indices]
        elapsed_time = time.time() - start_time
        
        perf = evaluate_performance(pred_indices, gt_indices, pred_distances, gt_distances)
        rec_error = np.mean((X - pq.decode(codes)) ** 2)
        
        results.append({
            "metric": metric,
            "time": elapsed_time,
            "accuracy": perf["accuracy"],
            "distance_error": perf["distance_error"],
            "reconstruction_error": rec_error,
            "pred_indices": pred_indices
        })
        
        print(f": {elapsed_time:.4f}")
        print(f": {perf['accuracy']:.4f}")
        print(f": {perf['distance_error']:.4f}")
        print(f": {rec_error:.6f}")
        print(f": {pred_indices}")
    
    return results, query, gt_indices

def visualize_with_matplotlib(results):
    """Matplotlib"""
    metrics = [r['metric'] for r in results]
    times = [r['time'] for r in results]
    accuracies = [r['accuracy'] for r in results]
    rec_errors = [r['reconstruction_error'] for r in results]
    dist_errors = [r['distance_error'] for r in results]
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle('', fontsize=16)
    
    axes[0, 0].bar(metrics, times, color='blue')
    axes[0, 0].set_title('')
    axes[0, 0].set_xlabel('')
    axes[0, 0].set_ylabel('()')
    axes[0, 0].grid(axis='y', linestyle='--', alpha=0.7)
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    axes[0, 1].bar(metrics, accuracies, color='green')
    axes[0, 1].set_title('')
    axes[0, 1].set_xlabel('')
    axes[0, 1].set_ylabel('')
    axes[0, 1].grid(axis='y', linestyle='--', alpha=0.7)
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    axes[1, 0].bar(metrics, rec_errors, color='red')
    axes[1, 0].set_title('')
    axes[1, 0].set_xlabel('')
    axes[1, 0].set_ylabel('(MSE)')
    axes[1, 0].grid(axis='y', linestyle='--', alpha=0.7)
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    axes[1, 1].bar(metrics, dist_errors, color='purple')
    axes[1, 1].set_title('')
    axes[1, 1].set_xlabel('')
    axes[1, 1].set_ylabel('')
    axes[1, 1].grid(axis='y', linestyle='--', alpha=0.7)
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig('distance_metrics_comparison.png', dpi=300)
    plt.show()

def print_summary_table(results):
    """"""
    print("\n===  ===")
    print(f"{'':<15}{'()':<12}{'':<12}{'':<15}{'':<15}")
    print("-" * 70)
    
    for result in results:
        distance_error = result['distance_error']
        dist_str = 'inf' if np.isinf(distance_error) else f"{distance_error:.4f}"
        
        print(f"{result['metric']:<15}{result['time']:<12.4f}{result['accuracy']:<12.4f}"
              f"{dist_str:<15}{result['reconstruction_error']:<15.6f}")

# 
if __name__ == "__main__":
    np.random.seed(42)
    batch_size = 3
    num_vectors = 2000
    vector_dim = 128
    X_3d = np.random.random((batch_size, num_vectors, vector_dim)).astype(np.float32)
    
    results, query, gt_indices = test_all_metrics(X_3d, k=5)
    print_summary_table(results)
    visualize_with_matplotlib(results)
    np.random.seed(42)
    batch_size = 3
    num_vectors = 2000
    vector_dim = 128
    X_3d = np.random.random((batch_size, num_vectors, vector_dim)).astype(np.float32)
    
    results, query, gt_indices = test_all_metrics(X_3d, k=5)
    print_summary_table(results)
    visualize_with_matplotlib(results)



