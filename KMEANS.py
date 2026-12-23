"""
Find the best number of clusters k for K-Means on 'housing.csv' using the
silhouette coefficient. The range of k values to try is given on the command line.

Usage: python KMEANS.py <min_k> <max_k>

Example, to search for the best k between 3 and 6:
    python KMEANS.py 3 6
"""

import sys

import pandas as pd
from sklearn import metrics
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def find_best_kmeans(data, min_k, max_k):
    """Return the k in [min_k, max_k] with the highest silhouette score.

    Features are standardised first (zero mean, unit variance) so that columns
    with large values, such as Population, don't dominate the distances.
    """
    scaled = StandardScaler().fit_transform(data)

    best_k = min_k
    best_score = -1

    for k in range(min_k, max_k + 1):
        kmeans = KMeans(n_clusters=k, n_init='auto', random_state=0)
        labels = kmeans.fit_predict(scaled)

        score = metrics.silhouette_score(scaled, labels)

        if score > best_score:
            best_score = score
            best_k = k

    return best_k


def main(argv):
    if len(argv) != 3:
        print("Usage: python KMEANS.py <min_k> <max_k>")
        sys.exit(1)

    min_arg = argv[1].strip()
    max_arg = argv[2].strip()

    if not (min_arg.isdigit() and max_arg.isdigit()):
        print("Invalid input")
        return

    min_k = int(min_arg)
    max_k = int(max_arg)
    if min_k < 2 or max_k < min_k:
        print("Invalid input")
        return

    data = pd.read_csv("./housing.csv")
    print(find_best_kmeans(data, min_k, max_k))


if __name__ == '__main__':
    main(sys.argv)
