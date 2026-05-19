import csv
import gzip
import math
import os
import statistics
import time
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import networkx as nx

import reproduce_stoc2025_sssp as r


@dataclass
class SnapDatasetSpec:
    name: str
    url: str


def ensure_dir(path: str) -> None:
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)


def download_if_missing(url: str, out_path: str) -> None:
    if os.path.exists(out_path):
        return
    urllib.request.urlretrieve(url, out_path)


def load_snap_gz_as_digraph(gz_path: str) -> nx.DiGraph:
    g = nx.DiGraph()
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            u = int(parts[0])
            v = int(parts[1])
            if u == v:
                continue
            g.add_edge(u, v, weight=1.0)
    return g


def largest_scc_subgraph(g: nx.DiGraph) -> nx.DiGraph:
    """Return the largest strongly connected component as an induced subgraph.

    The paper assumes all vertices are reachable from the source. Using the
    largest SCC satisfies this assumption for directed datasets.
    """

    if g.number_of_nodes() == 0:
        return g.copy()

    scc_nodes = max(nx.strongly_connected_components(g), key=len)
    return g.subgraph(scc_nodes).copy()


def dijkstra_with_explicit_heap(
    adjacency: List[List[Tuple[int, float]]],
    source: int,
) -> Tuple[List[float], r.OperationCounters]:
    n = len(adjacency)
    counters = r.OperationCounters()

    dist = [float("inf")] * n
    hops = [10**9] * n
    settled = [False] * n

    dist[source] = 0.0
    hops[source] = 1

    heap = r.BinaryHeap(counters)
    heap.insert(source, dist[source], hops[source])

    while not heap.is_empty():
        u, du, hu = heap.extract_min()
        if settled[u]:
            continue
        if du > dist[u]:
            continue

        settled[u] = True

        for v, w in adjacency[u]:
            if settled[v]:
                continue
            nd = du + w
            nh = hu + 1

            better = False
            if nd < dist[v]:
                better = True
            elif nd == dist[v] and nh < hops[v]:
                better = True
            elif nd == dist[v] and nh == hops[v] and u < v:
                better = True

            if better:
                dist[v] = nd
                hops[v] = nh
                if heap.contains(v):
                    heap.decrease_key(v, nd, nh)
                else:
                    heap.insert(v, nd, nh)

    return dist, counters


def benchmark_dataset(graph: nx.DiGraph, repeats: int = 3) -> Dict[str, float]:
    scc_graph = largest_scc_subgraph(graph)
    dg = r.apply_unique_weight_perturbation(scc_graph)
    rg, _, _ = r.relabel_to_ints(dg)
    adjacency = r.graph_to_adjacency(rg)

    source = 0
    n = rg.number_of_nodes()
    m = rg.number_of_edges()

    bm_times = []
    dj_times = []
    bm_insert = []
    bm_extract = []
    bm_decrease = []
    dj_insert = []
    dj_extract = []
    dj_decrease = []

    max_abs_err = 0.0

    for _ in range(repeats):
        t0 = time.perf_counter()
        bm_dist, bm_c = r.run_algorithm_3(adjacency, source)
        bm_times.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        dj_dist, dj_c = dijkstra_with_explicit_heap(adjacency, source)
        dj_times.append((time.perf_counter() - t0) * 1000.0)

        bm_insert.append(bm_c.heap_insertions)
        bm_extract.append(bm_c.heap_extract_min)
        bm_decrease.append(bm_c.heap_decrease_key)
        dj_insert.append(dj_c.heap_insertions)
        dj_extract.append(dj_c.heap_extract_min)
        dj_decrease.append(dj_c.heap_decrease_key)

        err = 0.0
        for i in range(n):
            a = bm_dist[i]
            b = dj_dist[i]
            if math.isinf(a) and math.isinf(b):
                continue
            err = max(err, abs(a - b))
        max_abs_err = max(max_abs_err, err)

    bm_mean = statistics.mean(bm_times)
    dj_mean = statistics.mean(dj_times)

    return {
        "nodes_raw": graph.number_of_nodes(),
        "edges_raw": graph.number_of_edges(),
        "nodes": n,
        "edges": m,
        "bmssp_ms": bm_mean,
        "dijkstra_ms": dj_mean,
        "runtime_ratio_bmssp_over_dijkstra": bm_mean / dj_mean,
        "bmssp_heap_insert": int(round(statistics.mean(bm_insert))),
        "bmssp_heap_extract": int(round(statistics.mean(bm_extract))),
        "bmssp_heap_decrease": int(round(statistics.mean(bm_decrease))),
        "dijkstra_heap_insert": int(round(statistics.mean(dj_insert))),
        "dijkstra_heap_extract": int(round(statistics.mean(dj_extract))),
        "dijkstra_heap_decrease": int(round(statistics.mean(dj_decrease))),
        "max_abs_err": max_abs_err,
    }


def write_csv(rows: List[Dict[str, float]], out_path: str) -> None:
    fieldnames = [
        "dataset",
        "nodes_raw",
        "edges_raw",
        "nodes",
        "edges",
        "bmssp_ms",
        "dijkstra_ms",
        "runtime_ratio_bmssp_over_dijkstra",
        "bmssp_heap_insert",
        "bmssp_heap_extract",
        "bmssp_heap_decrease",
        "dijkstra_heap_insert",
        "dijkstra_heap_extract",
        "dijkstra_heap_decrease",
        "max_abs_err",
    ]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_runtime(rows: List[Dict[str, float]], out_path: str) -> None:
    ordered = sorted(rows, key=lambda x: int(x["edges"]))
    x = [int(row["edges"]) for row in ordered]
    y_bm = [float(row["bmssp_ms"]) for row in ordered]
    y_dj = [float(row["dijkstra_ms"]) for row in ordered]

    plt.figure(figsize=(8, 5))
    plt.plot(x, y_bm, marker="o", label="BMSSP")
    plt.plot(x, y_dj, marker="o", label="Dijkstra")
    plt.xlabel("Edges")
    plt.ylabel("Runtime (ms)")
    plt.title("SNAP Benchmark: Runtime vs Graph Size")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_heap_extract(rows: List[Dict[str, float]], out_path: str) -> None:
    ordered = sorted(rows, key=lambda x: int(x["edges"]))
    x = [int(row["edges"]) for row in ordered]
    y_bm = [int(row["bmssp_heap_extract"]) for row in ordered]
    y_dj = [int(row["dijkstra_heap_extract"]) for row in ordered]

    plt.figure(figsize=(8, 5))
    plt.plot(x, y_bm, marker="o", label="BMSSP heap extract")
    plt.plot(x, y_dj, marker="o", label="Dijkstra heap extract")
    plt.xlabel("Edges")
    plt.ylabel("Extract-min count")
    plt.title("SNAP Benchmark: Extract-min vs Graph Size")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def main() -> None:
    specs = [
        SnapDatasetSpec("wiki-Vote", "https://snap.stanford.edu/data/wiki-Vote.txt.gz"),
        SnapDatasetSpec("p2p-Gnutella08", "https://snap.stanford.edu/data/p2p-Gnutella08.txt.gz"),
        SnapDatasetSpec("email-Eu-core", "https://snap.stanford.edu/data/email-Eu-core.txt.gz"),
    ]

    data_dir = "snap_data"
    ensure_dir(data_dir)

    rows: List[Dict[str, float]] = []

    for spec in specs:
        gz_path = os.path.join(data_dir, f"{spec.name}.txt.gz")
        download_if_missing(spec.url, gz_path)

        g = load_snap_gz_as_digraph(gz_path)
        stats = benchmark_dataset(g, repeats=3)
        stats["dataset"] = spec.name

        rows.append(stats)
        print(
            f"{spec.name}: nodes={stats['nodes']}, edges={stats['edges']}, "
            f"(raw_nodes={stats['nodes_raw']}, raw_edges={stats['edges_raw']}), "
            f"bmssp_ms={stats['bmssp_ms']:.3f}, dijkstra_ms={stats['dijkstra_ms']:.3f}, "
            f"ratio={stats['runtime_ratio_bmssp_over_dijkstra']:.2f}, err={stats['max_abs_err']:.3e}"
        )

    write_csv(rows, "snap_benchmark_results.csv")
    plot_runtime(rows, "snap_runtime_vs_edges.png")
    plot_heap_extract(rows, "snap_extractmin_vs_edges.png")

    print("Wrote snap_benchmark_results.csv")
    print("Wrote snap_runtime_vs_edges.png")
    print("Wrote snap_extractmin_vs_edges.png")


if __name__ == "__main__":
    main()
