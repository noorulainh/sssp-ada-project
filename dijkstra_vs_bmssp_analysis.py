import csv
import math
import statistics
import time
from typing import List, Tuple

import reproduce_stoc2025_sssp as r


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


def main() -> None:
    datasets = r.load_datasets()
    repeats = 5

    rows = []
    for ds in datasets:
        adjacency = r.graph_to_adjacency(ds.graph)

        bm_times = []
        dj_times = []
        bm_heap_insert = []
        bm_heap_extract = []
        bm_heap_decrease = []
        dj_heap_insert = []
        dj_heap_extract = []
        dj_heap_decrease = []

        max_abs_err = 0.0

        for _ in range(repeats):
            t0 = time.perf_counter()
            bm_dist, bm_c = r.run_algorithm_3(adjacency, ds.source)
            bm_times.append((time.perf_counter() - t0) * 1000.0)
            bm_heap_insert.append(bm_c.heap_insertions)
            bm_heap_extract.append(bm_c.heap_extract_min)
            bm_heap_decrease.append(bm_c.heap_decrease_key)

            t0 = time.perf_counter()
            dj_dist, dj_c = dijkstra_with_explicit_heap(adjacency, ds.source)
            dj_times.append((time.perf_counter() - t0) * 1000.0)
            dj_heap_insert.append(dj_c.heap_insertions)
            dj_heap_extract.append(dj_c.heap_extract_min)
            dj_heap_decrease.append(dj_c.heap_decrease_key)

            err = 0.0
            for i in range(len(bm_dist)):
                a = bm_dist[i]
                b = dj_dist[i]
                if math.isinf(a) and math.isinf(b):
                    continue
                err = max(err, abs(a - b))
            max_abs_err = max(max_abs_err, err)

        rows.append(
            {
                "dataset": ds.name,
                "nodes": ds.graph.number_of_nodes(),
                "edges": ds.graph.number_of_edges(),
                "bmssp_ms": statistics.mean(bm_times),
                "dijkstra_ms": statistics.mean(dj_times),
                "runtime_ratio_bmssp_over_dijkstra": statistics.mean(bm_times)
                / statistics.mean(dj_times),
                "bmssp_heap_insert": int(round(statistics.mean(bm_heap_insert))),
                "bmssp_heap_extract": int(round(statistics.mean(bm_heap_extract))),
                "bmssp_heap_decrease": int(round(statistics.mean(bm_heap_decrease))),
                "dijkstra_heap_insert": int(round(statistics.mean(dj_heap_insert))),
                "dijkstra_heap_extract": int(round(statistics.mean(dj_heap_extract))),
                "dijkstra_heap_decrease": int(round(statistics.mean(dj_heap_decrease))),
                "max_abs_err": max_abs_err,
            }
        )

    with open("dijkstra_vs_bmssp.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("Wrote dijkstra_vs_bmssp.csv")


if __name__ == "__main__":
    main()
