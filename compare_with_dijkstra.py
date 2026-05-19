import math
import statistics
import time

import networkx as nx
import reproduce_stoc2025_sssp as r


def main() -> None:
    ds_list = r.load_datasets()
    repeats = 5
    print("dataset,bmssp_mean_ms,dijkstra_mean_ms,bmssp_over_dijkstra,max_abs_err")

    for ds in ds_list:
        adj = r.graph_to_adjacency(ds.graph)
        bm_times = []
        dj_times = []
        max_err = 0.0

        for _ in range(repeats):
            t0 = time.perf_counter()
            d_hat, _ = r.run_algorithm_3(adj, ds.source)
            bm_times.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            dj = nx.single_source_dijkstra_path_length(ds.graph, ds.source, weight="weight")
            dj_times.append((time.perf_counter() - t0) * 1000.0)

            err = 0.0
            for v in range(ds.graph.number_of_nodes()):
                dv = float(dj.get(v, math.inf))
                if math.isinf(dv) and math.isinf(d_hat[v]):
                    continue
                err = max(err, abs(d_hat[v] - dv))
            max_err = max(max_err, err)

        bm = statistics.mean(bm_times)
        djm = statistics.mean(dj_times)
        ratio = (bm / djm) if djm > 0 else float("inf")
        print(f"{ds.name},{bm:.3f},{djm:.3f},{ratio:.2f},{max_err:.3e}")


if __name__ == "__main__":
    main()
