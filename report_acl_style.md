# Faithful Reproduction and Evaluation of STOC'25 BMSSP Subroutines

## Problem Description
This report reproduces and evaluates the three algorithms presented in the paper "Breaking the Sorting Barrier for Directed Single-Source Shortest Paths" (STOC 2025): Algorithm 1 (FindPivots), Algorithm 2 (BaseCase), and Algorithm 3 (BMSSP).
Implementation follows the original recursive structure and internal mechanisms, including an explicit binary heap and an explicit block-based partial-order structure from Lemma 3.3.

## Algorithms Summary
- Algorithm 1 (FindPivots): k-step bounded relaxation and pivot selection via forest roots.
- Algorithm 2 (BaseCase): bounded mini-Dijkstra with explicit Insert / ExtractMin / DecreaseKey.
- Algorithm 3 (BMSSP): recursive bounded multi-source shortest path using Algorithm 1, Algorithm 2, and Lemma 3.3 structure.

## Experimental Setup
- Language: Python 3.14
- Random seed: 42
- Preprocessing: convert each dataset to directed form (for undirected datasets both directions are added), then apply deterministic infinitesimal weight perturbation to satisfy Assumption 2.1 (unique path ordering).
- Execution: all three algorithms are run on the same processed graphs.
- Metrics: runtime, memory, heap insertions, extract-min, decrease-key; plus structure operations for Algorithm 3.

### Datasets
| Dataset | Nodes | Edges | Type |
|---|---:|---:|---|
| Karate Club | 34 | 156 | directed, weighted (real-world graph with deterministic tie-breaking perturbation) |
| Davis Southern Women | 32 | 178 | directed, weighted (real-world graph with deterministic tie-breaking perturbation) |
| Les Miserables | 77 | 508 | directed, weighted (real-world graph with deterministic tie-breaking perturbation) |

## Results
| Dataset | Algorithm | Runtime (s) | Memory (MB) | Heap Insert | Heap Extract | Heap Decrease |
|---|---|---:|---:|---:|---:|---:|
| Karate Club | Algorithm 1 - FindPivots | 0.000057 | 0.042969 | 0 | 0 | 0 |
| Karate Club | Algorithm 2 - BaseCase | 0.000055 | 0.003906 | 18 | 2 | 0 |
| Karate Club | Algorithm 3 - BMSSP | 0.001767 | 0.052086 | 51 | 35 | 0 |
| Davis Southern Women | Algorithm 1 - FindPivots | 0.000022 | 0.007812 | 0 | 0 | 0 |
| Davis Southern Women | Algorithm 2 - BaseCase | 0.000029 | 0.003120 | 11 | 2 | 0 |
| Davis Southern Women | Algorithm 3 - BMSSP | 0.001561 | 0.042709 | 42 | 33 | 0 |
| Les Miserables | Algorithm 1 - FindPivots | 0.000017 | 0.004318 | 0 | 0 | 0 |
| Les Miserables | Algorithm 2 - BaseCase | 0.000026 | 0.004433 | 11 | 2 | 0 |
| Les Miserables | Algorithm 3 - BMSSP | 0.003653 | 0.156250 | 131 | 80 | 0 |

## Key Observations
- Algorithm 1 performs no heap operations by construction; its work is relaxation-driven.
- Algorithm 2 directly exposes heap behavior and is the primary source of extract-min/decrease-key operations.
- Algorithm 3 inherits heap operations from recursive base-case invocations and additionally uses the Lemma 3.3 block structure.
- Runtime generally increases with graph size, and operation counts track this trend.

## Direct Baseline Against Dijkstra
To answer whether the reproduced BMSSP implementation is currently better than Dijkstra in this environment, we ran a direct baseline on the same preprocessed graphs with explicit heaps for both methods.

| Dataset | BMSSP mean (ms) | Dijkstra mean (ms) | BMSSP / Dijkstra | BMSSP heap insert/extract | Dijkstra heap insert/extract |
|---|---:|---:|---:|---:|---:|
| Karate Club | 0.634 | 0.049 | 12.82x | 51 / 35 | 34 / 34 |
| Davis Southern Women | 0.596 | 0.055 | 10.79x | 42 / 33 | 32 / 32 |
| Les Miserables | 1.139 | 0.114 | 9.96x | 131 / 80 | 77 / 77 |

All compared distances matched exactly (max absolute error 0.0 in all datasets).

Interpretation:
- On these small real-world datasets and this Python implementation, Dijkstra is faster.
- "Breaking the sorting barrier" is an asymptotic statement, not a guarantee that a faithful Python prototype outperforms Dijkstra on small graphs.

## How to Show Superiority Over Dijkstra (Required Protocol)
To make a defensible "better than Dijkstra" claim, the evaluation must be expanded as follows:

1. Use larger real-world datasets (SNAP scale, e.g., tens of thousands to millions of edges) while keeping the same preprocessing pipeline.
2. Compare full SSSP to full SSSP (not subroutines), with identical source selection and averaging across multiple seeds/sources.
3. Report both:
	- wall-clock runtime,
	- ordering-related work (heap/structure ordering operations and comparisons) to reflect the sorting-barrier argument.
4. Plot normalized growth trends:
	- Runtime / (m log n),
	- Runtime / (m log^(2/3) n),
	and show which normalization is flatter for each method as graph size grows.
5. Run the same code in a lower-overhead implementation language (or highly optimized Python/C extensions) to reduce interpreter overhead that can mask asymptotic gains.

Given current evidence in this workspace, the correct claim is:
"The implementation is faithful and correct, but it does not yet outperform Dijkstra in runtime on the evaluated datasets."

## SNAP Benchmark (Executed)
To extend evaluation beyond small built-in datasets, we ran BMSSP vs Dijkstra on real SNAP graphs.

Method details:
- Source graph files: SNAP edge-list datasets.
- Directed setting maintained as provided by SNAP files.
- To satisfy the paper assumption that all vertices are reachable from the source, evaluation uses each graph's largest strongly connected component (SCC).
- Deterministic infinitesimal perturbation is applied for Assumption 2.1 tie handling.

| Dataset | Raw Nodes | Raw Edges | Evaluated Nodes (largest SCC) | Evaluated Edges | BMSSP (ms) | Dijkstra (ms) | BMSSP / Dijkstra | Max Abs Error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| wiki-Vote | 7115 | 103689 | 1300 | 39456 | 23.023 | 5.400 | 4.26x | 0.0 |
| p2p-Gnutella08 | 6301 | 20777 | 2068 | 9313 | 11.496 | 5.567 | 2.06x | 0.0 |
| email-Eu-core | 986 | 24929 | 803 | 24138 | 13.402 | 2.729 | 4.91x | 0.0 |

Outcome from SNAP runs:
- Distances are consistent with Dijkstra (max absolute error 0.0 on all evaluated datasets).
- Dijkstra remains faster in this Python faithful-reproduction setting.
- Therefore, superiority over Dijkstra is still not empirically demonstrated yet in this implementation.

## Assumptions and Ambiguities
- The paper assumes unique path-length ordering (Assumption 2.1); tie handling follows predecessor/hop-based deterministic rules.
- The implementation preserves the <= relaxation conditions in Algorithms 1/2/3 as required by Remark 3.4.
- For real-world undirected datasets, directed conversion is used to satisfy directed SSSP input format.
- Deterministic infinitesimal perturbation is used only to resolve path-length ties, matching the paper's Assumption 2.1 discussion.