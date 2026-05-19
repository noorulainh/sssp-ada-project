# STOC 2025 BMSSP Reproduction

This workspace contains a faithful implementation and evaluation pipeline for:
- Algorithm 1: `FindPivots`
- Algorithm 2: `BaseCase`
- Algorithm 3: `BMSSP`

From the paper:
- Duan et al., "Breaking the Sorting Barrier for Directed Single-Source Shortest Paths"
- DOI: 10.1145/3717823.3718179

## Files
- `reproduce_stoc2025_sssp.py`: implementation + experiment runner
- `results.csv`: numeric results (runtime, memory, operation counts)
- `runtime_vs_graph_size.png`: runtime plot
- `heap_ops_vs_graph_size.png`: heap operation plots
- `report_acl_style.md`: short ACL-style report

## Run
```powershell
& "C:/Users/Javaria Rizwan/AppData/Local/Python/pythoncore-3.14-64/python.exe" "c:/Users/Javaria Rizwan/Desktop/ada/reproduce_stoc2025_sssp.py"
```

## Datasets Used
All datasets are real-world and loaded from NetworkX:
- Karate Club
- Davis Southern Women
- Les Miserables

Preprocessing:
- Convert to directed form (add both directions for undirected input)
- Apply deterministic infinitesimal perturbation to satisfy Assumption 2.1 tie-ordering requirements
