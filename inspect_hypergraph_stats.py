import sys
import torch

from vista.data.loader import load_dataset


def inspect(name: str):
    data = load_dataset(name, root="data")

    x = data.x
    y = data.y
    incidence = data.incidence


    node_ids = incidence[0]
    hyperedge_ids = incidence[1]

    num_nodes = int(x.shape[0])
    num_hyperedges = int(torch.unique(hyperedge_ids).numel())
    num_incidences = int(incidence.shape[1])
    feature_dim = int(x.shape[1])
    num_classes = int(torch.unique(y[y >= 0]).numel())

    avg_he_size = num_incidences / num_hyperedges
    avg_node_degree = num_incidences / num_nodes

    node_degree = torch.bincount(
        node_ids,
        minlength=num_nodes,
    )

    _, compact_he = torch.unique(
        hyperedge_ids,
        sorted=True,
        return_inverse=True,
    )
    hyperedge_size = torch.bincount(compact_he)

    return {
        "dataset": name,
        "nodes": num_nodes,
        "hyperedges": num_hyperedges,
        "incidences": num_incidences,
        "features": feature_dim,
        "classes": num_classes,
        "avg_he_size": avg_he_size,
        "avg_node_degree": avg_node_degree,
        "min_he_size": int(hyperedge_size.min()),
        "max_he_size": int(hyperedge_size.max()),
        "min_node_degree": int(node_degree.min()),
        "max_node_degree": int(node_degree.max()),
    }


def main():
    datasets = sys.argv[1:] or ["ModelNet40", "NTU2012"]

    print(
        "| Dataset | Nodes | Hyperedges | Incidences | "
        "Features | Classes | Avg HE Size | Avg Node Degree |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")

    results = []

    for name in datasets:
        try:
            result = inspect(name)
            results.append(result)

            print(
                f"| {result['dataset']} "
                f"| {result['nodes']:,} "
                f"| {result['hyperedges']:,} "
                f"| {result['incidences']:,} "
                f"| {result['features']:,} "
                f"| {result['classes']} "
                f"| {result['avg_he_size']:.2f} "
                f"| {result['avg_node_degree']:.2f} |"
            )
        except Exception as exc:
            print(f"[FAILED] {name}: {exc}")

    print("\nrange：")

    for result in results:
        print(f"\n[{result['dataset']}]")
        print(
            f"hyperedge size = "
            f"{result['min_he_size']} ~ {result['max_he_size']}"
        )
        print(
            f"node degree    = "
            f"{result['min_node_degree']} ~ "
            f"{result['max_node_degree']}"
        )


if __name__ == "__main__":
    main()
