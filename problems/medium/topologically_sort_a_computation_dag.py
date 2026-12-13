import heapq

def topological_sort(nodes: list, output_id: str) -> list:
    """
    Returns a list of reachable node IDs in deterministic topological order.
    """
    id_to_node = {}
    pos = {}
    for i, n in enumerate(nodes):
        id_to_node[n["id"]] = n
        pos[n["id"]] = i

    reachable = set()
    stack = [output_id]
    while stack:
        nid = stack.pop()
        if nid in reachable:
            continue
        reachable.add(nid)
        for p in id_to_node[nid]["parents"]:
            if p not in reachable:
                stack.append(p)

    indegree = {nid: 0 for nid in reachable}
    children = {nid: [] for nid in reachable}
    for nid in reachable:
        for p in id_to_node[nid]["parents"]:
            if p in reachable:
                indegree[nid] += 1
                children[p].append(nid)

    heap = [(pos[nid], nid) for nid in reachable if indegree[nid] == 0]
    heapq.heapify(heap)

    order = []
    while heap:
        _, nid = heapq.heappop(heap)
        order.append(nid)
        for c in children[nid]:
            indegree[c] -= 1
            if indegree[c] == 0:
                heapq.heappush(heap, (pos[c], c))

    return order