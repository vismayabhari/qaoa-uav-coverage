"""Grid-edge encoding used by Rao & Sodhi [1] and its extended version [21].

Every edge of an n x m node grid is a binary variable (per robot).
A configuration is a set of chosen edges; it is a valid path when it forms
one simple path from start s to end t.
"""
import numpy as np


class Grid:
    def __init__(self, rows, cols):
        self.R, self.C = rows, cols
        self.nodes = [(r, c) for r in range(rows) for c in range(cols)]
        self.edges = []
        for r in range(rows):
            for c in range(cols - 1):
                self.edges.append((self.nid(r, c), self.nid(r, c + 1)))
        for r in range(rows - 1):
            for c in range(cols):
                self.edges.append((self.nid(r, c), self.nid(r + 1, c)))
        self.E = len(self.edges)
        self.eid = {frozenset(e): k for k, e in enumerate(self.edges)}
        # 2x2 sub-grids ("cells"): the four edges flipped together by the SBF mixer
        self.cells = []
        for r in range(rows - 1):
            for c in range(cols - 1):
                a, b = self.nid(r, c), self.nid(r, c + 1)
                d, e = self.nid(r + 1, c), self.nid(r + 1, c + 1)
                self.cells.append([self.eid[frozenset(x)] for x in [(a, b), (d, e), (a, d), (b, e)]])

    def nid(self, r, c):
        return r * self.C + c

    def incident(self, v):
        return [k for k, (a, b) in enumerate(self.edges) if v in (a, b)]

    def degrees(self, x):
        deg = np.zeros(len(self.nodes), int)
        for k, on in enumerate(x):
            if on:
                a, b = self.edges[k]
                deg[a] += 1
                deg[b] += 1
        return deg

    def is_path(self, x, s, t, blocked=()):
        """True if the chosen edges form exactly one simple path s -> t."""
        deg = self.degrees(x)
        if deg[s] != 1 or deg[t] != 1 or any(deg[v] for v in blocked):
            return False
        if any(deg[v] not in (0, 2) for v in range(len(deg)) if v not in (s, t)):
            return False
        adj = {}
        for k, on in enumerate(x):
            if on:
                a, b = self.edges[k]
                adj.setdefault(a, []).append(b)
                adj.setdefault(b, []).append(a)
        prev, cur, used = None, s, 0
        while cur != t:
            nxt = [v for v in adj[cur] if v != prev]
            if not nxt:
                return False
            prev, cur = cur, nxt[0]
            used += 1
        return used == sum(x)          # no extra cycles left over

    def covers_all(self, x, blocked=()):
        deg = self.degrees(x)
        return all(deg[v] > 0 for v in range(len(deg)) if v not in blocked)

    def path_nodes(self, x):
        deg = self.degrees(x)
        return {v for v in range(len(deg)) if deg[v] > 0}

    def all_simple_paths(self, s, t, blocked=()):
        """DFS enumeration of every simple s -> t path (as edge-bit tuples)."""
        nbr = {v: [] for v in range(len(self.nodes))}
        for k, (a, b) in enumerate(self.edges):
            if a in blocked or b in blocked:
                continue
            nbr[a].append((b, k))
            nbr[b].append((a, k))
        out = []

        def dfs(v, seen, es):
            if v == t:
                x = [0] * self.E
                for k in es:
                    x[k] = 1
                out.append(tuple(x))
                return
            for w, k in nbr[v]:
                if w not in seen:
                    seen.add(w)
                    es.append(k)
                    dfs(w, seen, es)
                    es.pop()
                    seen.remove(w)

        dfs(s, {s}, [])
        return out

    def sbf(self, x, cell):
        y = list(x)
        for k in self.cells[cell]:
            y[k] ^= 1
        return tuple(y)
