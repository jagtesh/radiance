# Standard-library independent feasibility checks of explicit schedules.
def feasible(d, starts, edges=(), conflicts=()):
 ends={j:starts[j]+v for j,v in d.items()}
 return (all(starts[v]>=ends[u] for u,v in edges)
  and all(ends[u]<=starts[v] or ends[v]<=starts[u] for u,v in conflicts)
  and all(sum(starts[j]<=t<ends[j] for j in d)<=2 for t in range(max(ends.values())))),max(ends.values())
