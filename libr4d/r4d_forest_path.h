#pragma once
__device__ inline int r4d_forest_path(const int* parents, int count, int leaf,
                                     int* path, int capacity) {
  if (count < 1 || count > capacity || leaf < 0 || leaf >= count) return -1;
  for (int i = 0; i < count; ++i)
    if ((i == 0 && parents[i] != -1) ||
        (i > 0 && (parents[i] < 0 || parents[i] >= i))) return -1;
  int n = 0;
  for (int i = leaf; i >= 0; i = parents[i]) path[n++] = i;
  for (int i = 0; i < n / 2; ++i) {
    const int t = path[i]; path[i] = path[n-1-i]; path[n-1-i] = t;
  }
  return n;
}
