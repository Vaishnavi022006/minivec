import java.util.Arrays;
import java.util.Comparator;
import java.util.PriorityQueue;

public class IVFFlatIndex implements VectorIndex {

    private final int dim;
    private final int nlist;
    private final float[] centroids;
    private final int[][] listIds;       // listIds[c] = original base IDs in cluster c
    private final float[][] listVectors; // listVectors[c] = packed floats for cluster c
    private int nprobe;

    public IVFFlatIndex(KMeans.Model model, float[] baseData, int baseCount, int nprobe) {
        this.dim = model.dim();
        this.nlist = model.nlist();
        this.centroids = model.centroids();
        this.nprobe = nprobe;

        // Pass 1: assign each base vector to its nearest centroid and count cluster sizes
        int[] assignments = new int[baseCount];
        int[] counts = new int[nlist];
        for (int i = 0; i < baseCount; i++) {
            int c = KMeans.findNearestCentroid(baseData, i * dim, centroids, nlist, dim);
            assignments[i] = c;
            counts[c]++;
        }

        // Allocate contiguous arrays per cluster for cache-friendly scanning
        this.listIds = new int[nlist][];
        this.listVectors = new float[nlist][];
        for (int c = 0; c < nlist; c++) {
            listIds[c] = new int[counts[c]];
            listVectors[c] = new float[counts[c] * dim];
        }

        // Pass 2: populate each cluster's inverted list
        int[] cursor = new int[nlist];
        for (int i = 0; i < baseCount; i++) {
            int c = assignments[i];
            int pos = cursor[c]++;
            listIds[c][pos] = i;
            System.arraycopy(baseData, i * dim, listVectors[c], pos * dim, dim);
        }
    }

    public void setNprobe(int nprobe) {
        this.nprobe = Math.max(1, Math.min(nprobe, nlist));
    }

    public int getNprobe() {
        return nprobe;
    }

    @Override
    public FlatIndex.SearchResult[] search(float[] query, int qOffset, int k) {
        // 1. Coarse search: find the nprobe closest centroids
        PriorityQueue<FlatIndex.SearchResult> centroidHeap = new PriorityQueue<>(
                nprobe + 1,
                Comparator.comparingDouble(FlatIndex.SearchResult::dist).reversed()
        );

        for (int c = 0; c < nlist; c++) {
            float d = FlatIndex.l2Squared(query, qOffset, centroids, c * dim, dim);
            if (centroidHeap.size() < nprobe) {
                centroidHeap.offer(new FlatIndex.SearchResult(c, d));
            } else if (d < centroidHeap.peek().dist()) {
                centroidHeap.poll();
                centroidHeap.offer(new FlatIndex.SearchResult(c, d));
            }
        }

        // 2. Fine search: scan only vectors inside the selected nprobe clusters
        PriorityQueue<FlatIndex.SearchResult> topKHeap = new PriorityQueue<>(
                k + 1,
                Comparator.comparingDouble(FlatIndex.SearchResult::dist).reversed()
        );

        for (FlatIndex.SearchResult probe : centroidHeap) {
            int c = probe.id();
            int[] ids = listIds[c];
            float[] vecs = listVectors[c];
            int len = ids.length;

            for (int i = 0; i < len; i++) {
                float d = FlatIndex.l2Squared(query, qOffset, vecs, i * dim, dim);
                if (topKHeap.size() < k) {
                    topKHeap.offer(new FlatIndex.SearchResult(ids[i], d));
                } else if (d < topKHeap.peek().dist()) {
                    topKHeap.poll();
                    topKHeap.offer(new FlatIndex.SearchResult(ids[i], d));
                }
            }
        }

        // Extract top-k results sorted from nearest to farthest
        FlatIndex.SearchResult[] results = new FlatIndex.SearchResult[topKHeap.size()];
        for (int idx = results.length - 1; idx >= 0; idx--) {
            results[idx] = topKHeap.poll();
        }
        return results;
    }
}
