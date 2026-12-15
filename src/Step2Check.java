import java.io.IOException;
import java.util.HashSet;
import java.util.Set;

public class Step2Check {
    public static void main(String[] args) throws IOException {
        VectorIO.FloatVectors base = VectorIO.readFvecs("data/sift/sift_base.fvecs", Integer.MAX_VALUE);
        VectorIO.FloatVectors queries = VectorIO.readFvecs("data/sift/sift_query.fvecs", Integer.MAX_VALUE);
        VectorIO.IntVectors gt = VectorIO.readIvecs("data/sift/sift_groundtruth.ivecs", Integer.MAX_VALUE);

        FlatIndex index = new FlatIndex(base.dim(), base.count(), base.data());

        int k = 10;
        int testQueries = 100;
        double totalRecall = 0.0;
        long totalNanos = 0;

        for (int q = 0; q < testQueries; q++) {
            long t0 = System.nanoTime();
            FlatIndex.SearchResult[] hits = index.search(queries.data(), q * queries.dim(), k);
            totalNanos += (System.nanoTime() - t0);

            // Put the 10 true nearest neighbor IDs from groundtruth into a HashSet
            Set<Integer> truthSet = new HashSet<>();
            int gtOffset = q * gt.dim();
            for (int j = 0; j < k; j++) {
                truthSet.add(gt.data()[gtOffset + j]);
            }

            // Count how many of our 10 returned IDs match the true top 10
            int matches = 0;
            for (FlatIndex.SearchResult hit : hits) {
                if (truthSet.contains(hit.id())) {
                    matches++;
                }
            
            }
                          if (matches < k) {
                int gt10th = gt.data()[gtOffset + k - 1];
                float truthDist = FlatIndex.l2Squared(queries.data(), q * queries.dim(),
                                                    base.data(), gt10th * base.dim(), base.dim());
                float ourDist = hits[k - 1].dist();
                System.out.println("Mismatch at query " + q + ": our 10th dist = " + ourDist
                                + ", ground-truth 10th dist = " + truthDist);
            }
            totalRecall += (double) matches / k;
        }

        double avgRecall = totalRecall / testQueries;
        double avgLatencyMs = (totalNanos / 1_000_000.0) / testQueries;
        System.out.printf("FlatIndex (%d queries, k=%d) -> Recall@10: %.4f | Avg Latency: %.2f ms/query%n",
                testQueries, k, avgRecall, avgLatencyMs);
    }
}
