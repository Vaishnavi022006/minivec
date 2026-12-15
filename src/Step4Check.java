import java.io.IOException;

public class Step4Check {
    public static void main(String[] args) throws IOException {
        VectorIO.FloatVectors base = VectorIO.readFvecs("data/sift/sift_base.fvecs", Integer.MAX_VALUE);

        int nlist = 256;
        long t0 = System.nanoTime();
        KMeans.Model model = KMeans.train(base.data(), base.count(), base.dim(), nlist, 50_000, 15, 42L);
        double trainSec = (System.nanoTime() - t0) / 1_000_000_000.0;

        // Assign all 1,000,000 base vectors and check cluster sizes
        int[] clusterSizes = new int[nlist];
        for (int i = 0; i < base.count(); i++) {
            int c = KMeans.findNearestCentroid(base.data(), i * base.dim(), model.centroids(), nlist, base.dim());
            clusterSizes[c]++;
        }

        int minSize = Integer.MAX_VALUE;
        int maxSize = 0;
        int empty = 0;
        for (int sz : clusterSizes) {
            if (sz == 0) empty++;
            if (sz < minSize) minSize = sz;
            if (sz > maxSize) maxSize = sz;
        }

        System.out.printf("Trained %d clusters in %.2f s | Empty=%d | Min size=%d | Max size=%d | Avg=%.1f%n",
                nlist, trainSec, empty, minSize, maxSize, base.count() / (double) nlist);
    }
}
