import java.util.Arrays;
import java.util.Random;

public class KMeans {

    public record Model(int nlist, int dim, float[] centroids) {}

    // Trains nlist centroids on the first trainCount vectors of data
    public static Model train(float[] data, int totalCount, int dim, int nlist, int trainCount, int iters, long seed) {
        int n = Math.min(totalCount, trainCount);
        Random rng = new Random(seed);

        float[] centroids = new float[nlist * dim];
        // 1. Initialize centroids by sampling n distinct random vectors
        boolean[] picked = new boolean[n];
        for (int c = 0; c < nlist; c++) {
            int idx;
            do {
                idx = rng.nextInt(n);
            } while (picked[idx]);
            picked[idx] = true;
            System.arraycopy(data, idx * dim, centroids, c * dim, dim);
        }

        int[] assignments = new int[n];
        double[] sums = new double[nlist * dim]; // double avoids float drift over 50k additions
        int[] counts = new int[nlist];

        for (int iter = 0; iter < iters; iter++) {
            Arrays.fill(sums, 0.0);
            Arrays.fill(counts, 0);
            int changed = 0;

            // 2. Assignment step: map each training vector to its nearest centroid
            for (int i = 0; i < n; i++) {
                int bestC = findNearestCentroid(data, i * dim, centroids, nlist, dim);
                if (bestC != assignments[i]) {
                    changed++;
                    assignments[i] = bestC;
                }
                counts[bestC]++;
                int vOffset = i * dim;
                int cOffset = bestC * dim;
                for (int j = 0; j < dim; j++) {
                    sums[cOffset + j] += data[vOffset + j];
                }
            }

            // 3. Update step: recompute each centroid as the mean of its assigned vectors
            for (int c = 0; c < nlist; c++) {
                int cOffset = c * dim;
                if (counts[c] == 0) {
                    // Re-seed empty cluster with a random training vector
                    int fallback = rng.nextInt(n);
                    System.arraycopy(data, fallback * dim, centroids, cOffset, dim);
                } else {
                    double inv = 1.0 / counts[c];
                    for (int j = 0; j < dim; j++) {
                        centroids[cOffset + j] = (float) (sums[cOffset + j] * inv);
                    }
                }
            }

            System.out.printf("  [KMeans] iter %2d/%d | reassigned=%d%n", iter + 1, iters, changed);
            if (changed == 0) break;
        }

        return new Model(nlist, dim, centroids);
    }

    // Finds the closest centroid index (0..nlist-1) for vector query[qOffset..]
    public static int findNearestCentroid(float[] query, int qOffset, float[] centroids, int nlist, int dim) {
        int bestC = 0;
        float bestDist = Float.POSITIVE_INFINITY;
        for (int c = 0; c < nlist; c++) {
            float d = FlatIndex.l2Squared(query, qOffset, centroids, c * dim, dim);
            if (d < bestDist) {
                bestDist = d;
                bestC = c;
            }
        }
        return bestC;
    }
}
