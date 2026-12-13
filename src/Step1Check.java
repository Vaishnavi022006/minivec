import java.io.IOException;
import java.util.Arrays;

public class Step1Check {
    public static void main(String[] args) throws IOException {
        // 1. Read sift_query.fvecs
        VectorIO.FloatVectors queries = VectorIO.readFvecs("data/sift/sift_query.fvecs", Integer.MAX_VALUE);
        System.out.println("1. Queries -> dim: " + queries.dim() + ", count: " + queries.count());

        // 2. First 12 values of query 0
        System.out.println("2. Query 0 (first 12 values): " + Arrays.toString(Arrays.copyOf(queries.data(), 12)));

        // 3. Read sift_groundtruth.ivecs and check ID range [0, 999,999]
        VectorIO.IntVectors gt = VectorIO.readIvecs("data/sift/sift_groundtruth.ivecs", Integer.MAX_VALUE);
        int outOfBounds = 0;
        for (int id : gt.data()) {
            if (id < 0 || id >= 1_000_000) {
                outOfBounds++;
            }
        }
        System.out.println("3. Groundtruth -> dim: " + gt.dim() + ", count: " + gt.count());
        System.out.println("   Row 0 (first 10 IDs): " + Arrays.toString(Arrays.copyOf(gt.data(), 10)));
        System.out.println("   Out-of-bounds IDs: " + outOfBounds);

        // 4. Read sift_base.fvecs and time the load
        long start = System.nanoTime();
        VectorIO.FloatVectors base = VectorIO.readFvecs("data/sift/sift_base.fvecs", Integer.MAX_VALUE);
        double elapsedMs = (System.nanoTime() - start) / 1_000_000.0;
        System.out.printf("4. Base -> dim: %d, count: %d (loaded in %.2f ms)%n",
                base.dim(), base.count(), elapsedMs);

        // 5. Find min, max, and non-whole-number count across all base values
        float min = Float.POSITIVE_INFINITY;
        float max = Float.NEGATIVE_INFINITY;
        long nonWholeCount = 0;
        for (float v : base.data()) {
            if (v < min) min = v;
            if (v > max) max = v;
            if (v != Math.rint(v)) {
                nonWholeCount++;
            }
        }
        System.out.println("5. Base stats -> min: " + min + ", max: " + max + ", non-whole values: " + nonWholeCount);
    }
}
