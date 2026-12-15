import java.util.Comparator;
import java.util.PriorityQueue;

public class FlatIndex {

    // Stores one match: the vector's ID (0 to 999,999) and its squared distance to the query
    public record SearchResult(int id, float dist) {}

    private final int dim;
    private final int count;
    private final float[] baseData;

    public FlatIndex(int dim, int count, float[] baseData) {
        this.dim = dim;
        this.count = count;
        this.baseData = baseData;
    }

    // Computes squared L2 distance between vector 'a' (at aOffset) and vector 'b' (at bOffset)
    public static float l2Squared(float[] a, int aOffset, float[] b, int bOffset, int dim) {
        float sum = 0f;
        for (int j = 0; j < dim; j++) {
            float diff = a[aOffset + j] - b[bOffset + j];
            sum += diff * diff;
        }
        return sum;
    }

    // Scans all vectors and keeps the top-k closest using a Max-Heap
    public SearchResult[] search(float[] query, int qOffset, int k) {
        // Reversed comparator puts the LARGEST distance at the top of the heap
        PriorityQueue<SearchResult> maxHeap = new PriorityQueue<>(
                k + 1,
                Comparator.comparingDouble(SearchResult::dist).reversed()
        );

        for (int i = 0; i < count; i++) {
            float d = l2Squared(query, qOffset, baseData, i * dim, dim);

            if (maxHeap.size() < k) {
                maxHeap.offer(new SearchResult(i, d));
            } else if (d < maxHeap.peek().dist()) {
                maxHeap.poll();
                maxHeap.offer(new SearchResult(i, d));
            }
        }

        // Empty the max-heap from back to front so results[0] is the closest match
        SearchResult[] results = new SearchResult[maxHeap.size()];
        for (int idx = results.length - 1; idx >= 0; idx--) {
            results[idx] = maxHeap.poll();
        }
        return results;
    }
}
