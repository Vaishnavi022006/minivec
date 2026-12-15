import java.util.Comparator;
import java.util.PriorityQueue;

public class IVFSQ8Index implements VectorIndex {

    private final int dim;
    private final int nlist;
    private final float[] centroids;
    private final float[] mins;        // per-dimension minimum
    private final float[] scales;      // per-dimension (max - min) / 255.0f
    private final int[][] listIds;     // listIds[c] = original base IDs in cluster c
    private final byte[][] listCodes;  // listCodes[c] = 1 byte per dimension (4x smaller than float[])
    private int nprobe;

    public IVFSQ8Index(KMeans.Model model, float[] baseData, int baseCount, int nprobe) {
        this.dim = model.dim();
        this.nlist = model.nlist();
        this.centroids = model.centroids();
        this.nprobe = nprobe;

        // 1. Calibrate per-dimension min and scale across base vectors
        this.mins = new float[dim];
        this.scales = new float[dim];
        float[] maxs = new float[dim];
        for (int j = 0; j < dim; j++) {
            mins[j] = Float.POSITIVE_INFINITY;
            maxs[j] = Float.NEGATIVE_INFINITY;
        }
        for (int i = 0; i < baseCount; i++) {
            int offset = i * dim;
            for (int j = 0; j < dim; j++) {
                float v = baseData[offset + j];
                if (v < mins[j]) mins[j] = v;
                if (v > maxs[j]) maxs[j] = v;
            }
        }
        for (int j = 0; j < dim; j++) {
            float range = maxs[j] - mins[j];
            scales[j] = (range > 0f) ? (range / 255.0f) : 1.0f;
        }

        // 2. Assign base vectors to nearest centroids
        int[] assignments = new int[baseCount];
        int[] counts = new int[nlist];
        for (int i = 0; i < baseCount; i++) {
            int c = KMeans.findNearestCentroid(baseData, i * dim, centroids, nlist, dim);
            assignments[i] = c;
            counts[c]++;
        }

        // Allocate 1-byte-per-dimension compressed lists
        this.listIds = new int[nlist][];
        this.listCodes = new byte[nlist][];
        for (int c = 0; c < nlist; c++) {
            listIds[c] = new int[counts[c]];
            listCodes[c] = new byte[counts[c] * dim];
        }

        // 3. Quantize each vector into uint8 [0..255] codes
        int[] cursor = new int[nlist];
        for (int i = 0; i < baseCount; i++) {
            int c = assignments[i];
            int pos = cursor[c]++;
            listIds[c][pos] = i;

            int srcOffset = i * dim;
            int dstOffset = pos * dim;
            for (int j = 0; j < dim; j++) {
                int q = Math.round((baseData[srcOffset + j] - mins[j]) / scales[j]);
                if (q < 0) q = 0;
                else if (q > 255) q = 255;
                listCodes[c][dstOffset + j] = (byte) q;
            }
        }
    }

    public void setNprobe(int nprobe) {
        this.nprobe = Math.max(1, Math.min(nprobe, nlist));
    }

    public long vectorPayloadBytes() {
        long total = 0;
        for (byte[] codes : listCodes) {
            total += codes.length;
        }
        return total;
    }

    @Override
    public FlatIndex.SearchResult[] search(float[] query, int qOffset, int k) {
        // 1. Coarse search over centroids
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

        // 2. Build Asymmetric Distance Computation (ADC) lookup table: dim x 256 floats
        float[] lut = new float[dim * 256];
        for (int j = 0; j < dim; j++) {
            float qVal = query[qOffset + j];
            float minVal = mins[j];
            float step = scales[j];
            int rowOffset = j * 256;
            for (int code = 0; code < 256; code++) {
                float diff = qVal - (minVal + code * step);
                lut[rowOffset + code] = diff * diff;
            }
        }

        // 3. Scan compressed codes using pure table lookups
        PriorityQueue<FlatIndex.SearchResult> topKHeap = new PriorityQueue<>(
                k + 1,
                Comparator.comparingDouble(FlatIndex.SearchResult::dist).reversed()
        );

        for (FlatIndex.SearchResult probe : centroidHeap) {
            int c = probe.id();
            int[] ids = listIds[c];
            byte[] codes = listCodes[c];
            int len = ids.length;

            for (int i = 0; i < len; i++) {
                int codeOffset = i * dim;
                float d = 0f;
                for (int j = 0; j < dim; j++) {
                    d += lut[(j << 8) + (codes[codeOffset + j] & 0xFF)];
                }
                if (topKHeap.size() < k) {
                    topKHeap.offer(new FlatIndex.SearchResult(ids[i], d));
                } else if (d < topKHeap.peek().dist()) {
                    topKHeap.poll();
                    topKHeap.offer(new FlatIndex.SearchResult(ids[i], d));
                }
            }
        }

        FlatIndex.SearchResult[] results = new FlatIndex.SearchResult[topKHeap.size()];
        for (int idx = results.length - 1; idx >= 0; idx--) {
            results[idx] = topKHeap.poll();
        }
        return results;
    }
}
