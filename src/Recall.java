public class Recall {

    public static double recallAtK(
            FlatIndex.SearchResult[] hits,
            float[] queries, int qOffset,
            float[] base, int dim,
            int[] gt, int gtOffset,
            int k) {

        int kthNeighborId = gt[gtOffset + k - 1];
        float threshold = FlatIndex.l2Squared(
                queries, qOffset,
                base, kthNeighborId * dim,
                dim
        );

        int count = 0;
        for (FlatIndex.SearchResult hit : hits) {
            if (hit.dist() <= threshold) {
                count++;
            }
        }
        return count / (double) k;
    }
}
