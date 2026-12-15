public interface VectorIndex {
    FlatIndex.SearchResult[] search(float[] query, int qOffset, int k);
}
