# MiniVec notes

## Dataset (SIFT1M, verified)
- sift_base.fvecs: 1,000,000 vectors, 128 dims
- sift_query.fvecs: 10,000 queries
- sift_groundtruth.ivecs: 10,000 rows, 100 neighbor IDs each
- All values are whole numbers: min 0, max 218, non-whole values 0
- So SQ8 can store values directly as unsigned bytes (read with b & 0xFF)

## Step 2: FlatIndex (exact search)
- Recall@10 = 0.9990 on the first 100 queries
- The one miss (query 82) is a distance tie: 10th distance 65401 on both sides
- Use tie-aware recall from now on
- Latency varied between runs (48 to 216 ms/query), so it is not a reliable number yet. Step 3 fixes this with warm-up, p50 and p95.
