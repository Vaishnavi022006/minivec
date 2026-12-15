import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.Locale;

public class Benchmark {

    public static void run(
            String name,
            String param,
            VectorIndex index,
            int warmup,
            int timed,
            VectorIO.FloatVectors base,
            VectorIO.FloatVectors queries,
            VectorIO.IntVectors gt,
            int k) throws IOException {

        int dim = base.dim();

        // 1. Warm-up phase (not recorded)
        for (int q = 0; q < warmup; q++) {
            index.search(queries.data(), (q % queries.count()) * dim, k);
        }

        // 2. Timed phase
        long[] timesNs = new long[timed];
        double totalRecall = 0.0;

        for (int i = 0; i < timed; i++) {
            int q = (warmup + i) % queries.count();
            int qOffset = q * dim;
            int gtOffset = q * gt.dim();

            long t0 = System.nanoTime();
            FlatIndex.SearchResult[] hits = index.search(queries.data(), qOffset, k);
            timesNs[i] = System.nanoTime() - t0;

            totalRecall += Recall.recallAtK(
                    hits, queries.data(), qOffset,
                    base.data(), dim,
                    gt.data(), gtOffset, k
            );
        }

        // 3. Nearest-rank p50 & p95 in milliseconds
        Arrays.sort(timesNs);
        int idx50 = (int) Math.ceil(0.50 * timed) - 1;
        int idx95 = (int) Math.ceil(0.95 * timed) - 1;
        double p50Ms = timesNs[idx50] / 1_000_000.0;
        double p95Ms = timesNs[idx95] / 1_000_000.0;
        double avgRecall = totalRecall / timed;

        // 4. Console summary
        System.out.printf(Locale.US,
                "%-10s | param=%-10s | recall@%d=%.4f | p50=%6.2f ms | p95=%6.2f ms%n",
                name, param, k, avgRecall, p50Ms, p95Ms);

        // 5. Append to results.csv (write header if file doesn't exist yet)
        Path csvPath = Path.of("results.csv");
        boolean needsHeader = !Files.exists(csvPath) || Files.size(csvPath) == 0;
        StringBuilder sb = new StringBuilder();
        if (needsHeader) {
            sb.append("index,param,recall,p50_ms,p95_ms\n");
        }
        sb.append(String.format(Locale.US, "%s,%s,%.4f,%.2f,%.2f%n",
                name, param, avgRecall, p50Ms, p95Ms));

        Files.writeString(csvPath, sb.toString(),
                StandardOpenOption.CREATE, StandardOpenOption.APPEND);
    }

    public static void main(String[] args) throws IOException {
        VectorIO.FloatVectors base = VectorIO.readFvecs("data/sift/sift_base.fvecs", Integer.MAX_VALUE);
        VectorIO.FloatVectors queries = VectorIO.readFvecs("data/sift/sift_query.fvecs", Integer.MAX_VALUE);
        VectorIO.IntVectors gt = VectorIO.readIvecs("data/sift/sift_groundtruth.ivecs", Integer.MAX_VALUE);

        System.out.println("Training KMeans (nlist=256)...");
        KMeans.Model model = KMeans.train(base.data(), base.count(), base.dim(), 256, 50_000, 15, 42L);

        IVFSQ8Index sq8 = new IVFSQ8Index(model, base.data(), base.count(), 8);
        double floatMb = (base.data().length * 4.0) / (1024 * 1024);
        double sq8Mb = sq8.vectorPayloadBytes() / (1024.0 * 1024.0);
        System.out.printf(Locale.US, "Vector Payload Memory -> Float32: %.1f MB | SQ8: %.1f MB (%.2fx compression)%n",
                floatMb, sq8Mb, floatMb / sq8Mb);

        for (int nprobe : new int[]{4, 8, 16, 32}) {
            sq8.setNprobe(nprobe);
            run("ivf-sq8", "nprobe=" + nprobe, sq8, 200, 1000, base, queries, gt, 10);
        }
    }
}
