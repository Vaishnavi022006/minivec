import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;

public class VectorIO {

    public record FloatVectors(int dim, int count, float[] data) {}
    public record IntVectors(int dim, int count, int[] data) {}

    private static int readAndValidateDim(FileChannel channel, String path) throws IOException {
        ByteBuffer header = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN);
        while (header.hasRemaining()) {
            if (channel.read(header) < 0) {
                throw new IOException("Empty or truncated header in file: " + path);
            }
        }
        header.flip();
        int dim = header.getInt();

        if (dim <= 0 || dim > 4096) {
            throw new IOException("Suspicious dimension " + dim + " in " + path + " (wrong byte order?)");
        }
        return dim;
    }

    public static FloatVectors readFvecs(String path, int maxVectors) throws IOException {
        try (FileChannel channel = FileChannel.open(Path.of(path))) {
            int dim = readAndValidateDim(channel, path);

            long recordSize = 4L + dim * 4L;
            if (channel.size() % recordSize != 0) {
                throw new IOException("File size is not a multiple of record size: " + path);
            }

            int totalRecords = (int) (channel.size() / recordSize);
            int n = Math.min(maxVectors, totalRecords);

            float[] data = new float[n * dim];
            ByteBuffer box = ByteBuffer.allocate((int) recordSize).order(ByteOrder.LITTLE_ENDIAN);

            channel.position(0);
            for (int r = 0; r < n; r++) {
                box.clear();
                while (box.hasRemaining()) {
                    if (channel.read(box) < 0) {
                        throw new IOException("Unexpected EOF at record " + r + " in " + path);
                    }
                }
                box.flip();

                int d = box.getInt();
                if (d != dim) {
                    throw new IOException("Corrupted/misaligned record " + r + ": expected dim " + dim + ", got " + d);
                }

                int offset = r * dim;
                for (int j = 0; j < dim; j++) {
                    data[offset + j] = box.getFloat();
                }
            }
            return new FloatVectors(dim, n, data);
        }
    }

    public static IntVectors readIvecs(String path, int maxVectors) throws IOException {
        try (FileChannel channel = FileChannel.open(Path.of(path))) {
            int dim = readAndValidateDim(channel, path);

            long recordSize = 4L + dim * 4L;
            if (channel.size() % recordSize != 0) {
                throw new IOException("File size is not a multiple of record size: " + path);
            }

            int totalRecords = (int) (channel.size() / recordSize);
            int n = Math.min(maxVectors, totalRecords);

            int[] data = new int[n * dim];
            ByteBuffer box = ByteBuffer.allocate((int) recordSize).order(ByteOrder.LITTLE_ENDIAN);

            channel.position(0);
            for (int r = 0; r < n; r++) {
                box.clear();
                while (box.hasRemaining()) {
                    if (channel.read(box) < 0) {
                        throw new IOException("Unexpected EOF at record " + r + " in " + path);
                    }
                }
                box.flip();

                int d = box.getInt();
                if (d != dim) {
                    throw new IOException("Corrupted/misaligned record " + r + ": expected dim " + dim + ", got " + d);
                }

                int offset = r * dim;
                for (int j = 0; j < dim; j++) {
                    data[offset + j] = box.getInt();
                }
            }
            return new IntVectors(dim, n, data);
        }
    }
}
