import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.util.Arrays;

public class VectorIO {
    public static void main(String[] args) throws IOException {
        // 1. Open the file
        try (FileChannel channel = FileChannel.open(Path.of("data/sift/sift_base.fvecs"))) {

            // 2. Create a 516-byte box (4 bytes for dimension + 128*4 bytes for floats)
            //    and set byte order to LITTLE_ENDIAN so Java reads numbers properly
            ByteBuffer box = ByteBuffer.allocate(516).order(ByteOrder.LITTLE_ENDIAN);

            // 3. Pull the first 516 bytes from the file into the box
            channel.read(box);

            // 4. Flip the box from "filling mode" to "reading mode"
            box.flip();

            // 5. Read the first 4 bytes (the dimension = 128)
            int dim = box.getInt();
            System.out.println("Dimension: " + dim);

            // 6. Read the next 128 floats into a Java array
            float[] firstVector = new float[dim];
            for (int i = 0; i < dim; i++) {
                firstVector[i] = box.getFloat();
            }

            System.out.println("First 10 numbers: " + Arrays.toString(Arrays.copyOf(firstVector, 10)));
        }
    }
}
