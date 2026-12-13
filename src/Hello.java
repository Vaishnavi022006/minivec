public class Hello {
    public static void main(String[] args) {
        System.out.println("Java Version: " + System.getProperty("java.version"));
        System.out.println("Max Heap (MB): " + (Runtime.getRuntime().maxMemory() / (1024 * 1024)));
        System.out.println("MiniVec Step 0 ready!");
    }
}
