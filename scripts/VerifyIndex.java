import java.nio.file.Path;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.Term;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.TermQuery;
import org.apache.lucene.store.FSDirectory;

class VerifyIndex {
    public static void main(String[] args) throws Exception {
        try (var dir = FSDirectory.open(Path.of(args[0])); var reader = DirectoryReader.open(dir)) {
            var hits = new IndexSearcher(reader).search(new TermQuery(new Term("contents", "einstein")), 1);
            if (reader.numDocs() != Integer.parseInt(args[1]) || hits.scoreDocs.length != 1) {
                throw new IllegalStateException("Document count or control query failed");
            }
            System.out.println("Verified documents=" + reader.numDocs() + ", control query=einstein");
        }
    }
}
