import {PDFLoader} from "@langchain/community/document_loaders/fs/pdf";
import {RecursiveCharacterTextSplitter} from "@langchain/textsplitters";
import {MongoDBAtlasVectorSearch} from "@langchain/mongodb";
import {MongoClient} from "mongodb";
import {HuggingFaceInferenceEmbeddings} from "@langchain/community/embeddings/hf";
import crypto from "crypto";
import * as dotenv from "dotenv";

dotenv.config();

async function ingestParentChild() {
    console.log("1. Loading PDF...");
    const loader = new PDFLoader("Mutual.pdf");
    const rawDocs = await loader.load();

    // 2. Define our TWO splitters
    // 2. Define our TWO splitters
    const parentSplitter = new RecursiveCharacterTextSplitter({
        chunkSize: 3000, 
        chunkOverlap: 400, // Large overlap ensures headers bleed into the next chunk
        separators: ["\n\n", "\n", " ", ""], // STRICT INSTRUCTION: Cut at paragraphs first!
    });

    const childSplitter = new RecursiveCharacterTextSplitter({
        chunkSize: 400, // Tiny chunks (single sentences or clauses)
        chunkOverlap: 50,
    });

    console.log("3. Connecting to MongoDB Databases...");
    const client = new MongoClient(process.env.MONGODB_URI);
    await client.connect();
    
    // We need TWO collections now
    const parentCollection = client.db("genai").collection("legal_parents");
    const childCollection = client.db("genai").collection("legal_children");

    // Clear old data for clean testing
    await parentCollection.deleteMany({});
    await childCollection.deleteMany({});

    console.log("4. Executing Parent-Child Chunking...");
    const parentDocs = await parentSplitter.splitDocuments(rawDocs);
    const allChildDocs = [];
    const parentRecordsForMongo = [];

    // The Librarian Logic: Link children to their specific parent
    for (const parent of parentDocs) {
        // Generate a unique ID for this massive chunk
        const parentId = crypto.randomUUID(); 
        
        // Save the parent for the Document Store
        parentRecordsForMongo.push({
            _id: parentId,
            text: parent.pageContent,
            metadata: parent.metadata
        });

        // Slice this specific parent into tiny children
        const childDocs = await childSplitter.splitDocuments([parent]);
        
        // Inject the Parent's ID into every child's metadata
        for (const child of childDocs) {
            child.metadata = { ...child.metadata, parent_id: parentId };
            allChildDocs.push(child);
        }
    }

    console.log(`Created ${parentRecordsForMongo.length} Parents and ${allChildDocs.length} Children.`);

    console.log("5. Uploading Parents to standard Document Store...");
    await parentCollection.insertMany(parentRecordsForMongo);

    console.log("6. Uploading Children to Vector Store (Embedding)...");
    const embeddings = new HuggingFaceInferenceEmbeddings({
        apiKey: process.env.HUGGINGFACEHUB_API_KEY,
        model: "sentence-transformers/all-MiniLM-L6-v2",
    });

    await MongoDBAtlasVectorSearch.fromDocuments(allChildDocs, embeddings, {
        collection: childCollection,
        indexName: "vector_index", // Point this to your Vector Index on the children collection
        textKey: "text",
        embeddingKey: "embedding",
    });

    console.log("✅ Parent-Child Ingestion Complete!");
    await client.close();
}

ingestParentChild().catch(console.error);