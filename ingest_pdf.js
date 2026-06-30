import {PDFLoader} from "@langchain/community/document_loaders/fs/pdf";
import {RecursiveCharacterTextSplitter} from "@langchain/textsplitters";
import {MongoDBAtlasVectorSearch} from "@langchain/mongodb";
import {MongoClient} from "mongodb";
import {HuggingFaceInferenceEmbeddings} from "@langchain/community/embeddings/hf";
import * as dotenv from "dotenv";
dotenv.config();

async function ingestPDF() {
    const loader = new PDFLoader("Mutual.pdf");
    const rawDocs = await loader.load();

    const textSplitter = new RecursiveCharacterTextSplitter({
        chunkSize: 1000,
        chunkOverlap: 200,
    });
    const docs = await textSplitter.splitDocuments(rawDocs);

    const client = new MongoClient(process.env.MONGODB_URI);
    await client.connect();
    const collection = client.db("genai").collection("genai");

    const embeddingModel = new HuggingFaceInferenceEmbeddings({
        apiKey: process.env.HUGGINGFACEHUB_API_KEY,
        model: "sentence-transformers/all-MiniLM-L6-v2",
    });
    await MongoDBAtlasVectorSearch.fromDocuments(docs, embeddingModel, {
        collection: collection,
        indexName: "hybrid_index",
        textKey: "text",
        embeddingKey: "embedding",
    });
    await client.close();
}
ingestPDF().catch(console.error);