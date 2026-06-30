import {ChatGroq} from "@langchain/groq";
import {ChatPromptTemplate} from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";
import {MongoDBAtlasVectorSearch} from "@langchain/mongodb";
import {MongoClient} from "mongodb";
import {HuggingFaceInferenceEmbeddings} from "@langchain/community/embeddings/hf";
import {RunnableSequence} from "@langchain/core/runnables";
import * as dotenv from "dotenv";
import * as readline from "readline";

dotenv.config();

async function runAdvancedAuditor() {
    const client = new MongoClient(process.env.MONGODB_URI);
    await client.connect();
    
    const parentCollection = client.db("genai").collection("legal_parents");
    const childCollection = client.db("genai").collection("legal_children");

    const embeddings = new HuggingFaceInferenceEmbeddings({
        apiKey: process.env.HUGGINGFACEHUB_API_KEY,
        model: "sentence-transformers/all-MiniLM-L6-v2",
    });

    // We only search the tiny children!
    const vectorStore = new MongoDBAtlasVectorSearch(embeddings, {
        collection: childCollection,
        indexName: "vector_index", 
        textKey: "text",
        embeddingKey: "embedding",
    });
    
    // We can pull more children because they are tiny
    const childRetriever = vectorStore.asRetriever(10); 

    const llm = new ChatGroq({ apiKey: process.env.GROQ_API_KEY, model: "llama-3.1-8b-instant", temperature: 0 });

   const rewritePrompt = ChatPromptTemplate.fromMessages([
        ["system", `You are a precise backend query transformation engine for a legal database. 
Your ONLY job is to rewrite the user's conversational question into clean, formal legal search terms for a keyword and vector database.

CRITICAL RULES:
1. Output ONLY the final raw search string. 
2. Do NOT include any introductory text, meta-commentary, or markdown quotes (e.g., never say "Here is your query:" or "Rewritten query:").
3. Do NOT hallucinate or inject external legal statutes, acts, or frameworks (like UTSA, EEA, or UCC) unless the user explicitly asks for them.
4. Focus entirely on translating casual words into formal document synonyms (e.g., translate "back out" to "termination cancellation", and translate "independently developed" to "independent development exclusion exceptions confidential information").`],
        ["human", "{question}"]
    ]);
    const queryTransformer = rewritePrompt.pipe(llm).pipe(new StringOutputParser());

    const answerPrompt = ChatPromptTemplate.fromTemplate(`
        Answer the user's question based ONLY on the following legal context.
        If the answer is not in the context, state: "I cannot find this in the provided legal documents."

        Context:
        {context}

        Question:
        {question}
    `);

    // --- THE MAGIC: MANUAL DOUBLE HOP RETRIEVAL ---
   const fetchParentContext = async (query) => {
        console.log(`\n[Vector Search Executing With]: "${query}"`);
        
        // HOP 1: Find the top 10 most relevant tiny sentences
        const childDocs = await childRetriever.invoke(query);
        
        console.log(`[Vector Search #1 Match]: "${childDocs[0].pageContent}"`);

        // Extract the unique parent IDs
        const uniqueParentIds = [...new Set(childDocs.map(doc => doc.metadata.parent_id))];
        console.log(`[System Debug] Found ${childDocs.length} matching sentences. Fetching ${uniqueParentIds.length} massive Parent chunks...`);

        // HOP 2: Fetch the massive chunks
        const parentDocs = await parentCollection.find({ _id: { $in: uniqueParentIds } }).toArray();
        
        // --- THE RAG DEBUGGER ---
        const bestParent = parentDocs.find(p => p._id === childDocs[0].metadata.parent_id);
        if (bestParent) {
            console.log(`\n[Context Debug] The exact Parent chunk retrieved for the #1 match:`);
            console.log(`"...${bestParent.text.substring(0, 250)}..."\n`);
        }
        // ------------------------

        return parentDocs.map(doc => doc.text).join("\n\n---\n\n");
    };

    const ragChain = RunnableSequence.from([
        {
            // We feed the RAW NATURAL QUESTION directly to the Vector Store
            context: async (input) => await fetchParentContext(input.question),
            question: (input) => input.question
        },
        answerPrompt,
        llm,
        new StringOutputParser()
    ]);

    const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
    console.log("\nAI: Enterprise Parent-Child Auditor initialized. Ask a question! (Type 'exit' to quit)");

    const askQuestion = () => {
        rl.question("You: ", async (userInput) => {
            if (userInput.toLowerCase() === "exit") { await client.close(); rl.close(); return; }
            
            try {
                // Notice: No Middleman AI is called here anymore!
                const response = await ragChain.invoke({ question: userInput });
                console.log("\nAI Answer: " + response + "\n");
            } catch (error) {
                console.error("\n[System Error]:", error.message);
            }
            askQuestion();
        });
    };
    askQuestion();
}

runAdvancedAuditor().catch(console.error);