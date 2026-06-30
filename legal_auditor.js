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
async function runLegalAuditor() {
    console.log("Starting Legal Auditor...");
    const client = new MongoClient(process.env.MONGODB_URI);
    await client.connect();
    const collection =client.db("genai").collection("genai");

    const embeddingModel = new HuggingFaceInferenceEmbeddings({
        apiKey: process.env.HUGGINGFACEHUB_API_KEY,
        model: "sentence-transformers/all-MiniLM-L6-v2",
    });
    const vectorStore=new MongoDBAtlasVectorSearch(embeddingModel, {
        collection: collection,
        indexName: "hybrid_index",
        textKey: "text",
        embeddingKey: "embedding",
    });
    const retriever = vectorStore.asRetriever(10);

    const llm = new ChatGroq({
        apiKey: process.env.GROQ_API_KEY,
        model: "llama-3.1-8b-instant",
        temperature: 0,
    });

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
     const formatDocumentAsString=(documents)=>documents.map((doc)=>doc.pageContent).join("\n\n");

     const ragChain = RunnableSequence.from([
        // Step A: We now expect the specific query to be handed to us directly
        {
            context: async (input) => {
                const docs = await retriever.invoke(input.transformed_query);
                return formatDocumentAsString(docs);
            },
            question: (input) => input.original_question
        },
        // Step B: Feed context and the original question to the final AI prompt
        answerPrompt,
        llm,
        new StringOutputParser()
    ]);

    // 7. Terminal Interface
    const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
    console.log("\nAI: Legal Auditor initialized. What contract clauses are you looking for? (Type 'exit' to quit)");

    const askQuestion = () => {
        rl.question("You: ", async (userInput) => {
            if (userInput.toLowerCase() === "exit") {
                await client.close();
                rl.close();
                return;
            }
            console.log("AI: Auditing documents...");

            try {
                // STEP 1: Explicitly run the Middleman first
                const specificQuery = await queryTransformer.invoke({ question: userInput });
                console.log(`\n[Middleman AI Rewrote Query To]: "${specificQuery}"`);

                // STEP 2: Pass the guaranteed results into the retrieval chain
                const response = await ragChain.invoke({
                    transformed_query: specificQuery,
                    original_question: userInput
                });
console.log("\nAI Answer: " + response + "\n");
            } catch (error) {
                console.error("\n[System Error]:", error.message);
            }            askQuestion();
        });
    };
    
    askQuestion();
}

runLegalAuditor().catch(console.error);