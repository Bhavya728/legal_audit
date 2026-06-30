import {ChatGroq} from "@langchain/groq";
import {ChatPromptTemplate} from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";
import * as dotenv from "dotenv";
dotenv.config();
const llm = new ChatGroq({
    apiKey: process.env.GROQ_API_KEY,
    model: "llama-3.1-8b-instant",
    temperature: 0,
});
const rewritePrompt = ChatPromptTemplate.fromMessages([
    ["system", "You are an expert legal assistant. Your ONLY job is to rewrite the user's vague question into a highly specific query for a legal database. Do not answer the question itself."],
    ["human", "{question}"]
]);
const queryTransformer = rewritePrompt.pipe(llm).pipe(new StringOutputParser());

async function testTransformer() {
    const vagueQuestion = "What does it say about termination?";
    const specificQuery = await queryTransformer.invoke({ question: vagueQuestion });
    console.log("Vague Question:", vagueQuestion);
    console.log("Specific Query:", specificQuery);
}
testTransformer().catch(console.error);