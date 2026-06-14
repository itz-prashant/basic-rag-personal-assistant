import { DirectoryLoader } from "@langchain/classic/document_loaders/fs/directory";
import { TextLoader } from "@langchain/classic/document_loaders/fs/text";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import vectorStore from "./vector";

const loader = new DirectoryLoader("./knowledge_base", {
    '.txt': (path)=> new TextLoader(path)
})

const docs = await loader.load()

const textsplitter = new RecursiveCharacterTextSplitter({
    chunkSize: 500,
    chunkOverlap: 100
})

const chunks  = await textsplitter.splitDocuments(docs)

console.log("Start")
await vectorStore.addDocuments(chunks)

console.log("Indexing completed successfully")