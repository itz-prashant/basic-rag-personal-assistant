import { OllamaEmbeddings } from "@langchain/ollama";
import { PGVectorStore, type DistanceStrategy } from "@langchain/pgvector";
import type { ProviderToolSearchMiddlewareConfig } from "langchain";

const embeddings = new OllamaEmbeddings({
  model: "qwen3-embedding:8b", // Default value
  baseUrl: "http://localhost:11434", // Default value
});

const config = {
  postgresConnectionOptions: {
    type: "postgres",
    host: "127.0.0.1",
    port: 5433,
    user: "root",
    password: "root",
    database: "my_vector_db",
  } as ProviderToolSearchMiddlewareConfig,
  tableName: "testlangchainjs",
  columns: {
    idColumnName: "id",
    vectorColumnName: "vector",
    contentColumnName: "content",
    metadataColumnName: "metadata",
  },
  // supported distance strategies: cosine (default), innerProduct, or euclidean
  distanceStrategy: "cosine" as DistanceStrategy,
};

const vectorStore = await PGVectorStore.initialize(
  embeddings,
  config
);

export default vectorStore