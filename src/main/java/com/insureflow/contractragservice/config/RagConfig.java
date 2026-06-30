package com.insureflow.contractragservice.config;

import com.fasterxml.jackson.databind.ObjectMapper;

// ✅ LangChain4j imports
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.ollama.OllamaEmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.pgvector.PgVectorEmbeddingStore;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.web.servlet.config.annotation.CorsRegistry;
import org.springframework.web.servlet.config.annotation.WebMvcConfigurer;

import java.time.Duration;

@Configuration
public class RagConfig {

    // ✅ Ollama config depuis application.yml
    @Value("${langchain4j.ollama.embedding-model.base-url:http://localhost:11434}")
    private String ollamaBaseUrl;

    @Value("${langchain4j.ollama.embedding-model.model-name:nomic-embed-text}")
    private String ollamaModel;

    // ✅ pgvector config depuis application.yml
    @Value("${pgvector.host:localhost}")
    private String pgHost;

    @Value("${pgvector.port:5433}")
    private int pgPort;

    @Value("${pgvector.database:rag_db}")
    private String pgDatabase;

    @Value("${pgvector.user:postgres}")
    private String pgUser;

    @Value("${pgvector.password:0000}")
    private String pgPassword;

    @Value("${pgvector.table:contract_chunks}")
    private String pgTable;

    @Value("${pgvector.dimension:768}")
    private int pgDimension;

    // ════════════════════════════════════════════════════════════
    // ✅ Ollama Embedding Model (LangChain4j)
    // Remplace Spring AI OllamaEmbeddingModel
    // Génère les vecteurs 768 dim via nomic-embed-text
    // ════════════════════════════════════════════════════════════
    @Bean
    public EmbeddingModel embeddingModel() {
        return OllamaEmbeddingModel.builder()
                .baseUrl(ollamaBaseUrl)
                .modelName(ollamaModel)
                .timeout(Duration.ofSeconds(60))
                .build();
    }

    // ════════════════════════════════════════════════════════════
    // ✅ pgvector EmbeddingStore (LangChain4j)
    // Remplace Spring AI PgVectorStore
    // Même table contract_chunks → données existantes réutilisables
    // ════════════════════════════════════════════════════════════
    @Bean
    public EmbeddingStore<TextSegment> embeddingStore() {
        return PgVectorEmbeddingStore.builder()
                .host(pgHost)
                .port(pgPort)
                .database(pgDatabase)
                .user(pgUser)
                .password(pgPassword)
                .table(pgTable)               // ← même nom : contract_chunks ✅
                .dimension(pgDimension)       // ← même dimension : 768 ✅
                .build();
    }

    // ════════════════════════════════════════════════════════════
    // ObjectMapper — inchangé
    // ════════════════════════════════════════════════════════════
    @Bean
    public ObjectMapper objectMapper() {
        return new ObjectMapper();
    }

    // ════════════════════════════════════════════════════════════
    // CORS — inchangé
    // ════════════════════════════════════════════════════════════
    @Configuration
    public class CorsConfig {

        @Bean
        public WebMvcConfigurer corsConfigurer() {
            return new WebMvcConfigurer() {
                @Override
                public void addCorsMappings(CorsRegistry registry) {
                    registry.addMapping("/api/**")
                            .allowedOrigins("http://localhost:4200")
                            .allowedMethods("GET", "POST", "PUT", "DELETE", "OPTIONS")
                            .allowedHeaders("*");
                }
            };
        }
    }
}