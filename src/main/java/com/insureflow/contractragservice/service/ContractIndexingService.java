package com.insureflow.contractragservice.service;

// ✅ LangChain4j imports
import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.document.loader.FileSystemDocumentLoader;
import dev.langchain4j.data.document.parser.apache.pdfbox.ApachePdfBoxDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingStore;

import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.core.io.ClassPathResource;
import org.springframework.stereotype.Service;

import java.nio.file.Path;
import java.util.List;

/**
 * ContractIndexingService — Indexation des contrats BNA dans pgvector
 * ✅ Migré vers LangChain4j (remplace Spring AI)
 *
 * Pipeline :
 * 1. Lire les PDFs via LangChain4j ApachePdfBoxDocumentParser
 * 2. Découper en chunks via LangChain4j DocumentSplitters
 * 3. Ajouter les métadonnées métier à chaque chunk
 * 4. Générer les embeddings via Ollama (LangChain4j EmbeddingModel)
 * 5. Stocker dans pgvector (LangChain4j EmbeddingStore)
 */
@Service
@RequiredArgsConstructor
@Slf4j
public class ContractIndexingService {

    // ✅ LangChain4j — remplace Spring AI VectorStore
    private final EmbeddingStore<TextSegment> embeddingStore;

    // ✅ LangChain4j — remplace Spring AI OllamaEmbeddingModel
    private final EmbeddingModel embeddingModel;

    // ════════════════════════════════════════════════════════════════
    // INDEXER TOUS LES CONTRATS BNA
    // ════════════════════════════════════════════════════════════════
    public int indexAllContracts() {
        int total = 0;

        // ── Contrat 1 : AUTO ─────────────────────────────────────
        total += indexContract(
                "contracts/521_AFFAIRES_ET_PROMENADES.pdf",
                "AUTO",
                "521-AFFAIRES-PROMENADES"
        );

        // ── Contrat 2 : SCOLAIRE ─────────────────────────────────
        total += indexContract(
                "contracts/171_-_Multirisques_Etablissement_Scolaire.pdf",
                "SCOLAIRE",
                "171-MULTIRISQUES-SCOLAIRE"
        );

        // ── Contrat 3 : HOME ─────────────────────────────────────
        total += indexContract(
                "contracts/HOME_MULTIRISQUES_HABITATION.pdf",
                "HOME",
                "432-MULTIRISQUES-HABITATION"
        );

        // ── Contrat 4 : HEALTH ───────────────────────────────────
        total += indexContract(
                "contracts/HEALTH_INDIVIDUELLE_ACCIDENTS_SANTE.pdf",
                "HEALTH",
                "311-INDIVIDUELLE-ACCIDENTS-SANTE"
        );

        // ── Contrat 5 : OTHER ────────────────────────────────────
        total += indexContract(
                "contracts/OTHER_MULTIRISQUES_DIVERS.pdf",
                "OTHER",
                "621-MULTIRISQUES-DIVERS"
        );

        log.info("✅ Total chunks indexés dans pgvector : {}", total);
        return total;
    }

    // ════════════════════════════════════════════════════════════════
    // INDEXER UN CONTRAT — Pipeline LangChain4j
    //
    // ÉTAPE 1 — Lecture PDF (ApachePdfBoxDocumentParser)
    // ÉTAPE 2 — Ajout métadonnées (contractType, contractRef...)
    // ÉTAPE 3 — Découpage en chunks (DocumentSplitters)
    // ÉTAPE 4 — Génération embeddings (Ollama via LangChain4j)
    // ÉTAPE 5 — Stockage pgvector (EmbeddingStore)
    // ════════════════════════════════════════════════════════════════
    public int indexContract(String pdfPath,
                             String contractType,
                             String contractRef) {
        try {
            log.info("─────────────────────────────────────────");
            log.info("Indexation : {} [{}]", contractRef, contractType);
            log.info("PDF source : {}", pdfPath);

            // ── ÉTAPE 1 : Lecture du PDF (LangChain4j) ────────────
            // ApachePdfBoxDocumentParser → remplace PagePdfDocumentReader Spring AI
            Path pdfFilePath = new ClassPathResource(pdfPath).getFile().toPath();

            Document document = FileSystemDocumentLoader.loadDocument(
                    pdfFilePath,
                    new ApachePdfBoxDocumentParser()
            );
            log.info("PDF lu : {} caractères", document.text().length());

            // ── ÉTAPE 2 : Ajout des métadonnées métier ────────────
            // Mêmes métadonnées qu'avant → filtre par contractType dans pgvector
            document.metadata().put("contractType", contractType);
            document.metadata().put("contractRef",  contractRef);
            document.metadata().put("company",      "BNA Assurances");
            document.metadata().put("version",      "2026");
            document.metadata().put("source",       pdfPath);

            // ── ÉTAPE 3 : Découpage en chunks (LangChain4j) ───────
            // DocumentSplitters.recursive → remplace TokenTextSplitter Spring AI
            // 400 tokens par chunk, 50 tokens d'overlap
            DocumentSplitter splitter = DocumentSplitters.recursive(400, 50);
            List<TextSegment> segments = splitter.split(document);
            log.info("Découpage terminé : {} chunk(s) créé(s)", segments.size());

            // ── ÉTAPE 4 : Génération embeddings (Ollama LangChain4j) ──
            // embeddingModel.embedAll() → remplace vectorStore.add() Spring AI
            // Ollama (nomic-embed-text) génère les vecteurs 768 dim
            List<Embedding> embeddings = embeddingModel
                    .embedAll(segments)
                    .content();
            log.info("✅ {} embeddings générés via Ollama", embeddings.size());

            // ── ÉTAPE 5 : Stockage dans pgvector (LangChain4j) ────
            // embeddingStore.addAll() → remplace vectorStore.add() Spring AI
            // Stocke : texte + vecteur + métadonnées dans contract_chunks
            embeddingStore.addAll(embeddings, segments);
            log.info("✅ Contrat {} stocké dans pgvector", contractRef);
            log.info("─────────────────────────────────────────");

            return segments.size();

        } catch (Exception e) {
            log.error("Erreur indexation [{}] : {}", pdfPath, e.getMessage());
            log.error("Vérifiez que le PDF existe dans src/main/resources/{}", pdfPath);
            throw new RuntimeException("Erreur indexation : " + e.getMessage());
        }
    }
}