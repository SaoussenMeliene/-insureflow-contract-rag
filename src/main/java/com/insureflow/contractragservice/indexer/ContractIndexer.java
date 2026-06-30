package com.insureflow.contractragservice.indexer;

import com.insureflow.contractragservice.service.ContractIndexingService;

// ✅ LangChain4j imports — remplace Spring AI VectorStore
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingStore;

import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.boot.context.event.ApplicationReadyEvent;
import org.springframework.context.event.EventListener;
import org.springframework.stereotype.Component;

import java.util.List;

@Component
@RequiredArgsConstructor
@Slf4j
public class ContractIndexer {

    private final ContractIndexingService     indexingService;

    // ✅ LangChain4j — remplace Spring AI VectorStore
    private final EmbeddingStore<TextSegment> embeddingStore;
    private final EmbeddingModel              embeddingModel;

    // ════════════════════════════════════════════════════════════════
    // INDEXATION AU DÉMARRAGE
    // Déclenché par ApplicationReadyEvent — après démarrage complet
    // Indexation sélective : uniquement les contrats manquants
    // ════════════════════════════════════════════════════════════════
    @EventListener(ApplicationReadyEvent.class)
    public void indexOnStartup() {
        try {
            log.info("═══════════════════════════════════════════════");
            log.info("Vérification de l'index des contrats BNA...");
            log.info("═══════════════════════════════════════════════");

            // ✅ Vérification de chaque contrat via LangChain4j
            boolean autoIndexed     = isContractIndexed("521-AFFAIRES-PROMENADES");
            boolean scolaireIndexed = isContractIndexed("171-MULTIRISQUES-SCOLAIRE");
            boolean homeIndexed     = isContractIndexed("432-MULTIRISQUES-HABITATION");
            boolean healthIndexed   = isContractIndexed("311-INDIVIDUELLE-ACCIDENTS-SANTE");
            boolean otherIndexed    = isContractIndexed("621-MULTIRISQUES-DIVERS");

            log.info("État index — AUTO:{} | SCOLAIRE:{} | HOME:{} | HEALTH:{} | OTHER:{}",
                    autoIndexed     ? "✅" : "❌",
                    scolaireIndexed ? "✅" : "❌",
                    homeIndexed     ? "✅" : "❌",
                    healthIndexed   ? "✅" : "❌",
                    otherIndexed    ? "✅" : "❌");

            // Tous indexés → rien à faire
            if (autoIndexed && scolaireIndexed && homeIndexed
                    && healthIndexed && otherIndexed) {
                log.info("Les 5 contrats sont déjà indexés — skipping ✅");
                return;
            }

            // ── Indexation sélective ────────────────────────────────
            int total = 0;

            if (!autoIndexed) {
                log.info("Contrat AUTO manquant → indexation...");
                total += indexingService.indexContract(
                        "contracts/521_AFFAIRES_ET_PROMENADES.pdf",
                        "AUTO",
                        "521-AFFAIRES-PROMENADES"
                );
                log.info("Contrat AUTO indexé ✅");
            }

            if (!scolaireIndexed) {
                log.info("Contrat SCOLAIRE manquant → indexation...");
                total += indexingService.indexContract(
                        "contracts/171_-_Multirisques_Etablissement_Scolaire.pdf",
                        "SCOLAIRE",
                        "171-MULTIRISQUES-SCOLAIRE"
                );
                log.info("Contrat SCOLAIRE indexé ✅");
            }

            if (!homeIndexed) {
                log.info("Contrat HOME manquant → indexation...");
                total += indexingService.indexContract(
                        "contracts/HOME_MULTIRISQUES_HABITATION.pdf",
                        "HOME",
                        "432-MULTIRISQUES-HABITATION"
                );
                log.info("Contrat HOME indexé ✅");
            }

            if (!healthIndexed) {
                log.info("Contrat HEALTH manquant → indexation...");
                total += indexingService.indexContract(
                        "contracts/HEALTH_INDIVIDUELLE_ACCIDENTS_SANTE.pdf",
                        "HEALTH",
                        "311-INDIVIDUELLE-ACCIDENTS-SANTE"
                );
                log.info("Contrat HEALTH indexé ✅");
            }

            if (!otherIndexed) {
                log.info("Contrat OTHER manquant → indexation...");
                total += indexingService.indexContract(
                        "contracts/OTHER_MULTIRISQUES_DIVERS.pdf",
                        "OTHER",
                        "621-MULTIRISQUES-DIVERS"
                );
                log.info("Contrat OTHER indexé ✅");
            }

            log.info("═══════════════════════════════════════════════");
            log.info("Indexation terminée : {} chunks ajoutés ✅", total);
            log.info("═══════════════════════════════════════════════");

        } catch (Exception e) {
            log.error("Erreur indexation au démarrage : {}", e.getMessage());
            log.error("→ Utilisez POST /api/contract-rag/index pour réindexer");
        }
    }

    // ════════════════════════════════════════════════════════════════
    // VÉRIFICATION D'INDEXATION — LangChain4j
    // Vérifie si un contrat est déjà indexé dans pgvector
    // via filtre manuel sur la métadonnée contractRef
    // ════════════════════════════════════════════════════════════════
    private boolean isContractIndexed(String contractRef) {
        try {
            // ✅ Vectoriser la query via Ollama (LangChain4j)
            Embedding queryEmbedding = embeddingModel
                    .embed(contractRef).content();

            // ✅ Chercher 1 seul chunk dans pgvector
            List<EmbeddingMatch<TextSegment>> matches =
                    embeddingStore.findRelevant(queryEmbedding, 1, 0.0);

            // ✅ Filtre manuel par contractRef dans métadonnées
            boolean found = matches.stream()
                    .anyMatch(match -> contractRef.equals(
                            match.embedded().metadata().getString("contractRef")
                    ));

            return found;

        } catch (Exception e) {
            log.warn("Impossible de vérifier '{}' : {}", contractRef, e.getMessage());
            return false;
        }
    }
}