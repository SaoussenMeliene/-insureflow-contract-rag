package com.insureflow.contractragservice.controller;

import com.insureflow.contractragservice.dto.ValidationRequest;
import com.insureflow.contractragservice.dto.ValidationResponse;
import com.insureflow.contractragservice.service.ContractIndexingService;
import com.insureflow.contractragservice.service.ContractValidationService;

// ✅ LangChain4j imports — remplace Spring AI VectorStore
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingStore;

import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/api/contract-rag")
@RequiredArgsConstructor
@Slf4j
public class ContractRagController {

    private final ContractValidationService   validationService;
    private final ContractIndexingService     indexingService;

    // ✅ LangChain4j — remplace Spring AI VectorStore
    private final EmbeddingStore<TextSegment> embeddingStore;
    private final EmbeddingModel              embeddingModel;

    // ════════════════════════════════════════════════════════════════
    // POST /api/contract-rag/validate
    // ════════════════════════════════════════════════════════════════
    @PostMapping("/validate")
    public ResponseEntity<ValidationResponse> validate(
            @RequestBody ValidationRequest request) {

        log.info("POST /validate — claimType={} police={}",
                request.getClaimType(), request.getPolicyNumber());

        ValidationResponse response = validationService.validate(request);
        return ResponseEntity.ok(response);
    }

    // ════════════════════════════════════════════════════════════════
    // POST /api/contract-rag/index
    // Réindexation complète des 5 contrats BNA
    // ════════════════════════════════════════════════════════════════
    @PostMapping("/index")
    public ResponseEntity<Map<String, Object>> index() {
        log.info("POST /index — Réindexation manuelle complète déclenchée");
        try {
            // ✅ Vider pgvector via LangChain4j
            deleteAllChunks();

            int chunks = indexingService.indexAllContracts();
            log.info("Réindexation terminée : {} chunks créés", chunks);

            return ResponseEntity.ok(Map.of(
                    "chunksIndexed",    chunks,
                    "contractsIndexed", 5,
                    "contracts", List.of(
                            "521_AFFAIRES_ET_PROMENADES",
                            "171_MULTIRISQUES_SCOLAIRE",
                            "432_MULTIRISQUES_HABITATION",
                            "311_INDIVIDUELLE_ACCIDENTS_SANTE",
                            "621_MULTIRISQUES_DIVERS"
                    ),
                    "status", "SUCCESS"
            ));

        } catch (Exception e) {
            log.error("Erreur réindexation complète : {}", e.getMessage());
            return ResponseEntity.internalServerError().body(Map.of(
                    "status", "FAILED",
                    "error",  e.getMessage()
            ));
        }
    }

    // ════════════════════════════════════════════════════════════════
    // POST /api/contract-rag/index/{contractRef}
    // Réindexation ciblée d'un seul contrat
    // ════════════════════════════════════════════════════════════════
    @PostMapping("/index/{contractRef}")
    public ResponseEntity<Map<String, Object>> indexOne(
            @PathVariable String contractRef) {

        log.info("POST /index/{} — Réindexation ciblée", contractRef);
        try {
            // ✅ Supprimer uniquement les chunks de CE contrat
            deleteChunksByRef(contractRef);

            int chunks = switch (contractRef) {
                case "521-AFFAIRES-PROMENADES" ->
                        indexingService.indexContract(
                                "contracts/521_AFFAIRES_ET_PROMENADES.pdf",
                                "AUTO", contractRef);
                case "171-MULTIRISQUES-SCOLAIRE" ->
                        indexingService.indexContract(
                                "contracts/171_-_Multirisques_Etablissement_Scolaire.pdf",
                                "SCOLAIRE", contractRef);
                case "432-MULTIRISQUES-HABITATION" ->
                        indexingService.indexContract(
                                "contracts/HOME_MULTIRISQUES_HABITATION.pdf",
                                "HOME", contractRef);
                case "311-INDIVIDUELLE-ACCIDENTS-SANTE" ->
                        indexingService.indexContract(
                                "contracts/HEALTH_INDIVIDUELLE_ACCIDENTS_SANTE.pdf",
                                "HEALTH", contractRef);
                case "621-MULTIRISQUES-DIVERS" ->
                        indexingService.indexContract(
                                "contracts/OTHER_MULTIRISQUES_DIVERS.pdf",
                                "OTHER", contractRef);
                default -> throw new IllegalArgumentException(
                        "Contrat inconnu : " + contractRef);
            };

            log.info("Contrat {} réindexé : {} chunks créés", contractRef, chunks);
            return ResponseEntity.ok(Map.of(
                    "contractRef",   contractRef,
                    "chunksIndexed", chunks,
                    "status",        "SUCCESS"
            ));

        } catch (IllegalArgumentException e) {
            log.warn("Référence contrat invalide : {}", contractRef);
            return ResponseEntity.badRequest().body(Map.of(
                    "status", "FAILED",
                    "error",  e.getMessage()
            ));
        } catch (Exception e) {
            log.error("Erreur réindexation {} : {}", contractRef, e.getMessage());
            return ResponseEntity.internalServerError().body(Map.of(
                    "status", "FAILED",
                    "error",  e.getMessage()
            ));
        }
    }

    // ════════════════════════════════════════════════════════════════
    // GET /api/contract-rag/health
    // ════════════════════════════════════════════════════════════════
    @GetMapping("/health")
    public ResponseEntity<Map<String, Object>> health() {
        int chunksCount = 0;
        try {
            // ✅ LangChain4j — vectorise la query puis compte les résultats
            Embedding queryEmbedding = embeddingModel
                    .embed("assurance BNA contrat").content();

            List<EmbeddingMatch<TextSegment>> matches =
                    embeddingStore.findRelevant(queryEmbedding, 1000, 0.0);

            chunksCount = matches.size();
            log.info("Health check — {} chunks dans pgvector", chunksCount);

        } catch (Exception ignored) {
            log.warn("pgvector indisponible lors du health check");
        }

        return ResponseEntity.ok(Map.of(
                "status",      "UP",
                "service",     "contract-rag-service",
                "port",        "8083",
                "chunksCount", chunksCount
        ));
    }

    // ════════════════════════════════════════════════════════════════
    // MÉTHODE PRIVÉE — Supprimer TOUS les chunks (LangChain4j)
    // ════════════════════════════════════════════════════════════════
    private void deleteAllChunks() {
        try {
            // ✅ LangChain4j — vectorise puis récupère tous les chunks
            Embedding queryEmbedding = embeddingModel
                    .embed("assurance BNA contrat").content();

            int deleted  = 0;
            int pageSize = 200;
            List<EmbeddingMatch<TextSegment>> batch;

            do {
                batch = embeddingStore.findRelevant(
                        queryEmbedding, pageSize, 0.0
                );

                if (!batch.isEmpty()) {
                    List<String> ids = batch.stream()
                            .map(EmbeddingMatch::embeddingId)
                            .toList();
                    embeddingStore.removeAll(ids);
                    deleted += ids.size();
                    log.info("{} chunks supprimés...", deleted);
                }

            } while (batch.size() == pageSize);

            log.info("Suppression complète : {} chunks supprimés", deleted);

        } catch (Exception e) {
            log.error("Erreur deleteAllChunks : {}", e.getMessage());
            throw new RuntimeException("Erreur suppression chunks : " + e.getMessage());
        }
    }

    // ════════════════════════════════════════════════════════════════
    // MÉTHODE PRIVÉE — Supprimer chunks d'UN contrat (LangChain4j)
    // ════════════════════════════════════════════════════════════════
    private void deleteChunksByRef(String contractRef) {
        try {
            // ✅ LangChain4j — vectorise la ref puis filtre par métadonnée
            Embedding queryEmbedding = embeddingModel
                    .embed(contractRef).content();

            List<EmbeddingMatch<TextSegment>> matches =
                    embeddingStore.findRelevant(queryEmbedding, 1000, 0.0);

            // ✅ Filtre manuel par contractRef dans les métadonnées
            List<String> ids = matches.stream()
                    .filter(match -> contractRef.equals(
                            match.embedded().metadata().getString("contractRef")
                    ))
                    .map(EmbeddingMatch::embeddingId)
                    .toList();

            if (!ids.isEmpty()) {
                embeddingStore.removeAll(ids);
                log.info("{} chunks supprimés pour {}", ids.size(), contractRef);
            } else {
                log.info("Aucun chunk trouvé pour {}", contractRef);
            }

        } catch (Exception e) {
            log.error("Erreur deleteChunksByRef {} : {}", contractRef, e.getMessage());
            throw new RuntimeException("Erreur suppression : " + e.getMessage());
        }
    }

    // ════════════════════════════════════════════════════════════════
    // GET /api/contract-rag/contracts/{policyNumber}
    // Retourne les infos d'un contrat BNA par numéro de police
    // ════════════════════════════════════════════════════════════════
    @GetMapping("/contracts/{policyNumber}")
    public ResponseEntity<Map<String, Object>> getContract(
            @PathVariable String policyNumber) {

        Map<String, Object> contract = new HashMap<>();

        switch (policyNumber) {

            case "202650000000037" -> {
                contract.put("policyNumber",   "202650000000037");
                contract.put("contractType",   "AUTO");
                contract.put("productName",    "521 Affaires et Promenades");
                contract.put("status",         "ACTIF");
                contract.put("startDate",      "19/03/2026");
                contract.put("endDate",        "19/03/2027");
                contract.put("annualPremium",  2026.933);
                contract.put("franchise",      "5%");
                contract.put("plafond",        56516.856);
                contract.put("sinistresCount", 0);
                contract.put("garanties", List.of(
                        "Responsabilité Civile Illimitée",
                        "Dommage collision (franchise 5%)",
                        "Vol : 56 516 DT",
                        "Incendie : 56 516 DT",
                        "Bris de glace (franchise 5%)",
                        "Assistance remorquage Premium",
                        "Voiture de remplacement 15 jours"
                ));
            }

            case "202610000000083" -> {
                contract.put("policyNumber",   "202610000000083");
                contract.put("contractType",   "SCOLAIRE");
                contract.put("productName",    "171 Multirisques Scolaire Madrassati");
                contract.put("status",         "ACTIF");
                contract.put("startDate",      "20/03/2026");
                contract.put("endDate",        "19/03/2027");
                contract.put("annualPremium",  333.400);
                contract.put("franchise",      "100 DT");
                contract.put("plafond",        100000.0);
                contract.put("sinistresCount", 0);
                contract.put("garanties", List.of(
                        "Incendie Bâtiment : 500 000 DT",
                        "RC Exploitation",
                        "RC Professionnelle",
                        "Individuelle Accident élèves",
                        "Frais médicaux : 300 DT"
                ));
            }

            case "202643200000001" -> {  // ← CORRIGÉ numéro exact
                contract.put("policyNumber",   "202643200000001");
                contract.put("contractType",   "HOME");
                contract.put("productName",    "432 Multirisques Habitation");
                contract.put("status",         "ACTIF");
                contract.put("startDate",      "01/01/2026");
                contract.put("endDate",        "31/12/2026");
                contract.put("annualPremium",  450.0);
                contract.put("franchise",      "100 DT");
                contract.put("plafond",        200000.0);
                contract.put("sinistresCount", 0);
                contract.put("garanties", List.of(
                        "Incendie et explosion",
                        "Vol et cambriolage",
                        "Dégâts des eaux",
                        "RC habitation"
                ));
            }

            case "202631100000001" -> {  // ← CORRIGÉ numéro exact
                contract.put("policyNumber",   "202631100000001");
                contract.put("contractType",   "HEALTH");
                contract.put("productName",    "311 Individuelle Accidents");
                contract.put("status",         "ACTIF");
                contract.put("startDate",      "01/01/2026");
                contract.put("endDate",        "31/12/2026");
                contract.put("annualPremium",  280.0);
                contract.put("franchise",      "50 DT");
                contract.put("plafond",        50000.0);
                contract.put("sinistresCount", 0);
                contract.put("garanties", List.of(
                        "Décès accidentel",
                        "Invalidité permanente",
                        "Frais médicaux",
                        "Hospitalisation"
                ));
            }

            case "202662100000001" -> {  // ← CORRIGÉ numéro exact
                contract.put("policyNumber",   "202662100000001");
                contract.put("contractType",   "OTHER");
                contract.put("productName",    "621 Multirisques Divers");
                contract.put("status",         "ACTIF");
                contract.put("startDate",      "01/01/2026");
                contract.put("endDate",        "31/12/2026");
                contract.put("annualPremium",  380.0);
                contract.put("franchise",      "200 DT");
                contract.put("plafond",        100000.0);
                contract.put("sinistresCount", 0);
                contract.put("garanties", List.of(
                        "RC exploitation",
                        "Vol et cambriolage",
                        "Bris de machine",
                        "Pertes d'exploitation"
                ));
            }

            default -> {
                return ResponseEntity.notFound().build();
            }
        }

        return ResponseEntity.ok(contract);
    }
}