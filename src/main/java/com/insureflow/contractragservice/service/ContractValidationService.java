package com.insureflow.contractragservice.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.insureflow.contractragservice.dto.ValidationRequest;
import com.insureflow.contractragservice.dto.ValidationResponse;

// ✅ LangChain4j imports
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.chat.ChatLanguageModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.input.Prompt;
import dev.langchain4j.model.input.PromptTemplate;
import dev.langchain4j.model.openai.OpenAiChatModel;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.EmbeddingStoreIngestor;
import dev.langchain4j.store.embedding.filter.MetadataFilterBuilder;

import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

import jakarta.annotation.PostConstruct;
import java.util.*;
import java.util.stream.Collectors;

@Service
@Slf4j
public class ContractValidationService {

    // ✅ LangChain4j — injectés depuis RagConfig
    private final EmbeddingModel               embeddingModel;
    private final EmbeddingStore<TextSegment>  embeddingStore;
    private final ObjectMapper                 objectMapper;

    // ✅ LangChain4j ChatLanguageModel (Groq)
    private ChatLanguageModel chatModel;

    @Value("${groq.api-key}")  private String groqApiKey;
    @Value("${groq.model}")    private String groqModel;
    @Value("${groq.base-url}") private String groqBaseUrl;

    // ✅ Constructeur LangChain4j
    public ContractValidationService(
            EmbeddingModel embeddingModel,
            EmbeddingStore<TextSegment> embeddingStore,
            ObjectMapper objectMapper) {
        this.embeddingModel = embeddingModel;
        this.embeddingStore = embeddingStore;
        this.objectMapper   = objectMapper;
    }

    // ✅ Initialisation Groq via LangChain4j après injection @Value
    @PostConstruct
    public void initChatModel() {
        this.chatModel = OpenAiChatModel.builder()
                .baseUrl(groqBaseUrl)
                .apiKey(groqApiKey)
                .modelName(groqModel)
                .temperature(0.1)
                .maxTokens(500)
                .build();
        log.info("✅ ContractRAG ChatModel LangChain4j initialisé — modèle={}", groqModel);
    }

    // ════════════════════════════════════════════════════════════
    // POINT D'ENTRÉE PRINCIPAL — Pipeline RAG LangChain4j
    // 1. Résoudre le type de contrat
    // 2. Construire la query
    // 3. Vectoriser la query via Ollama (LangChain4j)
    // 4. Recherche sémantique pgvector (LangChain4j)
    // 5. Appel LLM Groq (LangChain4j)
    // 6. Appliquer les règles métier BNA
    // 7. Retourner la décision finale
    // ════════════════════════════════════════════════════════════
    public ValidationResponse validate(ValidationRequest request) {
        long startTime = System.currentTimeMillis();
        try {

            // ── ÉTAPE 1 : Résoudre le type de contrat ─────────────
            String contractType = resolveContractType(request.getClaimType());
            log.info("Validation — claimId={} claimType={} → contractType={}",
                    request.getClaimId(), request.getClaimType(), contractType);

            // ── ÉTAPE 2 : Construire la query de recherche ─────────
            String query = String.format(
                    "Contrat %s type %s : couverture pour %s survenu à %s",
                    request.getPolicyNumber(),
                    request.getClaimType(),
                    request.getDescription(),
                    request.getIncidentLocation()
            );
            log.info("Query RAG : {}", query);

            // ── ÉTAPE 3 : Vectoriser la query via Ollama (LangChain4j) ──
            // LangChain4j appelle Ollama automatiquement
            Embedding queryEmbedding = embeddingModel.embed(query).content();
            log.info("✅ Query vectorisée — {} dimensions", queryEmbedding.vector().length);

            // ── ÉTAPE 4 : Recherche sémantique pgvector (LangChain4j) ──
            // topK=8, minScore=0.4, filtre strict par contractType
            List<EmbeddingMatch<TextSegment>> matches = embeddingStore.findRelevant(
                    queryEmbedding,
                    8,    // topK
                    0.4   // minScore (similarité cosinus)
            );

            // ✅ Filtre manuel par contractType (métadonnée)
            List<EmbeddingMatch<TextSegment>> filteredMatches = matches.stream()
                    .filter(match -> {
                        String ct = match.embedded().metadata().getString("contractType");
                        return contractType.equals(ct);
                    })
                    .collect(Collectors.toList());

            log.info("{} chunks trouvés dans contrat {}", filteredMatches.size(), contractType);

            // ── ÉTAPE 5 : Aucun chunk → PARTIAL immédiat ──────────
            if (filteredMatches.isEmpty()) {
                log.warn("Aucun chunk pertinent — claimId={}", request.getClaimId());
                return buildResponse(request,
                        "PARTIAL", 0.3,
                        "Aucun article pertinent trouvé dans le contrat "
                                + contractType + ". Intervention humaine requise.",
                        List.of(), 0, startTime);
            }

            // ── ÉTAPE 6 : Construire le contexte pour Groq ─────────
            // Concatène le contenu des chunks trouvés
            String context = filteredMatches.stream()
                    .map(match -> match.embedded().text())
                    .collect(Collectors.joining("\n\n"));

            // ── ÉTAPE 7 : Appel LLM Groq via LangChain4j ──────────
            log.info("Appel Groq LangChain4j — modèle={}", groqModel);
            String llmResponse = callGroqLangChain4j(request, context, contractType);
            log.info("Réponse Groq reçue");

            // ── ÉTAPE 8 : Parser la réponse JSON ───────────────────
            ValidationResponse response = parseResponse(
                    llmResponse, request, filteredMatches.size(), startTime
            );

            // ── ÉTAPE 9 : Appliquer les règles métier BNA ──────────
            ValidationResponse regleResponse = appliquerReglesMetier(
                    request, response, contractType, startTime
            );
            if (regleResponse != null) {
                log.info("Règle métier appliquée — décision forcée : {}",
                        regleResponse.getDecision());
                return regleResponse;
            }

            // ── ÉTAPE 10 : Confidence faible → PARTIAL ─────────────
            if (response.getConfidence() < 0.75) {
                log.info("Confidence faible ({}) → PARTIAL — claimId={}",
                        response.getConfidence(), request.getClaimId());
                return buildResponse(request,
                        "PARTIAL",
                        response.getConfidence(),
                        response.getReasoning(),
                        response.getArticlesUsed(),
                        response.getChunksRetrieved(), startTime);
            }

            // ── ÉTAPE 11 : Retourner la décision finale ─────────────
            log.info("Décision finale : {} (confidence={}) — claimId={}",
                    response.getDecision(), response.getConfidence(), request.getClaimId());
            return response;

        } catch (Exception e) {
            log.error("Erreur validation claimId={} : {}", request.getClaimId(), e.getMessage());
            return buildResponse(request,
                    "PARTIAL", 0.2,
                    "Erreur technique : " + e.getMessage(),
                    List.of(), 0, startTime);
        }
    }

    // ════════════════════════════════════════════════════════════
    // APPEL GROQ VIA LANGCHAIN4J
    // Remplace l'ancien callGroq() avec RestTemplate
    // ════════════════════════════════════════════════════════════
    private String callGroqLangChain4j(ValidationRequest request,
                                       String context,
                                       String contractType) {

        String expertDomain = switch (contractType) {
            case "AUTO"     -> "assurance automobile Tous Risques (521 Affaires et Promenades)";
            case "SCOLAIRE" -> "assurance multirisques établissement scolaire (171 Madrassati)";
            case "HOME"     -> "assurance multirisques habitation (432 Multirisques Habitation)";
            case "HEALTH"   -> "assurance individuelle accidents et santé (311 Individuelle)";
            case "OTHER"    -> "assurance multirisques divers (621 Multirisques Divers)";
            default         -> "assurance BNA";
        };

        // ✅ Construction du prompt complet (system + user)
        String fullPrompt = String.format("""
            Tu es un agent expert en %s chez BNA Assurances Tunisie.
            Analyse le sinistre décrit et réponds UNIQUEMENT en JSON valide.
            Base ta décision EXCLUSIVEMENT sur les articles du contrat fournis.
            Ne jamais inventer des articles ou des garanties non mentionnés.

            RÈGLES DE CONFIANCE OBLIGATOIRES :
            - confidence = 1.0  : article explicite et clair dans le contrat
            - confidence = 0.85 : article trouvé mais interprétation nécessaire
            - confidence = 0.60 : cas partiellement couvert ou ambigu
            - confidence = 0.30 : aucun article pertinent trouvé

            RÈGLES DE DÉCISION :
            - COVERED     : sinistre clairement couvert par le contrat
            - NOT_COVERED : sinistre clairement exclu par le contrat
            - PARTIAL     : couverture partielle, ambiguë ou investigation requise

            Format JSON STRICT (aucun texte avant ou après) :
            {
              "decision": "COVERED" | "NOT_COVERED" | "PARTIAL",
              "confidence": 0.0,
              "reasoning": "explication courte en français",
              "articlesUsed": ["Garantie X", "Article Y"]
            }

            EXTRAITS DU CONTRAT %s (BNA Assurances) :
            ─────────────────────────────────────────
            %s
            ─────────────────────────────────────────

            SINISTRE À ANALYSER :
            - Identifiant  : %s
            - Type         : %s
            - Description  : %s
            - Lieu         : %s
            - Numéro police: %s

            Réponds uniquement en JSON :
            """,
                expertDomain,
                contractType,
                context,
                request.getClaimId(),
                request.getClaimType(),
                request.getDescription(),
                request.getIncidentLocation(),
                request.getPolicyNumber()
        );

        // ✅ Appel LangChain4j — 1 seule ligne !
        String response = chatModel.generate(fullPrompt);
        log.debug("Réponse LLM brute LangChain4j : {}", response);
        return response;
    }

    // ════════════════════════════════════════════════════════════
    // RÈGLES MÉTIER BNA — inchangées
    // ════════════════════════════════════════════════════════════
    private ValidationResponse appliquerReglesMetier(
            ValidationRequest request,
            ValidationResponse response,
            String contractType,
            long startTime) {

        String desc = request.getDescription().toLowerCase();

        // ── RÈGLE COMMUNE 1 : COVID / Pandémie ────────────────
        if (desc.contains("covid") || desc.contains("pandémie")
                || desc.contains("épidémie") || desc.contains("virus")
                || desc.contains("confinement") || desc.contains("quarantaine")) {
            log.info("Règle COVID/Pandémie — claimId={}", request.getClaimId());
            return buildResponse(request, "NOT_COVERED", 1.0,
                    "Exclu : toute perte liée à une maladie infectieuse, virus, pandémie " +
                            "ou épidémie est explicitement exclue (Clause Exclusions Pandémies — COVID-19).",
                    List.of("Exclusion Pandémies — COVID-19"),
                    response.getChunksRetrieved(), startTime);
        }

        // ── RÈGLE COMMUNE 2 : Terrorisme / Émeutes ────────────
        if (desc.contains("terrorisme") || desc.contains("émeute")
                || desc.contains("rébellion") || desc.contains("insurrection")
                || desc.contains("sabotage")) {
            log.info("Règle Terrorisme/Émeutes — claimId={}", request.getClaimId());
            return buildResponse(request, "NOT_COVERED", 1.0,
                    "Exclu : les dommages causés par des actes de terrorisme, rébellion, " +
                            "insurrection ou émeutes sont explicitement exclus (Exclusions RC — contrat 171).",
                    List.of("Exclusions RC — Terrorisme et actes de sabotage"),
                    response.getChunksRetrieved(), startTime);
        }

        // ── RÈGLES AUTO ────────────────────────────────────────
        if ("AUTO".equals(contractType)) {
            if (desc.contains("transport") && (desc.contains("marchandise")
                    || desc.contains("voyageur") || desc.contains("payant")
                    || desc.contains("onéreux") || desc.contains("livraison"))) {
                return buildResponse(request, "NOT_COVERED", 0.95,
                        "Exclu : transport onéreux non couvert (Clause Usage — contrat 521).",
                        List.of("Clause Usage Promenade et Affaires"),
                        response.getChunksRetrieved(), startTime);
            }
        }

        // ── RÈGLES HOME ────────────────────────────────────────
        if ("HOME".equals(contractType)) {
            if (desc.contains("vol") && !desc.contains("effraction")) {
                return buildResponse(request, "NOT_COVERED", 0.90,
                        "Exclu : vol sans effraction non couvert (Article 3 — contrat 432).",
                        List.of("Article 3 — Vol et Cambriolage"),
                        response.getChunksRetrieved(), startTime);
            }
            if (desc.contains("cyber") || desc.contains("piratage") || desc.contains("ransomware")) {
                return buildResponse(request, "NOT_COVERED", 1.0,
                        "Exclu : risques cybernétiques exclus du contrat 432.",
                        List.of("Exclusions communes — Risques cybernétiques"),
                        response.getChunksRetrieved(), startTime);
            }
        }

        // ── RÈGLES HEALTH ──────────────────────────────────────
        if ("HEALTH".equals(contractType)) {
            if (desc.contains("préexistant") || desc.contains("chronique") || desc.contains("antérieur")) {
                return buildResponse(request, "PARTIAL", 0.60,
                        "Couverture incertaine : maladie préexistante (Article 3 — Exclusions Santé).",
                        List.of("Article 3 — Exclusions Sante"),
                        response.getChunksRetrieved(), startTime);
            }
            if (desc.contains("esthétique") || desc.contains("cosmétique")) {
                return buildResponse(request, "NOT_COVERED", 1.0,
                        "Exclu : chirurgie esthétique non couverte (Article 3).",
                        List.of("Article 3 — Exclusions chirurgie esthétique"),
                        response.getChunksRetrieved(), startTime);
            }
            if (desc.contains("suicide") || desc.contains("automutilation")) {
                return buildResponse(request, "NOT_COVERED", 1.0,
                        "Exclu : suicide explicitement exclu (Article 1).",
                        List.of("Article 1 — Exclusions Individuelle Accident"),
                        response.getChunksRetrieved(), startTime);
            }
        }

        // ── RÈGLES OTHER ───────────────────────────────────────
        if ("OTHER".equals(contractType)) {
            if (desc.contains("vol") && !desc.contains("effraction") && !desc.contains("main armée")) {
                return buildResponse(request, "NOT_COVERED", 0.90,
                        "Exclu : vol sans effraction non couvert (Article 1 — contrat 621).",
                        List.of("Article 1 — Vol et Cambriolage"),
                        response.getChunksRetrieved(), startTime);
            }
            if (desc.contains("employé") || desc.contains("personnel") || desc.contains("salarié")) {
                return buildResponse(request, "NOT_COVERED", 0.90,
                        "Exclu : vol par personnel exclu (Article 1).",
                        List.of("Article 1 — Exclusions Vol personnel"),
                        response.getChunksRetrieved(), startTime);
            }
            if (desc.contains("cyber") || desc.contains("piratage") || desc.contains("ransomware")) {
                return buildResponse(request, "NOT_COVERED", 1.0,
                        "Exclu : risques cybernétiques exclus du contrat 621.",
                        List.of("Exclusions communes — Risques cybernétiques"),
                        response.getChunksRetrieved(), startTime);
            }
        }

        // ── RÈGLES SCOLAIRE ────────────────────────────────────
        if ("SCOLAIRE".equals(contractType)) {
            if (desc.contains("vol") || desc.contains("effraction")
                    || desc.contains("cambriolage") || desc.contains("soustraction")) {
                return buildResponse(request, "NOT_COVERED", 0.95,
                        "Exclu : vol explicitement exclu (Exclusions RC — contrat 171).",
                        List.of("Exclusions RC — Vol avec/sans effraction"),
                        response.getChunksRetrieved(), startTime);
            }
            if (desc.contains("vacances") || desc.contains("domicile")
                    || desc.contains("week-end") || desc.contains("extrascolaire")) {
                return buildResponse(request, "NOT_COVERED", 0.95,
                        "Exclu : accident hors établissement non couvert (Article 3).",
                        List.of("Article 3 — Individuelle Accidents Corporels"),
                        response.getChunksRetrieved(), startTime);
            }
            if (desc.contains("18 ans") || desc.contains("majeur") || desc.contains("adulte")) {
                return buildResponse(request, "NOT_COVERED", 0.95,
                        "Exclu : élève > 18 ans exclu (Article 3).",
                        List.of("Article 3 — Exclusion à 18 ans"),
                        response.getChunksRetrieved(), startTime);
            }
            if (desc.contains("cyber") || desc.contains("informatique")
                    || desc.contains("piratage") || desc.contains("ransomware")) {
                return buildResponse(request, "NOT_COVERED", 1.0,
                        "Exclu : risques cybernétiques exclus (Exclusions RC — contrat 171).",
                        List.of("Exclusions RC — Risques cybernétiques"),
                        response.getChunksRetrieved(), startTime);
            }
            if (desc.contains("intoxication") || desc.contains("alimentaire")
                    || desc.contains("cantine")) {
                return buildResponse(request, "PARTIAL", 0.70,
                        "Potentiellement couvert : intoxication alimentaire RC Exploitation jusqu'à 5 000,000 DT.",
                        List.of("Article 2 — RC Exploitation", "Intoxication Alimentaire — 5 000,000 DT"),
                        response.getChunksRetrieved(), startTime);
            }
        }

        log.info("Aucune règle métier applicable — décision Groq conservée");
        return null;
    }

    // ════════════════════════════════════════════════════════════
    // RÉSOLUTION DU TYPE DE CONTRAT
    // ════════════════════════════════════════════════════════════
    private String resolveContractType(String claimType) {
        if (claimType == null) return "AUTO";
        return switch (claimType.toUpperCase()) {
            case "AUTO"     -> "AUTO";
            case "SCOLAIRE" -> "SCOLAIRE";
            case "HOME"     -> "HOME";
            case "HEALTH"   -> "HEALTH";
            case "OTHER"    -> "OTHER";
            default         -> "AUTO";
        };
    }

    // ════════════════════════════════════════════════════════════
    // PARSER LA RÉPONSE JSON — inchangé
    // ════════════════════════════════════════════════════════════
    private ValidationResponse parseResponse(
            String llmResponse,
            ValidationRequest request,
            int chunksRetrieved,
            long startTime) {
        try {
            String clean = llmResponse
                    .replaceAll("(?s)```json\\s*", "")
                    .replaceAll("(?s)```\\s*", "")
                    .trim();

            // Extraire JSON si entouré de texte
            int start = clean.indexOf('{');
            int end   = clean.lastIndexOf('}');
            if (start != -1 && end != -1 && end > start) {
                clean = clean.substring(start, end + 1);
            }

            Map<String, Object> parsed = objectMapper.readValue(clean, Map.class);
            String       decision   = (String)       parsed.get("decision");
            double       confidence = ((Number)       parsed.get("confidence")).doubleValue();
            String       reasoning  = (String)       parsed.get("reasoning");
            List<String> articles   = (List<String>) parsed.get("articlesUsed");

            log.info("Réponse parsée — decision={} confidence={}", decision, confidence);
            return buildResponse(request, decision, confidence, reasoning,
                    articles, chunksRetrieved, startTime);

        } catch (Exception e) {
            log.error("Erreur parsing JSON LLM : {}", e.getMessage());
            return buildResponse(request,
                    "PARTIAL", 0.4,
                    "Réponse LLM non parseable. Intervention humaine requise.",
                    List.of(), chunksRetrieved, startTime);
        }
    }

    // ════════════════════════════════════════════════════════════
    // BUILDER CENTRALISÉ — inchangé
    // ════════════════════════════════════════════════════════════
    private ValidationResponse buildResponse(
            ValidationRequest request,
            String decision,
            double confidence,
            String reasoning,
            List<String> articlesUsed,
            int chunksRetrieved,
            long startTime) {

        return ValidationResponse.builder()
                .claimId(request.getClaimId())
                .policyNumber(request.getPolicyNumber())
                .decision(decision)
                .confidence(confidence)
                .reasoning(reasoning)
                .articlesUsed(articlesUsed != null ? articlesUsed : List.of())
                .chunksRetrieved(chunksRetrieved)
                .processingTimeMs(System.currentTimeMillis() - startTime)
                .agentName("ContractRAGAgent")
                .build();
    }
}