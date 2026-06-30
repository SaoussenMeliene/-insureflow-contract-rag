package com.insureflow.contractragservice.dto;
import lombok.Builder;
import lombok.Data;

import java.util.List;

@Data
@Builder
public class ValidationResponse {

    private String claimId;
    private String policyNumber;
    private String decision;        // COVERED / NOT_COVERED / PARTIAL
    private double confidence;      // 0.0 à 1.0
    private String reasoning;       // explication de la décision
    private List<String> articlesUsed;  // ex: ["Article 3", "Article 11"]
    private int chunksRetrieved;    // nombre de chunks trouvés
    private long processingTimeMs;  // temps de traitement
    private String agentName;       // "ContractRAGAgent"

}
