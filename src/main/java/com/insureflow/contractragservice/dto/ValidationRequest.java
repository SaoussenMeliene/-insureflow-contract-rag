package com.insureflow.contractragservice.dto;

import lombok.Data;

@Data
public class ValidationRequest {
    private String claimId;
    private String policyNumber;
    private String claimType;
    private String description;
    private String incidentLocation;
}
