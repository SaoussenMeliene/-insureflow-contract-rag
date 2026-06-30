package com.insureflow.contractragservice;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.cloud.client.discovery.EnableDiscoveryClient;

@EnableDiscoveryClient
@SpringBootApplication
public class ContractRagServiceApplication {

    public static void main(String[] args) {
        SpringApplication.run(ContractRagServiceApplication.class, args);
    }

}
