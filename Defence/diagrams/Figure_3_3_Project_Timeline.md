# Chapter 3: Design and Methodology — Figure 3.3

**Section:** `3.3 Project Plan` (Page [__])  
**Caption:** Sixteen-Week PanOrgan Execution Roadmap and Milestone Schedule

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontFamily': 'Inter, Arial, sans-serif', 'fontSize': '14px', 'lineColor': '#475569'}}}%%
flowchart LR
    classDef p1 fill:#EFF6FF,stroke:#2563EB,stroke-width:2px,color:#1E3A8A,rx:10,ry:10
    classDef p2 fill:#ECFDF5,stroke:#059669,stroke-width:2px,color:#065F46,rx:10,ry:10
    classDef p3 fill:#F5F3FF,stroke:#7C3AED,stroke-width:2px,color:#4C1D95,rx:10,ry:10
    classDef p4 fill:#FEF3C7,stroke:#D97706,stroke-width:2px,color:#78350F,rx:10,ry:10
    classDef p5 fill:#FFF7ED,stroke:#EA580C,stroke-width:2px,color:#9A3412,rx:10,ry:10
    classDef p6 fill:#FFF1F2,stroke:#E11D48,stroke-width:2px,color:#881337,rx:10,ry:10

    subgraph StageA["Foundation (Weeks 1-6)"]
        P1["Phase 1 (W1-W3): Literature & Gap Analysis"]:::p1
        P2["Phase 2 (W4-W6): 6-Cohort Zero-Leakage Data"]:::p2
        P1 --> P2
    end

    subgraph StageB["Modeling & Training (Weeks 7-12)"]
        P3["Phase 3 (W7-W9): Stem, Prompt & MoE Design"]:::p3
        P4["Phase 4 (W10-W12): SSL & MixUp Fine-Tuning"]:::p4
        P2 --> P3 --> P4
    end

    subgraph StageC["Verification & Thesis (Weeks 13-16)"]
        P5["Phase 5 (W13-W14): MC2 & MNAR Stress Tests"]:::p5
        P6["Phase 6 (W15-W16): Report & Defense Slides"]:::p6
        P4 --> P5 --> P6
    end
```
