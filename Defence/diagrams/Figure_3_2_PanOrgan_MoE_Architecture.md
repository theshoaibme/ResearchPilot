# Chapter 3: Design and Methodology — Figure 3.2

**Section:** `3.2.3 PanOrgan Neural Architecture` (Page [__])  
**Caption:** Unified PanOrgan Multimodal `MoE` Architecture with Prompt Conditioning and `MC2` Abstention

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontFamily': 'Inter, Arial, sans-serif', 'fontSize': '14px', 'lineColor': '#334155'}}}%%
flowchart LR
    classDef inputNode fill:#EFF6FF,stroke:#2563EB,stroke-width:2px,color:#1E3A8A,rx:10,ry:10
    classDef promptNode fill:#F0FDF4,stroke:#16A34A,stroke-width:2px,color:#14532D,rx:10,ry:10
    classDef coreNode fill:#F5F3FF,stroke:#7C3AED,stroke-width:2px,color:#4C1D95,rx:10,ry:10
    classDef moeNode fill:#FEF3C7,stroke:#D97706,stroke-width:2px,color:#78350F,rx:10,ry:10
    classDef headNode fill:#FFF1F2,stroke:#E11D48,stroke-width:2px,color:#881337,rx:10,ry:10

    subgraph Inputs["Multimodal Inputs"]
        I["Scan Tensor (2D CXR/US | 2.5D MRI/CT) + 10-D Metadata"]:::inputNode
        P["Clinical Task Prompt (Organ, Modality, Target)"]:::promptNode
    end

    subgraph Encoder["Shared Harmonized Backbone"]
        S["OmniModalityStem (256x256 Spatial Alignment)"]:::inputNode
        T["OntologyPromptEncoder (512-D Conditioning)"]:::promptNode
        B["ConvNeXt-Small + LoRA (rank=8, alpha=16, embed=384)"]:::coreNode
        I --> S --> B
        P --> T --> B
    end

    subgraph Routing["Sparse Mixture-of-Experts"]
        M["MoE Router (4 Experts, Top-2 Gating, aux=0.02)"]:::moeNode
        B --> M
    end

    subgraph Outputs["Dual Task Heads & Uncertainty"]
        H1["Segmentation Decoder (DiceFocalBoundaryLoss)"]:::headNode
        H2["Classification Head (Weighted CE / BCE + MixUp)"]:::headNode
        C["TemperatureScaler + MC2 Abstention (alpha=0.10)"]:::headNode
        M --> H1
        M --> H2 --> C
    end
```
