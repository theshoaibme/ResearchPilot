# Chapter 3: Design and Methodology — Figure 3.1

**Section:** `3.1.2 Proposed Methodology` (Page [__])  
**Caption:** End-to-End PanOrgan Research, Zero-Leakage Data Engineering, and Calibration Workflow

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontFamily': 'Inter, Arial, sans-serif', 'fontSize': '14px', 'primaryColor': '#0F4C81', 'primaryTextColor': '#FFFFFF', 'lineColor': '#475569'}}}%%
flowchart TD
    classDef dataNode fill:#EFF6FF,stroke:#1D4ED8,stroke-width:2px,color:#1E3A8A,rx:10,ry:10
    classDef auditNode fill:#ECFDF5,stroke:#059669,stroke-width:2px,color:#065F46,rx:10,ry:10
    classDef trainNode fill:#F5F3FF,stroke:#6D28D9,stroke-width:2px,color:#4C1D95,rx:10,ry:10
    classDef evalNode fill:#FFF7ED,stroke:#EA580C,stroke-width:2px,color:#9A3412,rx:10,ry:10

    subgraph S1["Phase 1: Zero-Leakage Multi-Cohort Ingestion"]
        A["Six Clinical Cohorts (10,994 Scans, 3,079 Patients)"]:::dataNode
        B["Strict Patient-ID Grouped Split (leakage_count = 0)"]:::auditNode
        C["Training Split: 1:1 Balancing (18,462 Rows)"]:::dataNode
        D["Untouched Val (1,716) & Held-Out Test (1,694)"]:::auditNode
        A --> B
        B --> C
        B --> D
    end

    subgraph S2["Phase 2: Cross-Modality Curriculum"]
        E["256x256 Harmonization (Slab 1: CXR/US | Slab 5: MRI/CT)"]:::trainNode
        F["Stage 1: Masked SSL Pretraining (prostatex_mri, 65% Mask)"]:::trainNode
        G["Stage 2: Joint Seg + Cls Fine-Tuning (MixUp alpha=0.2, p=0.25)"]:::trainNode
        C --> E --> F --> G
    end

    subgraph S3["Phase 3: Statistical Calibration & Stress Testing"]
        H["Post-Hoc Temperature Scaling & MC2 (alpha=0.10)"]:::evalNode
        I["Held-Out Eval (Dice, AUROC, HD95) & MNAR (0%, 20%, 40%)"]:::evalNode
        G --> H
        D --> H
        H --> I
    end
```

---

### Publication-Grade Inline SVG Preview (D3 / Vector Style)

<svg viewBox="0 0 920 420" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif; background: #F8FAFC; border-radius: 12px; border: 1px solid #CBD5E1;">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
    </marker>
    <filter id="shadow" x="-4%" y="-4%" width="108%" height="112%">
      <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0F172A" flood-opacity="0.08"/>
    </filter>
  </defs>

  <!-- Title -->
  <text x="460" y="32" text-anchor="middle" font-size="16" font-weight="700" fill="#0F172A">Figure 3.1: PanOrgan Zero-Leakage Multi-Cohort Research Workflow</text>

  <!-- Phase 1 Container -->
  <rect x="24" y="54" width="275" height="340" rx="12" fill="#EFF6FF" stroke="#93C5FD" stroke-width="1.5"/>
  <text x="161" y="78" text-anchor="middle" font-size="13" font-weight="700" fill="#1E3A8A">Phase 1: Data &amp; Split Audit</text>

  <rect x="44" y="96" width="235" height="58" rx="8" fill="#FFFFFF" stroke="#2563EB" stroke-width="2" filter="url(#shadow)"/>
  <text x="161" y="121" text-anchor="middle" font-size="12" font-weight="600" fill="#1E3A8A">Six Clinical Cohorts</text>
  <text x="161" y="139" text-anchor="middle" font-size="11" fill="#475569">10,994 Scans | 3,079 Patients</text>

  <rect x="44" y="180" width="235" height="58" rx="8" fill="#ECFDF5" stroke="#059669" stroke-width="2" filter="url(#shadow)"/>
  <text x="161" y="205" text-anchor="middle" font-size="12" font-weight="600" fill="#065F46">Patient-ID Grouped Split</text>
  <text x="161" y="223" text-anchor="middle" font-size="11" fill="#047857">Verified leakage_count = 0</text>

  <rect x="44" y="264" width="235" height="48" rx="8" fill="#FFFFFF" stroke="#2563EB" stroke-width="2" filter="url(#shadow)"/>
  <text x="161" y="293" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1E3A8A">Train 1:1 Balanced (18,462)</text>

  <rect x="44" y="328" width="235" height="48" rx="8" fill="#ECFDF5" stroke="#059669" stroke-width="2" filter="url(#shadow)"/>
  <text x="161" y="357" text-anchor="middle" font-size="11.5" font-weight="600" fill="#065F46">Untouched Val (1,716) &amp; Test (1,694)</text>

  <line x1="161" y1="154" x2="161" y2="177" stroke="#475569" stroke-width="1.8" marker-end="url(#arrow)"/>
  <line x1="161" y1="238" x2="161" y2="261" stroke="#475569" stroke-width="1.8" marker-end="url(#arrow)"/>
  <line x1="161" y1="312" x2="161" y2="325" stroke="#475569" stroke-width="1.8" marker-end="url(#arrow)"/>

  <!-- Phase 2 Container -->
  <rect x="322" y="54" width="275" height="340" rx="12" fill="#F5F3FF" stroke="#C4B5FD" stroke-width="1.5"/>
  <text x="459" y="78" text-anchor="middle" font-size="13" font-weight="700" fill="#4C1D95">Phase 2: Multimodal Curriculum</text>

  <rect x="342" y="96" width="235" height="64" rx="8" fill="#FFFFFF" stroke="#7C3AED" stroke-width="2" filter="url(#shadow)"/>
  <text x="459" y="123" text-anchor="middle" font-size="12" font-weight="600" fill="#4C1D95">256x256 Harmonization</text>
  <text x="459" y="142" text-anchor="middle" font-size="11" fill="#5B21B6">Slab 1 (CXR/US) | Slab 5 (MRI/CT)</text>

  <rect x="342" y="188" width="235" height="64" rx="8" fill="#FFFFFF" stroke="#7C3AED" stroke-width="2" filter="url(#shadow)"/>
  <text x="459" y="215" text-anchor="middle" font-size="12" font-weight="600" fill="#4C1D95">Stage 1: Masked SSL</text>
  <text x="459" y="234" text-anchor="middle" font-size="11" fill="#5B21B6">prostatex_mri (65% Mask Ratio)</text>

  <rect x="342" y="280" width="235" height="68" rx="8" fill="#FEF3C7" stroke="#D97706" stroke-width="2" filter="url(#shadow)"/>
  <text x="459" y="308" text-anchor="middle" font-size="12" font-weight="600" fill="#78350F">Stage 2: Joint Seg + Cls</text>
  <text x="459" y="327" text-anchor="middle" font-size="11" fill="#92400E">MoE + MixUp (alpha=0.2, p=0.25)</text>

  <line x1="459" y1="160" x2="459" y2="185" stroke="#475569" stroke-width="1.8" marker-end="url(#arrow)"/>
  <line x1="459" y1="252" x2="459" y2="277" stroke="#475569" stroke-width="1.8" marker-end="url(#arrow)"/>

  <!-- Phase 3 Container -->
  <rect x="620" y="54" width="275" height="340" rx="12" fill="#FFF7ED" stroke="#FDBA74" stroke-width="1.5"/>
  <text x="757" y="78" text-anchor="middle" font-size="13" font-weight="700" fill="#9A3412">Phase 3: Calibration &amp; Stress Test</text>

  <rect x="640" y="130" width="235" height="72" rx="8" fill="#FFFFFF" stroke="#EA580C" stroke-width="2" filter="url(#shadow)"/>
  <text x="757" y="160" text-anchor="middle" font-size="12" font-weight="600" fill="#9A3412">Temperature Scaling &amp; MC2</text>
  <text x="757" y="180" text-anchor="middle" font-size="11" fill="#C2410C">Conformal Abstention (alpha=0.10)</text>

  <rect x="640" y="246" width="235" height="76" rx="8" fill="#FFF1F2" stroke="#E11D48" stroke-width="2" filter="url(#shadow)"/>
  <text x="757" y="276" text-anchor="middle" font-size="12" font-weight="600" fill="#881337">Held-Out Eval &amp; MNAR</text>
  <text x="757" y="296" text-anchor="middle" font-size="11" fill="#9F1239">Dice, AUROC, HD95 | 0%, 20%, 40%</text>

  <line x1="757" y1="202" x2="757" y2="243" stroke="#475569" stroke-width="1.8" marker-end="url(#arrow)"/>

  <!-- Cross-phase connectors -->
  <path d="M 279 288 L 310 288 L 310 128 L 339 128" fill="none" stroke="#475569" stroke-width="1.8" marker-end="url(#arrow)"/>
  <path d="M 577 314 L 608 314 L 608 166 L 637 166" fill="none" stroke="#475569" stroke-width="1.8" marker-end="url(#arrow)"/>
  <path d="M 279 352 L 608 352 L 608 180 L 637 180" fill="none" stroke="#059669" stroke-width="1.5" stroke-dasharray="5,4" marker-end="url(#arrow)"/>
</svg>
