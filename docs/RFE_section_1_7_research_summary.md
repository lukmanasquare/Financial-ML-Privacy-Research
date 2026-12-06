# Factual research summary (draft for Section 1.7 of the RFE response)

> **Notes for the petitioner and counsel. Read before use.**
> 1. Everything below describes work as of **2 December 2026**. Update every status line before filing.
> 2. Most of the version-2 work was carried out on 2 December 2026 by an AI system (Claude, Anthropic) at the petitioner's direction. This covers the code, experiments, analysis, reference verification and drafting. The petitioner must complete Section 5 accurately. Statements submitted to USCIS must not describe AI-performed work as the petitioner's personal work. They also must not imply peer review, publication, adoption or impact that has not occurred. Please review this with your immigration attorney.
> 3. Bracketed items **[like this]** must be completed or deleted by the petitioner.

## 1. Title and status

**Title.** *Evaluating Membership Inference Risks and Privacy-Preserving Defenses in Machine Learning Models for Financial Operations* (revised manuscript, version 2.0, dated 2 December 2026).

**Status as of 2 December 2026:**

| Item | Status |
|---|---|
| Manuscript | Working paper. Not submitted, not peer reviewed, not published. |
| Code repository | Prepared as `Financial-ML-Privacy-Research`. Not yet uploaded to GitHub and not public. Release date: **[record the actual date if and when released]**. |
| Adoption | No adoption, implementation or use of this work by any institution is known or claimed. |

## 2. Relationship to the original proposed endeavor

The study continues the line of work in the petitioner's pre-filing MCE research: the 2025 CIS545 course project "Improving Model Confidence Based Exclusion (MCE)". It was co-authored by Lukman Adeyemi, Meaghan Bryant, Mazvita Muzondo, Vivek Reddy Pulakannti and Daniel Soberanis-Chacon. The study applies that line of work to financial-prediction models.

It addresses the question the petition describes: how to measure privacy leakage from machine-learning models trained on sensitive financial records, and how to evaluate protective safeguards.

## 3. What the study did (verifiable from the repository)

- **Audit and reproduction.** Audited an earlier version-1 financial benchmark and reproduced all 324 of its result rows.
  - Predictive metrics matched exactly.
  - Attack AUC matched within 0.00006.
- **Evaluation design.** Corrected the benchmark's methodological weaknesses and evaluated ten output-release rules against eight membership-inference attacks, including the state-of-the-art likelihood-ratio attack (LiRA).
  - Data: three public financial datasets (UCI Bank Marketing, UCI Default of Credit Card Clients, and a Lending Club loan sample).
  - Scale: 375 experimental games, about 2.7 CPU-hours.
- **Comparators.** Compared these rules with:
  - a regularised model;
  - two differentially private learning methods, implemented from their original published algorithms.
- **Statistics.** Applied paired statistical tests with corrections for multiple comparisons.
- **Mechanism.** Tested an explanation for the results by recording which model each rule excluded.
- **Package.** Produced code, executed notebooks, result files, tables, figures, a technical appendix and a verified reference list. Each of the 84 cited references was checked against Crossref, DataCite or the publisher's page; one was checked by web search.

## 4. Main findings (benchmark-specific; not validated on institutional data)

1. **Substantial leakage.** Random-forest ensembles with plain averaging leaked membership substantially under LiRA: AUC 0.69, with 6.9% of training records identified at a 1% false-positive rate.
2. **MCE reduced average leakage but increased low-FPR exposure.**
   - LiRA AUC fell by 0.027.
   - The share of training records identified at a 1% false-positive rate rose by 0.6 percentage points, in all 30 paired comparisons.
   - Record-level analysis showed the reason: MCE rarely excluded the model trained on unusual ("atypical") records.
3. **Deviation-based and trimmed rules.** These rules, including a symmetric trimmed-mean rule introduced in this study, cut low-FPR exposure to about 2% at small utility cost. They slightly increased the success of a simpler confidence-based attack.
4. **Ideal oracle side channel.** An idealised exclusion "oracle" leaked through the arithmetic form of its outputs. Rounding to two decimals closed the leak.
5. **Training-time controls.** Regularised models and differentially private learners kept leakage near chance, at predictive-AUC costs between −0.010 and 0.035 relative to the unregularised forest.

**Limits.** These results come from three public datasets and small models. Section 9 of the manuscript lists the limitations, and `docs/incomplete_experiments.md` lists the experiments that were not completed.

## 5. Contributions of each person (to be completed by the petitioner)

| Contributor | Contribution |
|---|---|
| 2025 CIS545 project | Co-authored by the five students named above. Individual contributions are not documented in the available materials. **[Petitioner: describe your own role only if you can support it with records.]** |
| Version-1 benchmark | **[Petitioner: state who wrote the version-1 code and manuscript, and what tools were used.]** |
| Version 2 (2 December 2026) | Audit, code, experiments, analysis, figures, reference verification and drafting were performed by an AI system (Claude, Anthropic) at the petitioner's direction. **[Petitioner: state what you personally did, e.g. defining the research direction, supplying data and prior materials, reviewing and verifying results, and editing the text.]** |
| Research assistants | None documented in the available materials. **[Add only if real, with names, dates and tasks.]** |

## 6. Planned next steps (intentions, not accomplishments)

**[Petitioner: keep only the steps you genuinely intend to take, and update any that have happened.]**

- Review and verify the manuscript and code; complete the authorship and contribution statements.
- Upload the repository privately, verify it in a clean environment, and make it public after approval.
- Submit the manuscript to a peer-reviewed venue **[name, if chosen]**.
- Complete the experiments listed as not done, for example RMIA, DP-SGD and temporal validation.

## 7. Suggested exhibit list (only items that exist)

- Revised manuscript (`manuscript/Manuscript_v2.docx` / `.pdf`), dated 2 December 2026, marked "not peer reviewed".
- Repository snapshot or public URL, **[once released, with the release date]**.
- Technical appendix (`docs/technical_appendix.docx`).
- Verified reference list (`references/references.csv`).
- Audit report (`docs/audit_report.docx`).
