## 5. Results

All values are means over games unless stated otherwise, and every table can be regenerated from the repository with `scripts/analyze.py`. An uninformative attack has AUC 0.5 and TPR 0.01 at 1% FPR.

### 5.1 How much do financial ensembles leak under strong attacks? (RQ1)

The version-1 attacks understated leakage considerably (Tables 2 and 3; Figure 1). Against random forests with plain averaging, the version-1 shadow classifier (Shadow-LR) reached AUC 0.583, essentially the 0.584 reported in version 1, whereas defense-adaptive LiRA reached 0.691 online and 0.688 offline. At 1% FPR online LiRA identified 6.9% of members, about seven times chance, and at 0.1% FPR it identified 1.56%, about fifteen times chance. The Confidence attack used in the 2025 report stayed near chance (0.519).

Leakage depended heavily on the learner. Extremely randomised trees leaked most (LiRA-online AUC 0.727; TPR@1% 0.087), followed by RF, HGB (0.618; 0.065) and the MLP (0.569; 0.025). The regularised learners leaked little: RF-L25 reached LiRA-offline AUC 0.547 with TPR@1% of 0.015–0.017, and logistic regression 0.521 with 0.011–0.013. Regularisation also cost little accuracy (Table 4). RF-L25 beat the unregularised forest on Card (0.770 vs 0.768) and Lending Club (0.702 vs 0.692) and trailed it on Bank Marketing (0.749 vs 0.766), and logistic regression did best of all on Lending Club (0.703).

@TABLE T_main_auc

@TABLE T_main_tpr

@FIG F2_rf_attack_auc_heatmap.png|Mean attack AUC for random-forest ensembles, by output rule and attack (30 games per cell). The Oracle's Shadow-GBM cell (0.966) exceeds the colour scale.

### 5.2 How do exclusion rules compare with alternatives? (RQ2)

For random forests, MCE lowered LiRA-online AUC by 0.027 (95% CI −0.031 to −0.022; lower in all 30 games; Holm p < 0.0001) but raised LiRA-online TPR at 1% FPR by 0.0061 (95% CI 0.0043 to 0.0080; higher in all 30 games; Holm p = 0.0001; Table 5). The offline attack rose by a similar amount (+0.0063, higher in 29 games and lower in none), and TPR at 0.1% FPR went from 0.0156 to 0.0197. MCE also helped the non-linear shadow attack (AUC +0.0064, Holm p = 0.0095; TPR@1% +0.0051, Holm p = 0.0046). HGB showed the same pattern more weakly (AUC −0.0043; TPR@1% +0.0014, higher in 25 of 30 games; Holm p = 0.0038), as did extremely randomised trees. HCE could not be told apart from MCE in any architecture, just as in version 1.

CDE and KLD were the strongest exclusion rules against LiRA. KLD cut RF LiRA-online AUC from 0.691 to 0.544 and TPR@1% by 0.051 to 0.018, and TPR at 0.1% FPR fell from 0.0156 to 0.0018, for a predictive-AUC cost of 0.0059 (95% CI 0.0047 to 0.0070). CDE behaved much the same (AUC −0.121; TPR@1% −0.050; utility −0.0043). Both rules also reduced leakage for HGB (KLD: AUC −0.062; TPR@1% −0.045) with no utility cost that survived correction. TME matched them at low FPR but not on AUC. It lowered TPR@1% by 0.050 to 0.020 and AUC by 0.080 to 0.611, at the smallest utility cost of any protective rule (−0.0008; 95% CI −0.0015 to −0.0001; Holm p = 0.40), and for HGB its utility rose slightly (+0.0020).

Rounding to one decimal cut RF LiRA TPR@1% by 0.052, as much as KLD, but cost 0.010 predictive AUC. Label-only release pushed every attack to AUC ≤ 0.521 and wrecked ranking utility, with predictive AUC falling to 0.567, 0.651 and 0.511, although accuracy at 0.5 was unchanged because of class imbalance. It is of no use for scoring that ranks or prices risk.

The ideal oracle removed nearly all signal for the threshold and LiRA attacks (LiRA-offline AUC 0.503). Yet the defense-adaptive Shadow-GBM attack reached AUC 0.966 and TPR@1% 0.714 against random forests (0.965 against extremely randomised trees), as the granularity argument of Section 4.4 predicts. The channel was absent for HGB and logistic regression, whose outputs are continuous, and weak for the MLP (0.578). Rounding the oracle to two decimals (OracleR2) closed it (Shadow-GBM AUC 0.544) at a utility cost below 0.001. OracleR2 still left LiRA-online AUC at 0.51–0.52 in every architecture, and for logistic regression slightly above plain averaging (0.521 vs 0.508), which fits a residual variance difference between averages of E − 1 and E constituents.

Both DP learners held every attack near chance across the ε range, with LiRA-offline AUC ≤ 0.523 and TPR@1% ≤ 0.013 (Table 6). DP-LR at ε = 4–8 kept most of logistic regression's utility (Bank 0.725–0.728 vs 0.752; Card 0.723 vs 0.723; Lending Club 0.687–0.689 vs 0.703), but at ε ≤ 1 it lost a good deal (Bank 0.623–0.677). DP random decision trees at ε = 16 reached 0.743, 0.734 and 0.690. That is 0.023, 0.034 and 0.002 below the averaged forest, with LiRA TPR near chance instead of 6.9%. On the privacy–utility plane (Figure 2) the regularised and DP learners sit where no exclusion rule reaches. No rule applied to a leaf-size-1 forest combined near-chance LiRA leakage with the utility of RF-L25 on Card or Lending Club.

@TABLE T_utility

@TABLE T_stats

@TABLE T_dp

@FIG F4_privacy_utility.png|Privacy–utility positions by dataset (mean over seeds). Horizontal axis: LiRA-offline attack AUC; vertical axis: predictive AUC on the held-out test set. Lines trace the epsilon sweeps of the two DP learners from the smallest epsilon (labelled) to the largest.

### 5.3 Do defenses reduce or redistribute leakage? (RQ3)

The defenses moved leakage as well as reducing it. The first shift was between attacks. KLD, CDE and TME lowered every shadow and likelihood-ratio attack but raised the label-free Confidence attack in all 30 RF games, by 0.017, 0.021 and 0.017 AUC (Holm p < 0.0001; Table 5, Figure A2), and by 0.022 to 0.025 for HGB. The rise is small (Confidence AUC ≤ 0.540) and did not carry over to TPR at 1% FPR. Even so, an evaluation that used only the confidence attack would call these rules harmful, and one that used only LiRA would call them beneficial. Version 1 had already seen KLD push the two kinds of attack in opposite directions.

The second shift was between operating points: MCE improved the average-case metric and worsened the worst-case one. Table A5 counts the attacks whose metrics moved materially under each rule. MCE and HCE are the only rules for which every material TPR@1% change was an increase, with five of eight attacks rising and none falling.

The third shift was between records. Under plain averaging, atypical members made up 16% of members but 69% of LiRA-online detections at 1% FPR (Table 7). MCE raised their share of detections to 76% and their detection rate from 28.1% to 33.7%, while lowering the rate for typical members from 2.5% to 2.1%. Exposure moved from the majority to the most vulnerable minority, a pattern related to the onion effect described by Carlini et al. (2022b). KLD cut the detection rate of atypical members to 0.4% and left typical members at 2.0%, so what exposure remains under KLD is spread almost evenly and sits close to the 1% chance rate.

### 5.4 Mechanism test (RQ4)

Table 7 and Figure 3 give the targeted test, with owner-exclusion rates from 30 RF ensembles and LiRA detections from the seed-0 games. All three predictions held. MCE removed the owner of typical members 59.4% of the time and of atypical members 7.7% of the time, against a chance rate of 20% (P1). CDE, KLD and TME removed the owner of atypical members 94.8%, 93.5% and 98.7% of the time (P2). Atypical members dominated low-FPR detections under Mean; MCE increased their exposure and the other three rules nearly eliminated it (P3). HCE's owner-exclusion rates differed from MCE's only in the third decimal place, so the calibration multiplier almost never changes which constituent is dropped.

One result is not explained by the account. TME removed the owner more often than any other rule in both groups (61.5% for typical and 98.7% for atypical members), yet its LiRA AUC (0.611) stayed above KLD's (0.544) although their low-FPR exposure was similar. We leave this open.

@TABLE T_mech

@FIG F6_mechanism.png|(a) Share of members whose training constituent is removed by each rule, for typical and atypical members (RF; 3 datasets × 10 seeds). (b) LiRA-online TPR at 1% FPR for typical and atypical members (seed 0).

### 5.5 Robustness (RQ4)

For random forests we varied the constituent size from m = 250 to 2,000 and the ensemble size from E = 3 to 10 (Table A4, Figure A1). The ordering held throughout, with Mean and MCE leaking most, KLD least, and TME and CDE in between. MCE's excess LiRA-online TPR@1% over Mean appeared at every training size (0.005–0.009) and every ensemble size (0.002–0.014). It was largest for small ensembles (E = 3: 0.086 vs 0.071), where dropping one dissenter changes the owner's weight most. Plain averaging leaked less as E grew (LiRA-online AUC 0.734 at E = 3 and 0.633 at E = 10), as the 1/E dilution of the owner would suggest, while training size mattered less.

Across the 30 main-grid games, the LiRA reductions under KLD, CDE, TME and rounding had the same sign in every game, and MCE's TPR@1% increases did so in 29 games (offline) and 30 (online). Some secondary comparisons were not consistent. The clearest cases are the TPR@1% effects of KLD and CDE on the Confidence and Shadow-GBM attacks, whose 95% intervals include zero (Table 5).

### 5.6 Results by dataset

The pattern held on every dataset, with different magnitudes. Under plain averaging, forest leakage was highest on Lending Club (LiRA-online AUC 0.739; TPR@1% 0.096), then Card (0.705; 0.074) and Bank Marketing (0.629; 0.038). Lending Club also had the lowest predictive AUC (0.692), so leakage tracked how hard the task was rather than how accurate the model was. Where the signal is weak, a flexible forest fits idiosyncratic outcomes, and those fits are what LiRA detects.

MCE raised TPR@1% over Mean in all ten seeds on every dataset, by 0.002 (Bank), 0.006 (Card) and 0.010 (Lending Club). KLD brought TPR@1% down to 0.014, 0.018 and 0.021, and TME to 0.015, 0.021 and 0.023. Under the protective rules, then, residual leakage was similar across datasets despite very different baselines. LiRA AUC also varied far less from game to game under KLD (SD 0.008) than under Mean (0.047) or MCE (0.036).

### 5.7 Computational overhead

Output rules are cheap. Applying one took from 0.03 ms (Mean, rounding) to 0.45 ms (KLD) per 1,000 queries, compared with 1.7 s to fit a five-constituent forest ensemble (Table 4). The attacker's 16 shadow ensembles took about 24 s per forest game, which is well within reach of anyone attacking tabular data of this size. The DP learners trained in 0.2–0.3 s per ensemble because they are simple. DP versions of stronger learners would cost more.

## 6. Discussion

### 6.1 What the evidence supports

Within this benchmark the evidence supports four claims. First, unregularised partitioned ensembles on public financial data leak membership substantially under adaptive attack, and most of that leakage falls on atypical records. Second, MCE is not a reliable defense against a strong adversary. It improves average-case metrics while exposing the most vulnerable records further, and HCE changes nothing in practice. Third, deviation-based and trimmed exclusion remove most low-FPR leakage at small utility cost, but they shift a little signal to label-free confidence attacks. Fourth, regularisation and DP training gave lower leakage than any output rule applied to a leaf-size-1 forest, and on two of the three datasets they did so at little or no utility cost. Each of these claims rests on paired comparisons that had a consistent sign in all or nearly all 30 games, survived Holm correction over 153 tests, and held across training and ensemble sizes.

### 6.2 Theoretical interpretation

The anchoring account turns exclusion into a selection problem. An exclusion rule is in effect a classifier trying to identify the owner of a query, and its privacy value depends on its recall for the records an attacker finds easiest. MCE selects on majority-class confidence, and on the long tail that signal is inversely related to ownership, so the rule fails exactly where failure matters. Deviation-based rules select on distance from consensus, which does track ownership for atypical records. If memorising the long tail is part of how models generalise (Feldman, 2020), an output defense has to target the long tail or it will leave the most informative records exposed.

The oracle adds a second lesson, which is that the form of a released number can leak as much as its value. Any visible trace of query-dependent selection, whether in the lattice of the output or in the variance of an average, is a membership signal. Released scores should be post-processed to a resolution that hides such traces. This supports the distillation step in SELENA (Tang et al., 2022) and argues against any defense that changes how many models are averaged per query.

The DP results fit the hypothesis-testing view of privacy. At ε = 16 the guarantee allows TPR at 1% FPR of up to e¹⁶ × 1%, which is vacuous, yet the measured TPR was close to 1%. This is the familiar gap between DP bounds and empirical attack success (Jayaraman & Evans, 2019; Nasr et al., 2021). Measured leakage should not be mistaken for guaranteed leakage. A large ε is not worthless either, though, because the private training mechanism also regularises.

### 6.3 Alternative explanations

We considered three other explanations. LiRA's shadows might fit some rules poorly, but the effects appear in both the online and offline attacks and in the shadow-GBM attack, which rests on a different statistical model. Exclusion might merely transform the scores without changing what they reveal. Monotone transformations leave ROC curves unchanged, however, and so cannot produce MCE's low-FPR increase or the record-level shift in who is detected (Table 7). Finally, the datasets might be unusual. Every key effect had the same direction on all three, which differ in size, prevalence and feature types, but that does not establish that the effects generalise beyond them.

### 6.4 Relation to the 2025 and version-1 findings

On CIFAR-10, the 2025 CIS545 report concluded that none of the variants consistently beat the baseline and that MCE already brought leakage close to random guessing. Its attacks were a logistic regression on maximum softmax confidence and a random-forest shadow classifier. Under comparable attacks MCE looks near chance here too (Confidence AUC 0.509), but under LiRA it does not. The project's central hypothesis, that confidence is an unreliable proxy for memorisation, holds up, and the present results show more precisely what goes wrong: for long-tail records, confidence points in the wrong direction.

Version 1 ranked KLD first, CDE second, and MCE and HCE no better than averaging against shadow attacks. That ranking survives under LiRA. Its observation that KLD moves signal toward confidence attacks is now statistically established (30 of 30 games, Holm p < 0.0001). Its finding that logistic regression leaks almost nothing is better read as a property of regularised learners than of linear models, since RF-L25 did nearly as well. Comparisons with the CIFAR-10 results remain qualitative, because the architecture, data modality, number of classes and attacks all differ.

### 6.5 Design principles for exclusion-based defenses

Four principles follow from these results, although they are inferences from one benchmark and need testing elsewhere.

1. Select on deviation rather than confidence. Ownership shows up as an anomalous output in either direction, which KLD, CDE and TME detect and MCE and HCE do not.
2. Check the selector directly. In a partitioned ensemble the owners are known during development, so the owner-exclusion rate for typical and atypical records is a cheap diagnostic that needs no attack at all. A rule that removes owners less often than chance for any identifiable group should be rejected.
3. Hide the selection. Neither the number of constituents averaged nor the arithmetic form of the output should vary observably with the query. Fixed-size exclusion avoids the oracle's lattice, and coarsening adds a second safeguard.
4. Report a portfolio of attacks. Every protective rule raised confidence-attack AUC, so results should cover threshold, shadow and likelihood-ratio attacks, at both AUC and low-FPR operating points.

## 7. Practical Implications for Financial Institutions and Machine-Learning Practitioners

The recommendations below follow from the evidence in this paper. They are guidance for evaluation, not validated deployment standards.

The first step is to decide whether membership is sensitive and who can query the model. Our game assumes an adversary who knows candidate records and their outcomes, which could describe a partner, a vendor holding outcome data, or an insider. An anonymous outside user who sees only labels poses far less risk. Model-risk teams should write this threat model down, in keeping with the risk-assessment approach of the NIST Privacy Framework (NIST, 2020).

Testing should use likelihood-ratio attacks and report low-FPR exposure. Confidence-threshold and simple shadow attacks underestimated leakage for every unregularised architecture here, and a release gate based on AUC alone would have approved MCE. At a minimum we suggest an offline LiRA that simulates the deployed output rule in its shadows, with TPR at 1% and 0.1% FPR reported alongside AUC. On data of this size that takes seconds to minutes.

Training-time controls deserve attention before output heuristics. Raising the forest's minimum leaf size from 1 to 25 cut LiRA TPR@1% from 6.9% to about 1.5% and improved predictive AUC on two of the three datasets, and logistic regression was nearly leak-free with competitive utility on Lending Club. Where a formal guarantee is needed, for example because training data will be shared with partners, DP learners are worth evaluating. At ε = 8–16 their predictive AUC was 0.000 to 0.035 below the corresponding non-private learners.

If an exclusion ensemble is kept, it should not use confidence-based exclusion, since MCE increased exposure for the most vulnerable records. A deviation-based or trimmed rule (KLD, CDE or TME) is the better choice. It should be audited against both confidence and likelihood-ratio attacks, because these rules shift some signal toward confidence attacks.

The form of released scores also needs controlling. Scores should be released at the resolution the decision requires, for instance two decimals for a probability compared with a cut-off. Two-decimal rounding closed the oracle's granularity channel at a utility cost below 0.001 AUC. One-decimal rounding of the plain average cut forest LiRA TPR@1% by 0.052 at a cost of 0.010 AUC (0.017 for HGB). We tested two-decimal rounding only on the oracle, so its effect on the other rules has not been measured.

Audits should report who is exposed as well as how much. Atypical customers, whose outcomes differ from those of similar customers, carried most of the risk. In lending they may be concentrated in thin-file or non-standard segments, so privacy audits should report exposure by segment and be coordinated with fairness reviews.

Finally, the assessment should be repeated whenever the model, the ensemble size or the output format changes. Leakage depended on all three, which makes a privacy assessment a property of a particular model and release configuration rather than of a model family.

These steps can be combined into a staged release gate. It is a proposal drawn from this benchmark, not a validated organisational process. The accompanying code supports it for the eight learners evaluated here, and other scikit-learn-compatible learners can be added with one function.

1. Scope. Document the task, who can query the model, what each party knows (labels, candidate records) and whether membership is sensitive.
2. Baseline. Train the intended model and at least one regularised alternative, run an offline LiRA with the deployed output format simulated in the shadows, and record AUC, TPR at 1% and 0.1% FPR, and held-out utility.
3. Candidate controls. Evaluate training-time controls (regularisation, or DP at a documented ε) before output controls (deviation-based exclusion, coarsening), reporting the full attack portfolio and the utility change with seed-level uncertainty.
4. Exposure profile. For the preferred configuration, report which records remain detectable at low FPR and whether they cluster in identifiable segments, and escalate to fairness review if they do.
5. Decision and monitoring. Approve against explicit thresholds on low-FPR exposure and utility loss set by the institution's risk appetite, and repeat stages 2–4 whenever the model, data or output format changes.

In this benchmark stage 2 took under a minute per configuration, single-threaded, on the computer used for all experiments (an 8-core, 16-thread AMD Ryzen 7 5825U mobile processor). It is therefore compatible with routine model-validation cycles.

## 8. Broader Implications

Membership in a financial dataset can reveal sensitive events such as default, hardship or a fraud investigation, and financial services apply machine learning to personal data at scale. This study's contribution is methodological. It provides an open procedure for testing output defenses against current attacks, a mechanism that predicts when exclusion will fail, and evidence that cheap training-time controls can outperform output heuristics on representative public tasks. That may help institutions, vendors and auditors who assess privacy risk in scoring systems, as well as researchers working on exclusion defenses. We do not claim that any institution has adopted these findings, that they generalise to proprietary portfolios, or that they carry measurable national economic value. Their wider worth depends on independent replication, peer review and validation on governed institutional data.

## 9. Limitations

The datasets are public, historical and of moderate size. The Lending Club sample is limited to resolved loans, which introduces selection and maturity effects, and we did not perform a temporal holdout, borrower-level deduplication or subgroup analysis. "Typical" and "atypical" are defined relative to the model, not to any demographic attribute.

The strong-adversary game probably overstates what most real attackers can do, and its 50% membership prior is far above most real base rates (Jayaraman et al., 2021). Records are treated as independent, although records from one household or business may be correlated (Humphries et al., 2023).

We used 16 shadow ensembles with pooled variances. More shadows, per-example variances, RMIA (Zarifzadeh et al., 2024) or multiple query perturbations could reveal more leakage, so our LiRA results should be read as lower bounds. Thresholds for advantage and TPR were chosen on the evaluation ROC, which is standard practice but optimistic.

The constituents are small (250–2,000 records) and the DP learners are simple; DP gradient-boosted trees and DP-SGD were not evaluated. Our DP code follows the original papers but has not been independently audited. Objective perturbation assumes an exact minimiser, and DP-RDT takes its bounds from a public reference partition. At ε = 16–64 the formal guarantee is weak.

Seeds re-randomise splits of the same three datasets, so the statistical tests concern replication within this benchmark, not generalisation to new datasets. The anchoring account was formulated after we had seen interim results, and TME was devised during the study. Both need confirmation on new data, ideally under a preregistered protocol.

Institutional scoring models are usually trained on far more records, with richer features, temporal validation and monotonic constraints, and they often release decisions rather than probabilities. Leakage generally falls as training sets grow and regularisation increases, so the magnitudes reported here, in particular the 6.9% TPR of unregularised forests, are not estimates for production systems. The direction of the defense comparisons and the anchoring mechanism depend on ensemble structure rather than scale and are more likely to carry over, but whether they do is a question for replication on governed institutional data.

All experiments ran on Windows 11 with Python 3.15.2, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1 and scikit-learn 1.9.1, with single-threaded numerical libraries. The version-1 reproduction showed that library upgrades can shift shadow-attack AUCs in the fifth decimal place, and differences of that size should be expected on other setups. Finally, the study covers membership inference only, and not attribute inference, reconstruction or model extraction.

## 10. Conclusion

Confidence-based exclusion, the defense at the centre of the original MCE work, does not reliably protect financial ensembles against modern membership-inference attacks. It lowers average-case attack metrics while increasing the exposure of the atypical records that low-FPR attacks target. Because the rule is anchored to the majority class, it almost never removes the model that memorised a long-tail record. Rules that select on deviation from consensus, including a symmetric trimmed mean, remove most of this leakage at small utility cost, though they pass a little signal to confidence attacks. The ideal oracle leaks through the arithmetic form of its outputs unless they are coarsened. Regularised and DP learners leaked less than any output rule, often at little cost. Privacy defenses for financial machine learning should be compared under adaptive, low-false-positive evaluation and judged by who remains exposed.

## Author Contributions and Research Activities

This statement separates the original collaborative work from the present revision. Every named person must review, correct and approve it before submission or before it is used as evidence.

*2025 CIS545 project (prior work).* Lukman Adeyemi, Meaghan Bryant, Mazvita Muzondo, Vivek Reddy Pulakannti and Daniel Soberanis-Chacon (University of Michigan–Dearborn) co-authored the course report "Improving Model Confidence Based Exclusion (MCE)". In the public repository github.com/megbry/CIS545-ImproveMCE, they implemented the CIFAR-10 AlexNet ensemble, the MCE, CDE, HCE and KLD rules, and the confidence and shadow-model attacks. The materials available to us do not document individual contributions within that project, and none are asserted here.

*Version 1 financial benchmark.* The version-1 script, results file and manuscript drafts were supplied as inputs to this revision. The author should state who produced them and with what tools.

*Version 2 (this manuscript).* On 2 December 2026, an AI system (Claude, developed by Anthropic) working at the direction of the corresponding author carried out the following work: the audit and independent reproduction, the redesign of the pipeline, the implementation of the attacks, DP learners and new rules, all 375 experiment games and the mechanism analysis, the statistical analysis and figures, the reference verification, and the drafting of this manuscript. The AI-Use Disclosure below gives details. **[To be completed by the author: the author's own contributions to conceptualisation, supervision, verification of results, interpretation and writing, and any contributions by research assistants. No research-assistant contributions are documented in the materials available.]**

## AI-Use Disclosure

Generative AI (Claude, Anthropic) was used extensively in preparing this revision. It wrote and ran code, ran the experiments, analysed results, searched and verified literature, and drafted text. All numerical results were produced by the code in the accompanying repository, run on the author's computer, and can be regenerated from the public datasets. References were checked programmatically against Crossref, DataCite or the publishers' official pages; one was checked by web search. The author is responsible for verifying the work and for following the target journal's policy on AI use, which typically requires disclosure and does not allow an AI system to be listed as an author.

## Statements

*Data availability.* The datasets are publicly available from the UCI Machine Learning Repository (Bank Marketing; Default of Credit Card Clients) and from a Kaggle mirror of the Lending Club data. They are not redistributed. Download instructions and SHA-256 checksums are in the repository.

*Code availability.* Code, notebooks, result files, tables and figures are in the accompanying repository, which has been prepared for release as "Financial-ML-Privacy-Research". Public release is pending the author's approval.

*Ethics.* Only public, de-identified datasets were used. No human-subjects research was conducted.

*Funding and competing interests.* [To be completed by the author.]

@APPENDIX

## Appendix: Supplementary Tables and Figures

These tables and figures support the main text. Further methodological detail, the DP derivations and the complete result tables are in the technical supplement in the repository (`docs/technical_appendix`).

@TABLE T_novelty

@TABLE T2_v1_reproduction

@TABLE T_audit

@TABLE T_robust

@FIG F5_robustness.png|LiRA-online TPR at 1% FPR as a function of records per constituent (left; log scale) and ensemble size (right). Random forests, 3 datasets × 5 seeds per point.

@TABLE T_redis

@FIG F7_redistribution.png|Change in mean attack AUC relative to plain averaging for each random-forest output rule. Positive values indicate more leakage.
