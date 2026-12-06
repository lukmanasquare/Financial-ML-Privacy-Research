# Internal (simulated) reviewer reports and responses

> **Important.** These five reports are **simulated reviews written by an AI system** (Claude, Anthropic) on 2 December 2026. They were written as a self-critique of the version-2 manuscript, and the same system drafted that manuscript. **They are not peer review, were not written by independent experts, and must not be described as external review.** They are kept so that readers can see which weaknesses were found and what was done about each.

The responses say what actually changed. Where a weakness could not be fixed, the response says so and points to `docs/incomplete_experiments.md` or to manuscript Section 9 (Limitations).

---

## Review 1 — Novelty and positioning

**Summary.** The paper evaluates heuristic exclusion defenses on financial tabular ensembles under LiRA and compares them with DP learners. It contributes a mechanism ("majority-class anchoring"), a new rule (TME) and an oracle side channel.

**Major comments**

1. **Not a methods advance.** MCE and the oracle idea come from MIAShield. The partition-and-aggregate setting and the warning about query-dependent selection come from SELENA. LiRA comes from Carlini et al. Much of the paper is an application study. Novelty claims should be framed accordingly.
2. **TME is a trimmed mean.** Trimmed means are classical robust statistics and are widely used in robust aggregation. Calling TME "new" without qualification overstates the contribution.
3. **Possible prior work on the oracle side channel.** Discrete-output leakage (for example, rounding as a defense) has been discussed before. The authors should qualify the claim that the oracle side channel is "previously unreported".
4. **Overstated impact framing.** Any framing that implies institutional or national impact from a benchmark on three public datasets is unsupported.

**Minor.** The literature review should include label-only attacks, RMIA, quantile-regression attacks and the privacy onion effect, since these directly bear on the redistribution question.

**Responses**

1. **Accepted.** Section 2.8 now states that "the central novel claims are therefore modest in scope". Table A1 (manuscript appendix) marks each element as established, adapted or new. Claims are worded as "not found in the sources reviewed".
2. **Accepted.** Section 1 now says that trimmed means are a long-standing tool of robust statistics and that the contribution is "their analysis as an exclusion rule for membership privacy, not their invention".
3. **Partly accepted.**
   - Section 2.3 now links the finding to Tang et al.'s (2022) general warning.
   - The text calls it "a concrete, previously unreported instance of this concern for tree ensembles".
   - "Previously unreported" rests on the literature search described in Section 2.8 and cannot prove absence. We kept it with that qualification.
4. **Accepted.** Section 8 (Broader Implications) is limited to what a three-dataset benchmark can support. Version-1 impact language was removed (audit report §4).

The literature review now covers Choquette-Choo et al. (2021), Li & Zhang (2021), Zarifzadeh et al. (2024), Bertran et al. (2023) and Carlini et al. (2022b).

---

## Review 2 — Theory

**Summary.** The anchoring account is intuitive, and the owner-exclusion measurements support it. The theoretical status of the account needs to be stated more carefully.

**Major comments**

1. **Was the account post hoc?** If it was formulated after the data were seen, presenting it as a hypothesis that was then "confirmed" is misleading.
2. **No formal quantity.** The account is verbal. A simple model showing at least the direction and rough size of MCE's effect would strengthen it.
3. **HCE needs its own explanation.** The claim that HCE "behaves like MCE" requires an argument, not only the observation that the numbers coincide.
4. **Oracle side channel.** The arithmetic argument should state its assumptions: pure leaves and a fixed number of trees.
5. **TME.** Explain why TME also removes the owner for typical members without inventing an untested explanation.

**Responses**

1. **Accepted.** Section 4 now opens with a dated timeline. TME was conceived before the v2 runs. The anchoring account was formulated after interim aggregates showed MCE raising TPR@1%, and before the targeted mechanism analysis was run. The text calls it "a post hoc explanation subjected to a subsequent, targeted test… not a confirmatory test". Section 9 repeats this.
2. **Accepted.** Section 4.5 adds a stylised model. For atypical members, MCE scales the membership gap by E/(E − 1). The full algebra is in Supplement S6.
   - The manuscript states that the derivation came after the ensemble-size results.
   - Agreement with those results is called a consistency check, not confirmation.
   - Section 5.5 reports the predicted pattern: MCE's TPR excess over Mean is +0.014 at E = 3 and +0.002 at E = 10.
3. **Accepted.** Section 4.2 explains that the 1 + ECE multiplier rarely changes the argmax when constituents' calibration errors are similar. Table 7 shows that HCE and MCE owner-exclusion rates are nearly identical.
4. **Accepted.** Assumptions are stated in Section 4.4 and Supplement S7.
5. **Accepted.** An earlier draft sentence gave an untested reason for TME's behaviour and was removed. TME's owner-exclusion rates (0.615 typical; 0.987 atypical) are reported as measured facts.
   - While checking this, we found a counting bug in the diagnostic code: the in-game diagnostic counted only the excluded maximum, not the minimum.
   - The mechanism analysis (`scripts/mechanism.py`) counts both, and the reported figures come from it.

---

## Review 3 — Technical methodology

**Summary.** The pipeline is substantially stronger than version 1. Several threats to validity remain.

**Major comments**

1. **Leakage between roles.** Version 1 built the one-hot vocabulary on all data and measured utility on attack negatives. Confirm that version 2 separates the public reference, defender calibration, attacker calibration, candidate pool and test set.
2. **Adaptive attacks.** The attacker must simulate the deployed defense on its shadows; otherwise defense effects are overstated. Include a non-adaptive baseline to show the size of this effect.
3. **Optimistic thresholds.** Advantage and TPR are read from the evaluation ROC.
4. **LiRA strength.** Sixteen shadows with pooled variance is modest. Claims about "strong" attacks should be qualified.
5. **DP correctness.** These are custom DP implementations rather than an established library. Their correctness is unverified.
6. **External validity.** Small constituents (m ≤ 2,000) and unregularised forests overstate leakage relative to production credit models.

**Responses**

1. **Accepted and implemented.**
   - All partitions are disjoint (Section 3.7; Supplement S2).
   - The one-hot vocabulary and DP preprocessing use only the public reference set.
   - Utility uses a separate test set.
   - HCE calibration uses a defender set, and the attacker has its own set (audit findings A3, A4, A10).
2. **Accepted and implemented.** All shadow attacks apply the deployed rule. LiRA-naive is the non-adaptive baseline. For MCE, LiRA-naive gives AUC 0.642 against 0.664 for adaptive LiRA-online. Mean, as expected, gives identical values (Section 3.9).
3. **Not changed; disclosed.** Thresholds are kept for comparability with v1 and the literature. They are labelled optimistic in Sections 3.8 and 9 and in audit finding A2. Inference uses threshold-free AUC.
4. **Accepted.** Section 9 states that LiRA results are lower bounds. RMIA and per-example variances were not run (`incomplete_experiments.md`).
5. **Partly addressed.**
   - Implementations follow the original algorithms. They were checked against the papers' noise scales, and attacks are at chance for small ε.
   - No formal verification or empirical DP audit was performed. This is stated in Sections 3.9 and 9 and in Supplement S5.4.
   - The objective-perturbation guarantee assumes an exact minimiser, and this caveat is stated.
6. **Accepted.** An "External validity" paragraph was added to Section 9. The 6.9% TPR figure is explicitly not a production estimate. Section 8 states that the wider value of the findings depends on independent replication and validation on governed institutional data. Section 7 presents its release gate as a proposal, not a validated process.

During drafting we also removed the claim that the pipeline works with "any scikit-learn learner". It was tested only with the six architectures and two DP learners.

---

## Review 4 — Statistical rigour

**Summary.** Paired designs and multiplicity control are a large improvement. Some reporting choices need tightening.

**Major comments**

1. **Unit of analysis.** Within-game DeLong p-values over 10,000 candidates are not independent replications. Inference should be at the game level.
2. **Family definition.** State exactly how many tests are corrected, and over what family.
3. **Seeds are not datasets.** Ten seeds on three datasets do not support generalisation to new datasets or institutions.
4. **Exploratory status.** Nothing was preregistered, so all tests are exploratory.
5. **Selective reporting.** Check every numeric statement in the text against the tables, including counts such as "in k of 30 games".

**Responses**

1. **Accepted.** Inference uses paired differences across the 30 games. DeLong counts are reported "as a descriptive consistency measure only" (Section 3.8; Supplement S8).
2. **Accepted.** The family is 153 tests per architecture: 2 metrics × 9 rules × 8 attacks, plus 9 utility tests. Holm and BH are applied to it. Notebook 04 also shows a smaller local family and notes that it is less conservative.
3. **Accepted.** This is stated in Sections 3.8 and 9.
4. **Accepted.** This is stated in Section 1 (RQs), Section 3.8 and Section 4.
5. **Accepted.** A line-by-line check against the generated tables found and corrected these statements:
   - a "same sign in ≥ 22/30 games" summary that did not hold for every comparison it covered;
   - an extrapolation about rounding beyond the precision actually tested;
   - an incorrect range for DP utility costs;
   - a miscounted MCE/HCE redistribution tally;
   - an over-wide range for OracleR2;
   - an unverified hardware description. A final check replaced a later "desktop computer" description with the verified processor model, an AMD Ryzen 7 5825U mobile processor.

   Headline numbers in the abstract were re-derived from `tables/`. Examples: MCE ΔAUC −0.0268 [−0.0314, −0.0223]; ΔTPR@1% +0.0061 [0.0043, 0.0080], 30 of 30 games.

---

## Review 5 — Reproducibility

**Summary.** The package is close to release-ready. Check provenance, environment and documentation.

**Major comments**

1. **Raw data provenance.** Record checksums and exact preprocessing.
2. **Environment drift.** The v1 reproduction used newer library versions than v1 pinned. Report this and its effect.
3. **Determinism.** Show that a single game reproduces from its seed.
4. **References.** Verify every reference against an authoritative source. Several AI-assisted manuscripts contain fabricated citations.
5. **Contribution and AI-use statements.** These must be accurate and must not attribute work to people without evidence.
6. **Licensing.** The licence of the original CIS545 code is unknown.

**Responses**

1. **Accepted.** Raw and processed SHA-256 values are in `data/README.md` and `data/processed/manifest.json`. Processed files are written as deterministic gzip.
2. **Accepted.** Section 3.2 lists the version differences. The reproduction matched predictive metrics exactly and attack AUC to within 5.9e-5. Section 9 has an environment paragraph.
3. **Accepted.** Notebook 02 re-runs Card/seed 0/RF live. It reproduces the stored attack AUC, TPR@1% and predictive AUC with a maximum absolute difference of 0.0.
4. **Accepted.**
   - All 86 candidate references were checked by `scripts/verify_references.py`: DOIs via Crossref, arXiv via DataCite, and others via the official page. Holm (1979) was checked by web search because JSTOR blocked automated access.
   - Metadata errors in Crossref records were corrected and documented in `references/references.csv`: author-name typos for Nasr et al. (2021), a missing organisational author for NIST (2020), and a shortened title for Jia et al. (2019).
   - Unverifiable dataset DOIs were removed.
   - 84 references are cited. This is above the 50–70 requested; see the note in the README.
5. **Accepted.** The Author Contributions statement separates the 2025 project, version 1 and version 2. It says that the v2 work was performed by an AI system at the author's direction, and it leaves the author's own contributions to be completed. **No research-assistant contributions are documented in the materials available, so none are claimed.**
6. **Accepted.** New code is MIT-licensed with the copyright holder left for the author to confirm. The README asks the author to confirm the CIS545 repository's terms before reuse.

---

## Items still open after the internal review

See `docs/incomplete_experiments.md`. The main open items are:
- RMIA and per-example LiRA;
- DP-SGD and DP gradient-boosted trees;
- an independent DP audit;
- temporal and subgroup analyses;
- real external peer review.

## Later revision (2 December 2026)

At the author's request, the main text was shortened from about 10,100 to about 7,900 words and rewritten in plainer prose. Five tables (novelty, v1 reproduction, audit, robustness, redistribution) and two figures moved to an appendix after the reference list, and the remaining tables were renumbered 1–7. No numerical result changed. The unsupported speculation about TME's AUC was removed from Section 5.4, as stated in the response to Review 2. The technical supplement's sections were relabelled S1–S10 so they cannot be confused with the manuscript appendix.
