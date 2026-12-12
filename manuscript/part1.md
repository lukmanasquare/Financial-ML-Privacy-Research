# Evaluating Membership Inference Risks and Privacy-Preserving Defenses in Machine Learning Models for Financial Operations

@AUTHORS Lukman Adeyemi [author list, affiliations and order to be confirmed by all contributors before submission]

@NOTE Working paper, version 2.0, 2 December 2026. Not peer reviewed. Author contributions and AI use are described at the end of the main text.

## Abstract

Banks and lenders increasingly pass machine-learning scores to decision systems, partners and monitoring tools. A released probability can reveal whether a customer's record was used to train the model, which is a membership-inference attack. Output-side defenses are attractive because they need no retraining. Model Confidence-Based Exclusion (MCE) drops the most confident member of a partitioned ensemble before averaging. A 2025 course project proposed three variants of MCE (CDE, HCE and KLD), and an earlier version of this study tested all four on public financial data. We reproduce that 324-row benchmark, correct its methodological weaknesses and re-evaluate the rules against defense-adaptive attacks, including the likelihood-ratio attack (LiRA) with 16 shadow ensembles. The comparators are plain averaging, rounding, label-only release, an idealised exclusion oracle, a regularised forest and two differentially private (DP) learners, over 375 attack games. With plain averaging, random-forest ensembles leaked substantially under LiRA (AUC 0.691, with 6.9% of members identified at 1% FPR). MCE lowered LiRA AUC by 0.027 (95% CI 0.022–0.031) but raised the true-positive rate (TPR) at 1% FPR by 0.6 percentage points, in all 30 paired games. Owner-level measurements explain why: MCE removed the model that had trained an atypical record only 7.7% of the time, against 59.4% for typical records. Two deviation-based rules (KLD and CDE) and a symmetric trimmed-mean rule (TME) cut LiRA TPR to about 2% for a predictive-AUC cost of at most 0.006, though they slightly raised the AUC of a label-free confidence attack. The ideal oracle leaked through the arithmetic granularity of its outputs (attack AUC 0.97) until those outputs were rounded. Regularised and DP learners kept LiRA near chance at predictive-AUC costs of −0.010 to 0.035. Output defenses for financial models should be judged by their low-false-positive exposure under adaptive attack, and exclusion rules offer no formal guarantee.

@KEYWORDS membership inference; likelihood-ratio attack; ensemble exclusion; differential privacy; financial machine learning; credit risk; privacy auditing

## 1. Introduction

Credit scoring, collections, fraud screening and marketing models all learn from records about identifiable customers. When such a model releases a probability rather than a bare decision, that probability can carry information about the model's own training data. Membership inference (MI) asks whether a particular record was among a model's training examples, judging only from the model's outputs (Shokri et al., 2017). It is the standard empirical test of training-data leakage, and it is the event that differential privacy (DP) bounds formally (Dwork et al., 2006; Kairouz et al., 2015).

In finance, membership can be sensitive in its own right. Being in the training set of a charged-off-loans model or a fraud model can reveal an event the customer never disclosed. Even when membership itself is harmless, a successful attack shows that the model memorises individual records, and model-inversion and attribute-inference attacks exploit the same memorisation (Fredrikson et al., 2015; Yeom et al., 2018).

Cheap output-side defenses are therefore appealing. MIAShield (Jarin & Eshete, 2023) trains an ensemble on disjoint partitions and, for each query, leaves out the constituent believed to have seen it. MCE approximates that exclusion oracle with a heuristic: drop the constituent most confident in the majority-vote class, on the premise that memorised records receive unusually confident predictions.

A 2025 course project by Adeyemi, Bryant, Muzondo, Pulakannti and Soberanis-Chacon (the CIS545 project) proposed three alternative signals, CDE, HCE and KLD. On CIFAR-10 it found that none consistently beat MCE. Version 1 of the present study moved the four rules to three public financial datasets. It reported that KLD cut the AUC of a shadow-model attack on random-forest ensembles from 0.584 to 0.542 while raising the AUC of a confidence attack.

That evidence had three gaps. Its attacks were weak by current standards: Carlini et al. (2022a) showed that average-case AUC can hide severe leakage for a few records, and that MI should be reported as the true-positive rate (TPR) at low false-positive rates (FPR) using per-example likelihood-ratio tests. It had no comparison with a defense that carries a formal guarantee, or with the ideal oracle that bounds what exclusion could achieve. And it offered no explanation of why the rules differ, so their behaviour on a new model could not be predicted.

We ask four questions, all exploratory and none preregistered. RQ1: how much membership information do partitioned financial ensembles leak under strong, defense-adaptive attacks, including at low FPR? RQ2: how do MCE and its variants compare with simpler output controls, the ideal oracle, a regularised model and DP learners? RQ3: do exclusion defenses reduce leakage, or move it to other attacks and other records? RQ4: what mechanism explains the differences between rules, and do the findings hold across training sizes, ensemble sizes, architectures and seeds?

The paper audits version 1 and reproduces all 324 of its result rows. It replaces the evaluation with a corrected pipeline of eight attacks, including offline and online LiRA run against shadow ensembles that simulate each defense, and compares ten output rules with a regularised forest and two DP learners under paired statistics. It proposes an account of exclusion behaviour, which we call *majority-class anchoring*, and tests it directly. It also introduces a symmetric trimmed-mean rule (TME) and shows that even the ideal oracle leaks through the granularity of its outputs. Code, notebooks and results are released as a reproducible package.

We do not claim that exclusion provides a privacy guarantee, that these datasets represent any institution's portfolio, or that the results bear on regulatory compliance. Trimmed means are an old tool of robust statistics. What is new here is their analysis as an exclusion rule for membership privacy.

## 2. Related Work and Novelty Assessment

### 2.1 Membership inference: foundations

The statistical roots of MI lie in genomics. Homer et al. (2008) detected an individual's presence in pooled DNA from summary statistics, and Dinur and Nissim (2003) had already shown that too many accurate aggregate answers allow database reconstruction.

Shokri et al. (2017) brought the problem to machine learning. They trained "shadow" models on similar data and used their behaviour on known members and non-members to train an attack classifier. Salem et al. (2019) then showed that much simpler attacks, down to a threshold on the top predicted probability, perform comparably. Yeom et al. (2018) linked MI to overfitting: a loss-threshold attack's advantage is at least the generalisation gap, although overfitting is sufficient rather than necessary for leakage. Long et al. (2018) and Truex et al. (2021) found that well-generalised models can still leak particular records. Sablayrolles et al. (2019) derived a Bayes-optimal attack whose threshold depends on the individual example, an early argument for per-record calibration. Song and Mittal (2021) introduced privacy risk scores and showed that metric attacks with class-dependent thresholds match neural attack models.

Surveys include Hu et al. (2022), Rigaki and Garcia (2024) and B. Liu et al. (2022). Hayes et al. (2019) extended MI to generative models.

### 2.2 Strong attacks and low-false-positive evaluation

Since about 2021 the field has moved from average-case to worst-case measurement. Carlini et al. (2022a) argued that an attack that confidently identifies a few members does more harm than one slightly better than chance on everyone, and so should be judged by TPR at low FPR. Their likelihood-ratio attack (LiRA) trains many shadow models with and without each candidate, fits Gaussians to a logit-scaled confidence for the "in" and "out" cases, and scores the target by the likelihood ratio. An offline variant uses only "out" models.

Watson et al. (2021) improved earlier attacks with difficulty calibration, and Ye et al. (2022) placed them in a single hypothesis-testing framework. RMIA (Zarifzadeh et al., 2024) is strong with few reference models, and Bertran et al. (2023) replaced shadow models with quantile regression. Other work questions how attack results are read. Rezaei and Liu (2021) documented high false-positive rates in earlier attacks. Jayaraman et al. (2021) showed that realistic priors change conclusions. Humphries et al. (2023) showed that dependent records break the usual independence assumption.

Label-only attacks (Choquette-Choo et al., 2021; Li & Zhang, 2021) matter for any defense that releases labels or coarsened scores. White-box attacks (Nasr et al., 2019; Leino & Fredrikson, 2020) are outside our black-box scope. ML Privacy Meter (Murakonda & Shokri, 2020) and ML-Doctor (Y. Liu et al., 2022) package attacks for auditing.

Two lessons shape our design. First, a defense must be tested by an attacker who knows it and adapts to it; confidence-masking defenses fail under such attackers (Song & Mittal, 2021; Choquette-Choo et al., 2021). Second, results must be reported at low FPR, where AUC says little.

### 2.3 Empirical defenses

Training-time defenses narrow the generalisation gap: L2 penalties, early stopping, adversarial regularisation (Nasr et al., 2018), RelaxLoss (Chen et al., 2022) and distillation for membership privacy (Shejwalkar & Houmansadr, 2021); Kaya and Dumitras (2021) studied when data augmentation helps. Output perturbation changes the released vector, as in MemGuard's crafted noise (Jia et al., 2019) or top-k release and rounding (Shokri et al., 2017), and usually fails against adaptive or label-only attackers (Song & Mittal, 2021; Choquette-Choo et al., 2021).

Partition-and-aggregate ensembles limit each record's influence to one constituent. PATE adds noise to teacher votes and obtains DP guarantees (Papernot et al., 2016, 2018), building on subsample-and-aggregate (Nissim et al., 2007). SELENA averages, for each training record, only the constituents that did not see it, then distils the ensemble into a single model (Tang et al., 2022). MIAShield learns an exclusion oracle (Jarin & Eshete, 2023), and MCE is its confidence-based heuristic.

Tang et al. (2022) warned that query-dependent selection of constituents can itself leak membership, which is why SELENA distils. Our oracle experiments give a concrete, previously unreported instance of that concern for tree ensembles. Averaging a different number of constituents for members and non-members changes the arithmetic lattice of the released probabilities.

### 2.4 Differential privacy

DP bounds how much one record can change a mechanism's output distribution (Dwork et al., 2006; Dwork & Roth, 2014). Under its hypothesis-testing interpretation (Wasserman & Zhou, 2010; Kairouz et al., 2015), an (ε, δ)-DP mechanism limits any MI attack to TPR ≤ e^ε·FPR + δ, which makes DP the natural formal comparator.

DP learners include objective perturbation for convex models (Chaudhuri et al., 2011), DP-SGD with moments or Rényi accounting (Abadi et al., 2016; Mironov, 2017) and DP decision forests (Jagannathan et al., 2009; Fletcher & Islam, 2020). Parallel composition (McSherry, 2009) makes an ensemble of ε-DP constituents on disjoint partitions ε-DP for any single record.

Jayaraman and Evans (2019) found that the ε needed for good utility often gives a weak guarantee. Auditing studies (Jagielski et al., 2020; Nasr et al., 2021; Steinke et al., 2023) show that measured leakage is usually far below the bound. Ponomareva et al. (2023) give practical guidance. Because tree ensembles usually beat deep networks on tabular financial data (Lessmann et al., 2015; Grinsztajn et al., 2022), DP trees are a sensible comparator alongside DP logistic regression.

### 2.5 Memorisation, vulnerable records and redistribution

Records are not equally exposed. Feldman (2020) argued that memorising atypical, long-tail examples can be necessary for good generalisation, and Feldman and Zhang (2020) measured memorisation empirically. Carlini et al. (2019) measured unintended memorisation of secrets.

Carlini et al. (2022b) showed, in the "privacy onion effect", that removing the most vulnerable records exposes a new layer of previously safe ones. Song et al. (2019) found that defenses built for another goal, adversarial robustness, can increase MI risk.

Taken together, these papers suggest asking who remains exposed under a defense, and to which attack, and not only whether average leakage falls.

### 2.6 Machine learning and privacy in financial operations

Machine learning is now routine in credit scoring, fraud detection and marketing (Cao, 2023; Lessmann et al., 2015), and our datasets are standard public benchmarks for these tasks (Moro et al., 2014; Yeh & Lien, 2009). In the United States, the Gramm-Leach-Bliley Act privacy rule (16 CFR Part 313) governs disclosure of non-public personal information by financial institutions. The NIST Privacy Framework (NIST, 2020) and AI Risk Management Framework (Tabassi, 2023) treat privacy and model risk as organisational risk management. None of these prescribes membership-inference testing. We cite them for context and make no compliance claims.

### 2.7 Synthesis: what the literature leaves open

Three things are missing. Strong attacks and partition-and-aggregate defenses have mostly been studied on neural networks for images and text, yet tree ensembles dominate financial tabular prediction (Lessmann et al., 2015; Grinsztajn et al., 2022) and produce discrete, sharply peaked probabilities quite unlike softmax outputs. Defense papers usually report whether attack success falls, not which records stay exposed, even though the onion effect shows that this matters. And heuristic and formal defenses are seldom compared at matched utility on the same tasks. The study is designed around these gaps.

### 2.8 Novelty assessment

Table A1 in the appendix sets out which elements of the study are established and which we believe are new. We searched for evaluations of confidence-based exclusion under likelihood-ratio attacks, for measurements of which constituent an exclusion heuristic removes, and for granularity side channels in exclusion ensembles, and found none. A search cannot prove absence, so these claims mean "not found in the sources reviewed".

The new claims are modest. They are a mechanism, with a direct test, for why confidence-based exclusion protects typical records but amplifies the exposure of atypical ones; a demonstration that the ideal oracle leaks through output granularity; and a controlled comparison of exclusion heuristics with DP learners on financial tabular data.

## 3. Methods

### 3.1 Data

We use three public datasets (Table 1). *Bank Marketing* (Moro et al., 2014; UCI) holds 45,211 telemarketing contacts of a Portuguese bank; the target is term-deposit subscription (11.7% positive), and call duration is dropped because it is known only after the outcome. *Default of Credit Card Clients* (Yeh & Lien, 2009; UCI) covers 30,000 Taiwanese cardholders; the target is next-month default (22.1%). *Lending Club* (accepted loans 2007–2018Q4, public Kaggle mirror) is restricted to resolved loans, and the target is charge-off (19.9%). The 30,000-loan subsample is drawn exactly as in version 1: a 4% sample from each 100,000-row chunk, then 30,000 rows, both with random_state 42. Its 18 predictors are all known at origination; repayment-derived fields are excluded. File checksums are in the repository, and the raw data are not redistributed.

@TABLE T1_datasets

### 3.2 Audit and reproduction of version 1

We reran the version-1 script unchanged on the original archives, in a newer environment (NumPy 2.5.5, pandas 3.1.2 and scikit-learn 1.9.1 in place of the pinned 2.3.5, 2.2.3 and 1.8.0). All 324 rows were reproduced. Predictive AUC and accuracy matched exactly, and attack metrics matched to machine precision in 86–97% of rows. The largest AUC difference, 5.9 × 10⁻⁵, was confined to the random-forest shadow attack and is attributable to solver changes between library versions (Table A2). The version-1 numbers are therefore computationally correct.

The audit nonetheless found twelve problems, listed with their corrections in Table A3. The serious ones were weak, non-adaptive attacks; thresholds chosen on the evaluation data; a one-hot vocabulary built on the full dataset; utility measured on the attack's own non-members; three seeds with no inferential statistics; and no formal-privacy comparator. It also found that HCE equalled MCE in all 27 random-forest rows.

### 3.3 Ensembles and output defenses

Each game trains a target ensemble of E constituents (default E = 5) on disjoint partitions of m records each (default m = 1,000). Constituent i outputs a positive-class probability p_i(x). Let q_i(x) be its probability for the majority-vote class, with ties broken by the mean. The released score a(x) comes from one of ten rules:

| Rule | What is released |
|---|---|
| Mean | The average of the p_i |
| MCE | Drop argmax_i q_i, then average |
| HCE | Drop argmax_i q_i(1 + ECE_i), where ECE_i is the ten-bin expected calibration error (Naeini et al., 2015; Guo et al., 2017) on a separate defender calibration set |
| CDE | Drop argmax_i \|q_i − mean(q)\| |
| KLD | Drop argmax_i KL(Bern(p_i) ‖ Bern(a_Mean)) (Kullback & Leibler, 1951) |
| TME (new) | Drop both argmax_i q_i and argmin_i q_i, then average the remaining E − 2 |
| Rounded | Mean rounded to one decimal |
| Label | The hard Mean label only |
| Oracle | The MIAShield ideal: drop the constituent that trained the record if it is a member, nothing otherwise. It needs knowledge of membership, so it is a reference point, not a usable defense. |
| OracleR2 | Oracle rounded to two decimals |

The exclusion rules adapt the CIS545 code to the binary case. Where the 2025 report's prose and its code disagree, we follow the code.

Six constituent architectures are used, all from scikit-learn (Pedregosa et al., 2011):

| Label | Architecture |
|---|---|
| RF | Random forest, 50 trees, minimum leaf size 1 (Breiman, 2001) |
| RF-L25 | Random forest with minimum leaf size 25, as a regularisation baseline |
| ET | Extremely randomised trees (Geurts et al., 2006) |
| HGB | Histogram gradient boosting, 100 iterations (Friedman, 2001) |
| LR | L2-regularised logistic regression |
| MLP | Multilayer perceptron with two hidden layers of 64 units |

Categorical vocabularies are fitted on a public reference partition. Imputation and scaling are fitted inside each constituent on its own rows.

### 3.4 Threat model

The adversary queries the released score a(x) for any candidate x and knows each candidate's true label. Following Kerckhoffs' principle, it also knows the model specification, E, m and the output rule. It can sample from the data distribution and knows the candidate pool, half of which are members.

This is the strong-adversary game of Carlini et al. (2022a). It suits a defender who wants an upper-range estimate of risk, but it is stronger than most deployments, because outsiders rarely know the candidate pool. Label knowledge is realistic for a partner or lender that holds historical outcomes for its own customers.

### 3.5 Attacks

Eight attacks are used, each scored so that higher means "member":

| Attack | Description |
|---|---|
| Confidence | max(a, 1 − a) (Salem et al., 2019) |
| Loss | The true-label probability, which is equivalent to the loss attack of Yeom et al. (2018) |
| Gap | A correctness indicator, serving as a label-only baseline |
| Shadow-LR, Shadow-GBM | A logistic-regression or gradient-boosting classifier on seven features of the released score, trained on four shadow ensembles with known membership. Shadow-LR is the version-1 attack. |
| LiRA-offline, LiRA-online | LiRA on φ = log(p_y / (1 − p_y)) (Carlini et al., 2022a), using K = 16 shadow ensembles, each trained on a random half of the candidate pool. The online version fits per-record in and out means with globally pooled variances; the offline version uses only the out distribution. |
| LiRA-naive | Online LiRA whose shadows use plain averaging, which shows how much adapting to the defense is worth |

Every shadow-based attack except LiRA-naive applies the deployed rule to its own shadows, with a separate calibration set for HCE.

### 3.6 Differentially private comparators

diffprivlib does not work with the scikit-learn version used here, so we implemented two DP learners from their original papers.

DP-LR is objective perturbation for L2-regularised logistic regression (Chaudhuri et al., 2011, Algorithm 2), with regularisation Λ = 0.01, features scaled to unit L2 norm plus a constant intercept feature, and noise density ∝ exp(−ε′‖b‖/2), including the paper's correction when ε′ ≤ 0. We run it at ε ∈ {0.5, 1, 2, 4, 8, 16}.

DP-RDT uses random decision trees (Jagannathan et al., 2009): ten depth-five trees whose splits are drawn without looking at the data. A record falls in one leaf per tree, so the L1 sensitivity of all leaf counts is ten, and Laplace(10/ε) noise gives ε-DP. We use ε ∈ {1, 4, 16, 64}.

Preprocessing statistics come from the public reference partition and use no budget. By parallel composition each five-member ensemble is ε-DP (δ = 0) for any single record.

Two caveats apply. Objective perturbation assumes an exact minimiser, whereas we run L-BFGS to convergence. And ε = 64 gives essentially no formal protection, although it is still informative about empirical leakage.

### 3.7 Experimental design

Each game permutes one dataset and draws disjoint sets from it: a candidate pool of 2N records (N = E·m), half of which become members; a public reference set, a defender calibration set and an attacker calibration set of 2,000 records each; and a test set of up to 5,000 records used only for utility. Every attack is scored on the 2N candidates, 10,000 at default settings.

The 375 games, all covering the three datasets, form five grids:

| Grid | Configurations | Seeds | Games |
|---|---|---|---|
| Main | RF, LR, HGB | 10 | 90 |
| Architectures | ET, RF-L25, MLP | 5 | 45 |
| DP | DP-LR at six ε, DP-RDT at four ε | 5 | 150 |
| Training size | RF with m = 250, 500, 2,000 | 5 | 45 |
| Ensemble size | RF with E = 3, 7, 10 | 5 | 45 |

### 3.8 Metrics and statistical analysis

Privacy is measured by attack ROC-AUC, attack advantage max(TPR − FPR), and TPR at FPR ≤ 1% and ≤ 0.1%. Thresholds for the last two are chosen on the evaluation ROC, so they are optimistic. Utility is predictive AUC, accuracy at 0.5 and Brier score on the test set. Overhead covers fitting time, rule-application time (ms per 1,000 queries) and the attacker's shadow-training time.

The unit of analysis is the game. For each architecture, defense, attack and metric we take the within-game difference from Mean across the 30 main-grid games, and report its mean with a t-interval and a 10,000-replicate bootstrap interval (Efron & Tibshirani, 1994), together with a Wilcoxon signed-rank test (Wilcoxon, 1945) as Demšar (2006) recommends. Benjamini–Hochberg q-values (Benjamini & Hochberg, 1995) and Holm-adjusted p-values (Holm, 1979) are computed over all 153 comparisons per architecture (2 metrics × 9 defenses × 8 attacks, plus 9 utility tests).

Within each game we also run a paired DeLong test (DeLong et al., 1988; Sun & Xu, 2014). We report how many of 30 games give p < 0.05 as a descriptive check only, because these tests are not independent.

Seeds re-randomise splits of the same three datasets. The tests therefore concern replication within this benchmark, not other datasets or institutions. All analyses are exploratory.

### 3.9 Implementation checks

| Check | Result |
|---|---|
| Version-1 rerun | Matched all 324 published rows |
| Identity check | For Mean, LiRA-naive and adaptive LiRA must coincide, and they do to machine precision in every game |
| Label-only release | Gives AUC near 0.5 and zero TPR@1% for label-free attacks, as expected for a binary score |
| Oracle on test data | Leaves test-set utility exactly unchanged, because test records are all non-members |
| Determinism | Every game has its own random stream, and notebook 02 reruns one game and reproduces its stored metrics exactly |
| DP noise scales | Match the papers: a Gamma(d, 2/ε′) norm for objective perturbation and Laplace(T/ε) for leaf counts |

Per-record scores are saved for one game per dataset so that record-level analyses can be audited. We did not formally verify the DP code or audit it empirically.

## 4. Theory: Why Exclusion Rules Differ

The order in which ideas arose matters for how much weight they bear. We added TME before the version-2 runs, on an order-statistics argument: removing only the maximum shifts non-member outputs downward, and symmetric trimming should undo that. Interim results then showed something the argument did not predict, namely that MCE raised LiRA TPR at 1% FPR. Only after that did we formulate the majority-class anchoring account below, write down predictions P1–P3 and run the targeted analysis of Section 5.4. The account is therefore a post hoc explanation that was then tested, and the test is not confirmatory.

### 4.1 Setup

Take a member x with label y, trained on by constituent o, its *owner*. A flexible learner such as a leaf-size-one forest pulls p_o(x) toward y. The other E − 1 constituents have never seen x, so their outputs reflect what the population predicts for similar records. Call x **typical** if the non-owners' majority vote equals y, and **atypical** otherwise. Atypical records are the long-tail cases that, on Feldman's (2020) argument, models must memorise.

Under Mean the owner's pull is diluted by 1/E. For a typical member it nudges a(x) further in a direction the population already supports. For an atypical member it pushes a(x) against the consensus. That produces the large, record-specific deviation that per-example likelihood-ratio tests pick up, so low-FPR leakage should concentrate on atypical members.

### 4.2 Majority-class anchoring

MCE and HCE rank constituents by their confidence in the *majority-vote class*. For a typical member the owner usually agrees with the majority and is the most confident, so MCE tends to remove it, as intended. For an atypical member the majority class is the wrong one from the owner's point of view, and the owner is the *least* confident constituent. MCE then never removes it. It removes the most confident dissenter instead, which raises the owner's weight from 1/E to 1/(E − 1) and pushes the release further toward the memorised label.

HCE multiplies the same score by 1 + ECE_i. Constituents trained on equal-sized random partitions have similar calibration errors, so the multiplier rarely changes which one is dropped, and HCE should behave like MCE.

CDE and KLD drop the constituent that deviates most from consensus in either direction. For an atypical member that is usually the owner. TME drops both the most and least confident constituent, so it catches the owner in both cases.

### 4.3 Predictions

The account makes three predictions, which can be checked with the owner identities the experiment records:

**P1.** MCE and HCE remove the owner of atypical members less often than chance (1/E), and the owner of typical members much more often than chance.

**P2.** CDE, KLD and TME usually remove the owner of atypical members.

**P3.** Under Mean, atypical members account for a disproportionate share of low-FPR LiRA detections. MCE increases their exposure, and CDE, KLD and TME reduce it.

The account also implies a cost. Rules that remove the owner of atypical members remove the constituent holding the minority-pattern signal. They should therefore lose a little predictive accuracy on genuinely atypical non-members, which fits the small utility losses of CDE and KLD.

### 4.4 The granularity channel of exact exclusion

A forest of T fully grown trees almost always outputs multiples of 1/T. A mean over E constituents therefore lies on multiples of 1/(ET), and a mean over E − 1 constituents on multiples of 1/((E − 1)T). The oracle averages E − 1 constituents for members and E for non-members, so the arithmetic form of the output reveals membership whatever its value. An attacker who simulates the defense on shadows can learn this lattice.

Coarsening the output beyond 1/((E − 1)T) − 1/(ET) closes the channel. This is a concrete case of the warning by Tang et al. (2022) that constituent selection must not be observable.

### 4.5 A stylised quantification

A simple model puts a number on anchoring. Take an atypical member with y = 1 whose owner outputs p_o close to 1, while the E − 1 non-owners output p_j with sum S and mean μ < 0.5, so the majority class is 0. Under Mean, a = (p_o + S)/E. MCE drops the non-owner most confident in class 0, the one with the smallest probability p_(1), and releases (p_o + S − p_(1))/(E − 1). A line of algebra (Supplement S6) gives

a_MCE − a_Mean = (a_Mean − p_(1)) / (E − 1) > 0,

so MCE always moves an atypical member's release toward its true label.

A non-member with the same features has no owner, and the same calculation applies to it. To first order, the member–non-member gap is (p_o − μ)/E under Mean and (p_o − μ)/(E − 1) under MCE. MCE therefore scales the gap for atypical records by E/(E − 1): 25% at E = 5, 50% at E = 3 and 11% at E = 10. Deviation-based rules remove the owner, so the gap shrinks toward zero.

The model predicts that MCE's excess low-FPR leakage should shrink as E grows. We derived it after seeing the ensemble-size results, so the agreement in Section 5.5 is a consistency check, not an independent confirmation. The model ignores correlation between constituents, the discreteness of forest outputs and the logit transform in LiRA, so it explains direction and rough size only.
