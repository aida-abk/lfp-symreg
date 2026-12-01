# Research Log: LFP Dynamics via Sparse Equation Discovery

**June 1 – August 4, 2026**

| | |
|---|---|
| **Researcher** | Aida Abkenova |
| **Lab** | Desrochers Lab, Carney Institute for Brain Science, Brown University |
| **Program** | Carney Quantitative Scholars Award (CQSA), 2026 cohort |
| **Mentors** | Defne Buyukyazgan, Jason Ritt, Prof. Theresa M. Desrochers |
| **Poster** | August 4, 2026 ([poster.pdf](poster.pdf)) |

**Research question.** Can a small set of differential equations describe how a
cortical local field potential (LFP) evolves over time? The project applies
SINDy (sparse identification of nonlinear dynamics, via PySINDy) to LFPs
recorded from macaque lateral prefrontal cortex during a no-report sequence
viewing task. Equations are learned on one set of trials and tested on held-out
trials.

---

## Project background

### Goals (from the project brief)

1. Bin ERP (average voltage) and LFP power time series by task condition.
   Discover models on a set of trials, then validate on held-out data within
   modality, session and channel (or a collection of channels).
   - Decide which PySINDy options (differentiation, feature library) suit the
     data, and at what level the data should be binned.
   - Decide whether one channel is enough or whether to aggregate channels
     (e.g. train on principal components).
   - Agree on performance metrics.
   - Start with the simplest conditions (fixation, habituation). Task events
     act as perturbations, i.e. extra inputs to f(·).
2. Once simple cases work, move to train/test splits across experimental
   conditions and modalities (spikes, LFP, fMRI CBV).

### Task: Sequence Viewing

- Monkeys passively view four-item image sequences.
- Sequence types:
  - **Standard** (AAAB or AAAA)
  - **New Items, same rule** (NI, e.g. GGGF)
  - **Rule Deviant** (RD, e.g. GGGG)
- Timing templates:
  - Sequence length: short 1.1 s, medium 1.7 s, long 2.3 s, deviant 1.7 s
  - Image duration: 0.1, 0.2 or 0.3 s
- A run is built from:
  - a habituation block
  - fixation blocks
  - standard-sequence blocks interleaved with NI and RD sequences
- Fixation trials are the simplest condition and became the main target.

### Preprocessing pipeline (MATLAB, from the June 4 code demo)

1. `align_dataLFP`: aligns the neural recording with run timing. The display
   and recording computers never run perfectly in sync.
2. `preproc_pre_epoch()`: builds a data structure with the channel list,
   sessions per channel list, and one time series per channel per block. A
   recording has 16, 32 or 64 channels.
3. Signal cleaning. This step assumes each channel is a sum of sinusoids below
   250 Hz.
   - Chebyshev type I filter
   - downsample to 500 Hz
   - line-noise removal at 60 Hz with adaptive harmonics
   - bad-channel rejection using MAD
   - common average reference (`apply_CAR.m`: subtract the grand mean across
     channels, within and across runs)
4. `make_trial_data_sequenceLFPv02` builds the trial data structure. It needs
   the behavioral table.

### Data

- Monkey **Buzz**, session **11.06**.
- Files:
  - `.ns2` holds the aligned LFP.
  - `.nev` holds the raw multiunit data.
  - `units_b_patterseg_1106` holds spike times and unit identities.
- Working file: `trialdata_v03.mat`, which has 32 channels and 1,550 trials.

---

## Week 1 (June 1–5): Orientation and literature

**Objective:** understand the research problem, the signals and the candidate
methods.

### Monday, June 1

**Did**

- Met with Prof. Desrochers, Defne and Jason to settle first steps. We
  identified criteria for candidate packages and models.
- First CQSA cohort meeting.
- Signed the lab compact.
- Read the *LFP dynamics Project* brief.

**Big-group meeting notes (from the project document)**

- Start with spikes and LFP. Spikes must be converted to firing rates, and how
  to compute firing rates isn't obvious.
- A variational autoencoder was suggested.
- Derivative-based SINDy vs. integral SINDy: integration reduces noise by
  averaging.
- Logistics:
  - mid-term check-in with Theresa
  - weekly check-ins with Jason, Defne and me
  - poster on August 4

**Read**

- Brunton, Proctor & Kutz (2016), *Discovering governing equations from data by
  sparse identification of nonlinear dynamical systems*, PNAS 113(15).
- PySINDy docs: *An introduction to SINDy*.

**Open questions**

- How do sparsity-promoting algorithms work, and why are they good at
  recovering equations? How do they differ from symbolic regression?
- Why use SINDy specifically?
- How do LFP and spikes relate, and what does the LFP reflect?
- What is the information-theory point Defne raised?
- What is compressed sensing?
- Does "channel" just mean a recording site?

### Tuesday, June 2

**Objective:** start reading the literature and clarify the problem.

**Did**

- Listed unfamiliar terms and worked through LFP and spike basics.
- Watched *PySINDy: A Python Library for Model Discovery*.
- Watched *AIMI Grand Rounds: Crafting Machine Learning Models for Neuroscience
  Discovery* (Kilian Pohl).

**Read**

- Brunton et al. (2016), finished.
- Buzsáki, Anastassiou & Koch (2012), *The origin of extracellular fields and
  currents: EEG, ECoG, LFP and spikes*, Nat Rev Neurosci 13(6).

**Open questions**

- Which LFP frequency bands do we measure?

### Wednesday, June 3

**Objective:** start surveying existing packages.

**Did**

- Finished the background readings from the project brief.
- Went through the "Related packages" section of the PySINDy docs.
- Began the package search and found SciML, DeepMoD and DeepSR.
- Started the *Candidate Packages* document.

**Read**

- Logothetis (2008), *What we can do and what we cannot do with fMRI*, Nature.
- Magri et al. (2012), *The amplitude and timing of the BOLD signal reflects
  the relationship between LFP power at different frequencies*, J Neurosci
  32(4).
- de Silva et al. (2020), *PySINDy: A Python package for the sparse
  identification of nonlinear dynamics from data*, arXiv:2004.08424.
- *Universal Differential Equations as a Common Modeling Language for
  Neuroscience*, arXiv:2403.14510.

**Open questions**

- Why is BOLD more strongly related to LFP than to spikes?
- Why does PySINDy use sequentially thresholded least squares (STLSQ)?
- SciML: what is a mechanistic model, how does it differ from a heuristic one,
  and which does neuroscience usually rely on?
- How widely used and supported is the UDE formalism today?

### Thursday, June 4

**Did**

- Code walkthrough with Defne (see *Preprocessing pipeline* above). I got
  access to the LFP processing code (`defnebu/LFP_analysis`, branch
  `refactor_preprocessing`).
- Requested access to the Desrochers Lab Carney condo.
- Found more candidate packages: AI-Feynman, PyKAN, MultKAN.

**Takeaways from the code demo**

- Fixation blocks are recorded and are the simplest condition, so they're
  probably the right place to start.
- Only the data structure needs converting to Python, not the whole
  preprocessing pipeline.
- Defne's advice on synthetic LFP was to be "very aggressive on sparsity".
- Many preprocessing scripts assume one session and have hard-coded paths.
  Watch for this.
- Action plan:
  - study the code through Wednesday, then check in with Defne and schedule a
    meeting with Prof. Desrochers
  - next week, decide on the feature (mean voltage vs. power) and ask Jason
    what he used
  - document every choice made in each function

**Read**

- *Discovering equations from data: symbolic regression in dynamical systems*,
  arXiv:2508.20257. It uses synthetic data and scores methods on structural
  form recovery and on goodness of fit against a random-forest baseline.
- Benuskova & Kasabov (2008), *Modeling brain dynamics using computational
  neurogenetic approach*, Cogn Neurodyn 2(4).
- Miyazaki et al. (2023), *Application of the symbolic regression program
  AI-Feynman to psychology*, Front Artif Intell 6.

**Open questions**

- Why did the project switch from PySR to PySINDy?
- What does "promote sparsity aggressively" mean, and what does it trade off?

### Friday, June 5

**Did**

- Check-in with Jason:
  - We discussed PySR vs. PySINDy. The switch happened because the problem
    definition changed: PySINDy fits dynamics (state → derivative), while
    PySR fits a general input → output function.
  - We went through arXiv:2508.20257 and why its comparison doesn't answer our
    question, using the definition of a dynamical system.
  - I said I'd still like to test more than one package before committing.
- Walked through the MATLAB preprocessing code.

**Read**

- Bica et al. (2025), *Learning image-derived PDE-phenotypes from fMRI data*,
  Brain Inform 12(1).

**Open questions**

- What constraints does the LFP data format impose?

### Week 1 reflection

This week clarified what counts as a research problem and covered both the
literature on equation discovery and the regression approaches available. I can
see why PySINDy was chosen as the most promising package, but I still want to
test alternatives before committing.

**Goals for Week 2**

- Get comfortable with the preprocessing pipeline.
- Configure and test PySINDy.
- Finalize the candidate package list and choose an approach.

---

## Week 2 (June 8–12): Choosing methods and learning PySINDy

### Monday, June 8

**Did**

- Started Steve Brunton's course on sparsity and compression (*Data-Driven
  Science and Engineering*).
- Watched *The Anatomy of a Dynamical System*.
- Following the conversation with Jason, split the candidate packages into two
  problem classes:
  - **Problem A: state trajectories → ODE.** PySINDy, WSINDy, SciML/UDEs,
    ODEFormer, and PySR in dynamical mode.
  - **Problem B: input–output pairs → function.** GPLearn, AI-Feynman,
    PyKAN/MultKAN, and PySR in default mode.
- Finished the comparison table in *Candidate Packages*.

**Read**

- *Nonparametrically estimating dynamic bivariate correlation using visibility
  graph algorithm*, arXiv:1710.07679.
- Kaheman, Kutz & Brunton (2020), *SINDy-PI: A robust algorithm for parallel
  implicit sparse identification of nonlinear dynamics*, arXiv:2004.02322.
- Champion, Lusch, Kutz & Brunton (2019), *Data-driven discovery of coordinates
  and governing equations*, PNAS 116(45).

### Tuesday, June 9

**Objective:** decide which methods to test.

**Did**

- Added Deep Symbolic Regression and ARGOS (automated regression for governing
  equations) to the comparison table.
- **Decision:** test only PySINDy and PySR initially.
- Installed PySINDy and PySR in one environment.
- Started the PySINDy tutorial.

**Read**

- Petersen et al. (2019), *Deep symbolic regression: Recovering mathematical
  expressions from data via risk-seeking policy gradients*, arXiv:1912.04871.

### Wednesday, June 10

**Did**

- Check-in with Defne:
  - PySR may need a column-vector setup that conflicts with its optimizer.
    Look for GitHub projects that apply PySR to similar data.
  - Confirmed that only the data structure needs translating, not the
    preprocessing pipeline.
- Worked through the tutorial notebook on simulated LFP
  (`simulate_LFP_dynamics.ipynb`).
- Watched *Sparsity and the L1 Norm*.

**From Defne's notes:** Defne went over how fixation-trial data should be
binned and which parts of the MATLAB structure need converting to Python. Defne
also shared the toy SINDy notebook, granted code permissions, and named the
directories I must not write to. Separately, Defne debugged the scripts that
build the neural and condition data structure and generated a trial-data
structure in `~/pSEQ…`.

### Thursday, June 11

**Did**

- Compared PySINDy differentiation methods on simulated data.
- Finished the PySINDy tutorial.
- Requested to be added to `ccv-tdesroch`.

**Read**

- SMU Data Science Review article: an MLP does dimensionality reduction first,
  then its per-variable predictions go to PySR to recover symbolic
  relationships. The MLP was needed because PySR doesn't scale well.
- *Kozax: Flexible and Scalable Genetic Programming in JAX*, arXiv:2502.03047.
  Kozax represents expression trees as matrices so that the fitness of every
  candidate is evaluated in parallel on a GPU.

### Friday, June 12

**Did**

- First Desrochers Lab meeting.
- Second CQSA cohort meeting. Notes:
  - NumPy-based tools can load `.mat` files directly.
  - Consider delay embeddings as input to PySR.

### Week 2 reflection

Delays in getting Oscar (HPC) access slowed progress, but the time went into
learning PySINDy and PySR in practice.

---

## Week 3 (June 15–19): First contact with the data

### Monday, June 15

**Did**

- Got access to `ccv-tdesroch`.
- Tried to create an environment in `/oscar/data/tdesroch/dbuyukya/envs`. I
  didn't have permission, so I'll use my own directory.
- Inspected `pSEQ_preproc_results`.

**Open questions (data structure)**

- What is the `rewardTimes` cell?
- Are `seqNum` and `seqPos` in the behavioral table the sequence number and the
  position within the sequence?
- Why is the LFP field in `preproc_channelList` a 1×10 cell, and what do the
  entries represent?
- In the trial-data `.mat` file, how does the behavioral table differ from the
  behavioral trial table?

### Tuesday, June 16

**Did**

- Set up the environment at `/oscar/data/tdesroch/dbuyukya/symreg_env`.
- I had no write permission in `AidaSINDyProject`, so I created
  `AidaCarneyProject`.
- Check-in with Jason:
  - We discussed filtering methods and their trade-offs.
  - With only one channel as input, delay embedding is necessary. Sliding
    Fourier transforms and spectrograms are alternatives. Check whether
    PySINDy has a built-in option.
  - **Decision:** for now, use the filtered LFP from a single channel to get
    the pipeline working. Multi-channel input and power bands come later.
- Visualized LFP from `trialdata_v03.mat`:
  - all 32 channels overlaid
  - each channel separately for the first of 1,550 trials
  - low-pass vs. high-pass filtering at 2 Hz on cell (1,1)
  - *(Figures are in the original log.)*
- Found a Python package that reads `.mat` files.

**Open questions**

- Is 1,550 the number of trials?

### Wednesday, June 17

**Did**

- Quick Zoom with Defne. During each session the experimenter noted extreme
  animal behavior, and I can choose to reject those trials manually.
- Cohort meeting. I was advised to get:
  - the channel map, since channels may be groupable
  - good/bad-channel metadata
  - impedance values
- Set up GitHub to sync Oscar with my laptop:
  [aida-abk/lfp-symreg](https://github.com/aida-abk/lfp-symreg).

**Read**

- *Takens' embedding theorem* (interactive explainer, verzep.github.io).
- *Takens' embedding theorem for non-mathematicians* (Medium).

**Open questions**

- What units is the LFP in?
- Does PySINDy have a built-in way to build delay embeddings?

### Thursday, June 18

**Did**

- Loaded the MATLAB LFP data directly in Python, without converting to `.npz`.
- Built a first pipeline: delay-embed the whole trial sequence and fit
  PySINDy.
  - Swept the number of delays and checked the effect on variability and on
    term count.
  - Test R² was negative, so the parameters need tuning.
- Since the analysis uses one channel, compared channels with each other
  (correlation matrices; figures are in the original log).

### Week 3 reflection

The basic PySINDy pipeline is in place.

**Goals for Week 4**

- Select fixation trials only.
- Tune the parameters.
- Set up PySR.

---

## Week 4 (June 22–26): Tuning and first equations

### Monday, June 22

**Did**

- Ran a sweep on all trials to find the best combination of:
  - number of delays
  - downsampling rate
  - low-pass cutoff
  - normalization
  - STLSQ threshold
  - polynomial degree
  - smoothing window
- **Finding:** more delays → more terms → worse test R².
- Equation from fitting PySINDy on all trials:

  ```
  (x0)' =  304.235 x0 − 507.393 x1 + 369.538 x2 − 280.789 x3 + 149.457 x4 − 41.609 x5
  (x1)' =  124.870 x0 +   0.700 x1 − 125.968 x2 +   0.409 x3
  (x2)' =  125.135 x1 − 125.133 x3
  (x3)' =  124.906 x2 +   0.705 x3 − 126.051 x4 +   0.456 x5
  (x4)' =   −0.330 x2 + 125.809 x3 −   0.646 x4 − 124.839 x5
  (x5)' =   41.692 x0 − 149.693 x1 + 281.220 x2 − 370.189 x3 + 508.025 x4 − 304.490 x5
  ```

- Split the LFP into fixation and non-fixation trials.

### Tuesday, June 23

**Did**

- Built a correlation matrix for fixation trials only. Channel similarity is
  much lower than across all trials.
- Without fixing the low-pass cutoff, the best configuration used a 10 Hz
  cutoff: test R² = 0.9823, 4 delays, delay 1, downsample 10, z-score,
  threshold 0.05, degree 1, no smoothing, 14 terms.
- 10 Hz is too aggressive, so I switched to a fourth-order zero-phase
  Butterworth low-pass at **80 Hz**. Best: test R² = 0.9735, 6 delays, delay 1,
  downsample 2, z-score, threshold 0.05, degree 1, no smoothing, 24 terms.
- Added derivative R² and RMSE to the evaluation, with these settings:
  - 6 delays
  - 1-sample (4 ms) spacing
  - degree 1
  - threshold 0.2
  - result: test R² = 0.9735, test RMSE = 12.93, 20 nonzero terms

**Open questions**

- What other measures of model fit are available?

### Wednesday, June 24

**Did**

- Cohort meeting.
- Computed eigenvalues of the fitted linear systems for fixation and all
  trials.
- Check-in with Jason. The process is branching and guided by educated
  guesses:
  - **Step 1:** fit a forward-horizon prediction model with all eigenvalues
    negative (stable). This may cost R², but the goal is to understand PySINDy.
  - **Step 2:** once a stable linear model exists, explore:
    - Branch 1: polynomial order
    - Branch 2: how many samples back and how many delays
    - Branch 3: if I won't assume a forcing equation, treat the system as
      possibly chaotic. Low-order polynomials can blow up in finite time, so
      the coefficients matter.
  - Make low-pass cutoff changes in steps.
  - To simulate: use the first n samples as the initial condition and solve
    forward.
  - If eigenvalues are negative, inspect the trajectory shape. Does any
    forecaster work? Compare with the autocorrelation time.
  - Consider a latent stochastic forcing I(t), e.g. an OU process (low-pass
    noise) or Poisson forcing. How can stochasticity be built into PySINDy?

### Thursday, June 25

**Did**

- Group check-in with Defne and Jason.

**Read**

- Schmidt & Lipson (2009), *Distilling free-form natural laws from experimental
  data*, Science 324.

### Friday, June 26

**Did**

- Confirmed that the simulation code uses PySINDy's built-in `simulate()`
  (LSODA, rtol 1e-8, atol 1e-10), starting from one full delay vector.
  Re-implemented it with SciPy's solver: the trajectories are identical, so the
  integrator isn't the issue.
- Loaded the behavioral table and checked the `goodFix` column (whether the
  monkey held fixation). Only **37 of 50** fixation trials are good, which is a
  substantial reduction.

### Week 4 reflection

Regrouped with Defne and Jason and set the plan for the next week.

---

## Week 5 (June 29 – July 5): Systematic parameter sweep

**Objective:** decide whether PySINDy can produce meaningful results. If not,
decide whether to keep investigating or move on to PySR.

### Monday, June 29

**Did**

- Restructured the code to be more modular.
- Added a Lorenz-system mode with known ground truth, as a diagnostic for the
  pipeline.
- Designed a full sweep, totalling **8,640** model–horizon combinations:
  - polynomial degree: 1, 2, 3
  - low-pass cutoff: 35, 50, 65, 80 Hz
  - STLSQ threshold: 0.001, 0.01, 0.05, 0.1, 0.2
  - number of delays: 2, 4, 6, 8
  - delay spacing: 1, 2, 5 samples
  - derivative smoothing window: 0, 5, 9 samples
  - simulation horizon: 0.5, 1, 2, 4 s

### Tuesday, June 30

**Did**

- Estimated about 60 hours for the full sweep, which is too long.
- Meeting with Jason:
  - Narrowed the sweep to **216 configurations**.
  - Check the Nyquist-related processing.
  - Delay count and delay spacing can be combined into one grid.
- Ran the 216-configuration sweep overnight:
  - degree: 1, 2, 3
  - low-pass: 35, 80 Hz
  - threshold: fixed at 0.1
  - delays: 2, 4, 6, 8
  - spacing: 1, 2, 5
  - smoothing: 0, 5, 9

### Wednesday, July 1

**Did**

- Simulated all 216 equations (about 6 hours).
- Check-in with Jason, inspecting the sweep for patterns:
  - At 35 Hz, smoothing seems to have no effect. To test this: compute the
    mean over each block of 9 smoothing variants, subtract it from each,
    square, average, and take the maximum.
  - Use a more aggressive STLSQ threshold for higher-order equations.
  - Add a term-utilization column and RMSE.
  - For the methods section, show that ad-hoc choices don't substantially
    change the results.
  - Very large numbers of terms become an ODE-integration problem.
  - Targeted search: take the worst case and see how changing the threshold
    affects it.
  - Information theory: with enough data, overfitting is always possible.

### Thursday, July 2

**Did**

- Defne recommended a cortical-layer estimation paper: Mendoza-Halliday et al.
  (2024), *A ubiquitous spectrolaminar motif of LFP power across the primate
  cortex*, Nat Neurosci 27.
- Prepared preliminary statistical and visual analysis of the sweep for the
  group check-in (*LFP SymReg: Parameter Sweep* dashboard and *Group Check-in*
  slides).
- Next steps agreed at the meeting:
  - Rerun with RMSE and a much higher STLSQ threshold.
  - Run odd degrees 1–7.
  - Use global z-scoring, with held-out trials excluded to prevent leakage.
  - Review the PySINDy optimizer.
  - Find out whether and how I can use the Carney condo.

### Sunday, July 5

**Did**

- Reran the 216 sweep with threshold **100** instead of 0.1. Performance
  didn't change significantly.

### Week 5 reflection

The first sweep showed how PySINDy behaves and how each parameter shapes the
equations and simulations. Next: refine the tuning by mid-week and decide
whether to continue with PySINDy.

---

## Week 6 (July 6–10): Thresholds, normalization and optimizers

### Monday, July 6

**Did**

- Reran the 216 sweep with threshold **1,000**.
- Checked memory use (MaxRSS) and changed the Oscar configuration to run 32
  tasks in parallel instead of 12, which halved run time.
- Ran odd degrees 1–7 with an aggressive threshold. It failed.

### Tuesday, July 7

**Did**

- Inspected the threshold-1,000 results.
- Diagnosed why degrees 5–7 couldn't run.
- Restructured the sweep analysis.
- Ran the sweep with a Fourier feature library.

### Wednesday, July 8

**Did**

- Added global z-scoring with threshold 0.1.
- Added a 35 Hz low-passed signal sampled at 250 Hz, to compare against the
  80 Hz version.
- Simulation plots now show the raw signal alongside the simulation.
- *(From commits)* First PySR test run ("testing the waters").

### Thursday, July 9

**Did**

- Ran threshold **10,000** and analysed results threshold by threshold.
- Added a *Sweep History* tab recording which sweeps ran and whether they
  succeeded.
- Made slides for the group meeting with Prof. Desrochers
  (*20260709_Intermediate_Results*).
- Degrees 5 and 7 failed again.
- *(From commits)*
  - Started a ridge-alpha sweep.
  - Fixed the trial count (132 → 128).
  - Fixed an SR3 parameter error.

### Friday, July 10

**Did**

- Ran degrees 5 and 7 successfully, after adding memory requests to the batch
  jobs.
- Ran a sweep with the **SR3** optimizer.
- *(From commits)* Thresholds of 20,000 and 50,000 for degrees 2, 3, 5 and 7.
  Added scripts to compare degrees, normalizations and thresholds.
- Check-in with Jason to clarify next steps.

---

## Week 7 (July 13–17): High-degree models and windowed simulation ⟲ Reconstructed

### Monday, July 13

- Ran a degree-9 sweep at thresholds of 1k, 10k, 20k and 50k, fixed a degree-9
  bug, and simulated the results.
- Added a normalization validation script (`validate_config4_normalization.py`).

### Tuesday, July 14

- Check-in with Defne and Jason. *(Discussion not recorded; please fill in.)*
- Introduced a **sliding 2-second simulation window**: simulations restart
  from measured states every 2 s, instead of one free run over the whole
  trial. Got partial results for degrees 2, 3, 5 and 7.
- Ran a z-scored threshold smoke test with `normalize_columns=False` and a
  mini-sweep with global z-scoring and `normalize_columns=False`.
- Hit out-of-memory errors and saved intermediate results.
- Tested removing ridge regularization (alpha = 0) and extracted the resulting
  equations ("the effect of no alpha").

### Wednesday, July 15

- Re-anchored the 2-second simulation windows and added zoomed-in 2 s plots.
- Cleaned up the outputs, Slurm and scripts folders. Archived the superseded
  job files (216-threshold, degrees 5–7, normalization pilot).

### Thursday–Friday, July 16–17

- Exported figures as SVG.
- **July 17: presented intermediate results.** *(Audience and feedback not
  recorded; please fill in.)*

---

## Week 8 (July 20–24): Ridge regularization and PySINDy defaults ⟲ Reconstructed

### Tuesday, July 21

- Visualized the ridge-alpha sweep results (three rounds of plots).
- Probed sub-threshold coefficients at alpha = 0
  (`probe_alpha0_subthreshold.py`).

### Wednesday, July 22

- Check-in with Defne and Jason. *(Discussion not recorded; please fill in.)*
- Ran alpha sweeps on selected configurations, with and without z-scoring
  (v4–v6).
- Fixed a simulation-window bug in `models/validation.py`.
- Added small-multiple plots and fit diagnostics for the selected-configuration
  results.

### Thursday, July 23

- Probed how ridge alpha, column normalization (`normalize_columns`) and
  z-scoring interact, using scenario-based probe scripts. Added an equation
  inspector.

---

## Week 9 (July 27–31): Auditing PySINDy and moving beyond plain SINDy ⟲ Reconstructed

### Tuesday, July 28

- **PySINDy source audit.** Wrote probe scripts that trace what the library
  does at each stage ([pysindy_internals.md](pysindy_internals.md)). The main
  findings:
  - Derivatives and library features are computed per trajectory (per trial).
  - The feature library is built from the *smoothed* signal.
  - `unbias=True` (the default) discards the ridge penalty from the final
    coefficients. Alpha selects which terms survive but doesn't set their
    values.
  - The surviving sub-threshold coefficients come from `normalize_columns`,
    not from `unbias`.
  - `threshold` doesn't mean the same thing across optimizers.
  - `model.score()` reports derivative R², not trajectory accuracy. This
    explains how fits with R² ≈ 0.97 can still simulate poorly.
- Studied the deep delay autoencoder reference implementation
  (`josephbakarji/deep-delay-autoencoder`). Its pipeline:
  1. scalar trace x(t)
  2. Hankel/delay embedding (as in `models/sindy.py`)
  3. optional SVD of the Hankel matrix (HAVOK-style)
  4. dense encoder → latent state z
  5. SINDy polynomial layer in z (coefficients plus a binary mask)
  6. decoder back to delay space
  *(The original log dates this "Tuesday, July 22"; the commit history places
  it in this week.)*

### Wednesday, July 29

- First autoencoder (AE-SINDy) run. Added a learning-curve script.

### Thursday, July 30

- First AE-SINDy results. Simulated 8- and 12-delay models.
- Added a **HAVOK baseline** (`models/havok.py`) with a Slurm array job.
- Added a forecast-skill metric (`models/forecast_metrics.py`).
- Set up a PyTorch smoke test and fixed dependency versions for the AE-SINDy
  environment.

### Friday, July 31

- Moved to the TensorFlow reference AE-SINDy on Oscar and fixed TensorFlow and
  pandas version problems (`setup_oscar.sh`).
- Added global scaling and a SINDy call inside the AE pipeline.
- Added trial types and changed the threshold.
- Smoke-test analysis covered:
  - forecast skill
  - the HAVOK baseline and HAVOK mode probe
  - learning curves
  - derivative-noise analysis

---

## Week 10 (August 1–4): AE-SINDy grid and poster ⟲ Reconstructed

### Saturday, August 1

- Ran AE-SINDy with polynomial degrees 1, 2 and 3.
- Rescored saved models and compared forecast traces across runs.
- Restructured the AE-SINDy scripts and merged results.

### Sunday, August 2

- Tested different latent and input dimensions (delays 3–20).
- Added a unified scorer and an archived train/test split, so every model is
  scored on the same held-out trials.
- Increased training samples. Ran a grid over input dimension (4, 8, 12, 16)
  and analysed horizons for the 4-delay model.

### Monday, August 3

- Ran longer training.
- Swept the AE-SINDy sparsity threshold (latent dimensions 4 and 8;
  thresholds 3, 5, 8 and 12).
- Cleaned up `scripts/aesindy/run_lfp.py`.

### Tuesday, August 4

- **Poster presentation:** *Seeking dynamical models of cortical local field
  potentials via machine learning* (Abkenova, Buyukyazgan, Conen, Ritt,
  Desrochers).

---

## Summary of key decisions

| Date | Decision | Reason |
|---|---|---|
| June 5 | PySINDy is the primary tool, but alternatives are still worth testing | The problem is dynamical (state → derivative), not a general input → output function |
| June 8–9 | Test only PySINDy and PySR initially | The comparison table showed they cover Problem A and B best |
| June 10 | Translate only the data structure to Python | The MATLAB preprocessing is maintained by the lab |
| June 16 | One filtered channel, delay-embedded | Get the pipeline working first; multi-channel input and power bands later |
| June 22 | Fixation trials only | The simplest condition, with no task perturbation |
| June 23 | 80 Hz low-pass instead of 10 Hz | 10 Hz removes too much of the signal |
| June 24 | Aim first for a stable linear model | Understand PySINDy before adding nonlinearity |
| June 26 | Keep only `goodFix` trials (37 of 50) | Exclude trials where fixation broke |
| June 30 | Cut the sweep from 8,640 to 216 configurations | The full sweep would take about 60 hours |
| July 2 | Global z-scoring with held-out trials excluded | Prevent leakage from test trials |
| July 14 | Sliding 2 s simulation windows | Separate short-term accuracy from long-run drift |
| July 28 | Audit PySINDy internals | Defaults (unbias, normalize_columns, score) were driving results |
| July 29–30 | Add HAVOK and AE-SINDy | Test whether learned coordinates help where raw delays didn't |

## Final findings (from the README and poster)

- About **2,000 SINDy configurations** were evaluated on held-out trials (75/25
  split), each integrated forward from the first state of a held-out trial.
- The recovered models fall into three types:
  1. fixed-frequency, fixed-amplitude oscillators
  2. weakly nonlinear models with a stable dominant frequency
  3. unstable, diverging models
- Across hyperparameters the dominant rhythm persists, but the nonlinear
  structure doesn't.
- The number of delay coordinates caps how many oscillation frequencies a model
  can express. This explains much of the variation between configurations.
- On held-out trials, forecast correlation drops to about zero within a few
  hundred milliseconds. No model (SINDy, HAVOK or AE-SINDy) clearly beats the
  persistence baseline.

## Open questions carried forward

- Was a hardware or earlier high-pass filter applied to the recordings?
- Which amplitude normalization is appropriate, and relative to what reference?
- How should practical divergence be defined (error scale and persistence
  time)?
- Which summaries should rank models, and what failure fraction disqualifies
  one?
- Would multi-channel input, LFP power bands, or explicit stochastic forcing
  help where single-channel deterministic models don't?

## Reading list

**Methods: SINDy and equation discovery**

- Brunton, Proctor & Kutz (2016). *Discovering governing equations from data by
  sparse identification of nonlinear dynamical systems.* PNAS 113(15).
- de Silva et al. (2020). *PySINDy: A Python package for the sparse
  identification of nonlinear dynamics from data.* arXiv:2004.08424.
- Kaheman, Kutz & Brunton (2020). *SINDy-PI.* arXiv:2004.02322.
- Champion, Lusch, Kutz & Brunton (2019). *Data-driven discovery of coordinates
  and governing equations.* PNAS 116(45).
- Petersen et al. (2019). *Deep symbolic regression.* arXiv:1912.04871.
- Schmidt & Lipson (2009). *Distilling free-form natural laws from experimental
  data.* Science 324.
- *Discovering equations from data: symbolic regression in dynamical systems.*
  arXiv:2508.20257.
- *Kozax: Flexible and scalable genetic programming in JAX.* arXiv:2502.03047.
- *Universal differential equations as a common modeling language for
  neuroscience.* arXiv:2403.14510.
- Miyazaki et al. (2023). *Application of AI-Feynman to psychology.* Front
  Artif Intell 6.
- Bakarji et al. *Deep delay autoencoders.* arXiv:2201.05136.

**Neuroscience: signals**

- Buzsáki, Anastassiou & Koch (2012). *The origin of extracellular fields and
  currents.* Nat Rev Neurosci 13(6).
- Logothetis (2008). *What we can do and what we cannot do with fMRI.* Nature.
- Magri et al. (2012). *BOLD amplitude and timing reflect LFP power at
  different frequencies.* J Neurosci 32(4).
- Mendoza-Halliday et al. (2024). *A ubiquitous spectrolaminar motif of LFP
  power across the primate cortex.* Nat Neurosci 27.
- Benuskova & Kasabov (2008). *Modeling brain dynamics using computational
  neurogenetic approach.* Cogn Neurodyn 2(4).
- Bica et al. (2025). *Learning image-derived PDE-phenotypes from fMRI data.*
  Brain Inform 12(1).

**Other**

- *Nonparametrically estimating dynamic bivariate correlation using visibility
  graph algorithm.* arXiv:1710.07679.
- Takens' embedding theorem explainers (verzep.github.io; Medium).
- Brunton, *Data-Driven Science and Engineering* lecture series (sparsity, L1
  norm, dynamical systems).
