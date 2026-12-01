# Rejecting invalid BSSVS rate matrices in discrete phylogeography

Branch `bssvs-connectivity-guard`, based on the v1.6.4 release (commit `fbab143`, BEAST 2.7.x).

This branch makes `AncestralStateTreeLikelihood` return a log likelihood of −∞ when the
BSSVS rate indicators of an `SVSGeneralSubstitutionModel` give a rate matrix in which some
location cannot reach some other location, or one that is numerically ill-conditioned. The MCMC
then never accepts such a state. This is what BEAST 1 / BEAST X already do. BEAST_CLASSIC had
ported the code for it, but nothing called it.

XML files do not need to change: the check is on by default and can be switched off with
`rejectInvalidRateMatrix="false"` on the `AncestralStateTreeLikelihood`.

A second commit fixes a separate bug in the same class, found while testing the first (section
2.4): the root partials were not stored and restored, so after a rejected proposal the root
state of a logged tree was drawn from the **rejected** proposal's root partials. When those were
NaN the root silently fell back to state 0 (`Please report error to Marc`); when they were finite
the root was silently drawn from the wrong distribution. In the test below, 6.8–8.2% of logged
trees had a different root because of this. The silent fallback to state 0 is also removed.

---

## 1. The problem

### Symptom

Discrete phylogeography analyses built with BEAUti's defaults, using an **asymmetric** rate
matrix with BSSVS, crash part-way through the run:

```
java.lang.Error: randomChoiceUnnormalized falls through -- negative components in input distribution?
    at beast.base.util.Randomizer.randomChoicePDF
    at beastclassic.evolution.likelihood.AncestralStateTreeLikelihood.drawChoice
    at beastclassic.evolution.likelihood.AncestralStateTreeLikelihood.traverseSample
    ...
    at beastclassic.evolution.likelihood.AncestralStateTreeLikelihood.redrawAncestralStates
    at beastclassic.evolution.likelihood.AncestralStateTreeLikelihood.getStatesForNode
    at beastclassic.evolution.tree.TreeWithTraitLogger.toNewick
```

When the same failure happens at the root, it is caught. BEAST prints `Please report error to Marc`
and silently sets the root state to state 0, so the logged tree carries a wrong root location.
(Most root errors turned out to have a different cause, stale root partials; see section 2.4.)
When it happens at an internal node, there is no try/catch and BEAST stops. The JVM may stay
alive afterwards, so a cluster job keeps "running" without sampling.

In a 100-taxon, 7-location dataset run with the BEAUti XML unchanged, 3 of 5 runs of 10M states
crashed. After recoding some states and dropping a 1-tip location, 4 of 5 crashed.

### Cause

`AncestralStateTreeLikelihood.traverseSample()` draws each node's state from
`P(parent state → state) × partial likelihood of the node`. If all of these products are 0,
there is nothing to draw from.

With asymmetric rates, BSSVS can switch off **every outgoing rate of a location**, making it an
absorbing state of the CTMC. The likelihood of such a configuration is still positive whenever
the tip data are compatible with it: lineages may enter the sink and never leave. So the MCMC
accepts these states. In the analysis above, 63% of posterior samples had at least one absorbing
location; in the saved state at one crash, two of the seven locations were absorbing.

`ComplexSubstitutionModel.getTransitionProbabilities()` returns `Math.abs()` of an
eigendecomposition. Transition probabilities that should be exactly 0 can therefore come out as
round-off noise. That lets the pre-order sampler pick an "impossible" parent state, and then the
child has no reachable state.

### How BEAST 1 / BEAST X avoid it

In beast-mcmc, `ComplexSubstitutionModel` (parsed for asymmetric BSSVS as
`SVSComplexSubstitutionModel`) implements `Likelihood`:

```java
public double getLogLikelihood() {
    if (BayesianStochasticSearchVariableSelection.Utils.connectedAndWellConditioned(probability, this))
        return 0;
    return Double.NEGATIVE_INFINITY;
}
```

BEAUti (BEAST X) always writes `<generalSubstitutionModel idref="..."/>` into the MCMC prior.
Any state whose transition matrix for one expected substitution has an entry below `1e-20` (or
≥ 1) is therefore rejected before the data likelihood is computed. The ancestral state sampler is
the same algorithm as here; it just never sees invalid states.

### What BEAST_CLASSIC had

The same utilities were ported: `BayesianStochasticSearchVariableSelection.Utils.connectedAndWellConditioned()`
and `isStronglyConnected()`, and `SVSGeneralSubstitutionModel.validState()`. However:

1. Nothing ever called `validState()`, and the substitution model is not part of the posterior,
   so the check never ran.
2. `validState()` was `return !updateMatrix || Utils.connectedAndWellConditioned(probability, this);`.
   It returned `true` whenever the transition matrix had already been set up (`updateMatrix ==
   false`), whatever the indicators were.

---

## 2. The patch

Three source files change (74 lines added, 1 removed), and one unit test file is added.

### 2.1 `beastclassic/inference/BayesianStochasticSearchVariableSelection.java`

A new overload of `Utils.isStronglyConnected()` takes the indicator parameter itself. The existing
method takes `Double[]`, but BEAUti writes the indicators as a `BooleanParameter`.
`Function.getArrayValue()` returns 1.0 for `true` and 0.0 for `false`, which is what the existing
`hasEdge()` compares against.

```java
import beast.base.core.Function;
...
        public static boolean isStronglyConnected(Function indicators, int dim, boolean reversible) {
            Double[] values = new Double[indicators.getDimension()];
            for (int i = 0; i < values.length; i++) {
                values[i] = indicators.getArrayValue(i);
            }
            return isStronglyConnected(values, dim, reversible);
        }
```

`isStronglyConnected(Double[], dim, reversible)` was already there, ported from BEAST 1. It runs a
depth-first search from every state and checks that all `dim` states are visited. Its indexing
(`getEntry`) matches the order in which `SVSGeneralSubstitutionModel` reads the indicators:

* **asymmetric** (`reversible = false`): row by row over the off-diagonal entries,
  `entry(i, j) = i·(dim−1) + j`, minus 1 if `j > i`. This is the order used by
  `GeneralSubstitutionModel.setupRateMatrix()`.
* **symmetric** (`reversible = true`): upper triangle row by row, as in
  `SVSGeneralSubstitutionModel.setupRateMatrix()`.

### 2.2 `beastclassic/evolution/substitutionmodel/SVSGeneralSubstitutionModel.java`

`validState()` is rewritten so that it always evaluates the current state:

```java
    @Override
    public boolean validState() {
        if (!Utils.isStronglyConnected(rateIndicator, nrOfStates, isSymmetricInput.get())) {
            return false;
        }
        if (probability == null) {
            probability = new double[nrOfStates * nrOfStates];
        }
        return Utils.connectedAndWellConditioned(probability, this);
    }
```

It runs two tests, and both must pass:

1. **Structural (exact).** The directed graph of switched-on rates must be strongly connected:
   every state can reach every other state. An absorbing state, one whose outgoing indicators are
   all off, fails this test. For a symmetric matrix the test reduces to ordinary connectivity.
   This test doesn't depend on any numerical tolerance.
2. **Numerical (the BEAST 1 / BEAST X rule).** `connectedAndWellConditioned()` computes P(t) for
   one expected substitution (`getTransitionProbabilities(null, 1.0, 0.0, 1.0, p)`). It requires
   every entry to lie in `[1e-20, 1)`. This catches ill-conditioned eigendecompositions that the
   structural test can't see.

`rateIndicator`, `nrOfStates`, `isSymmetricInput` and `probability` are existing fields. Computing
P(t) reuses the cached eigendecomposition: it only triggers a new decomposition if the rates
changed, and the likelihood then reuses that decomposition.

### 2.3 `beastclassic/evolution/likelihood/AncestralStateTreeLikelihood.java`

A new input, on by default:

```java
    public Input<Boolean> rejectInvalidRateMatrixInput = new Input<Boolean>("rejectInvalidRateMatrix",
            "if the substitution model uses BSSVS rate indicators, return a log likelihood of -infinity for "
            + "rate/indicator configurations that are not strongly connected (some state cannot reach some other "
            + "state, e.g. a state with no outgoing rate) or are numerically ill-conditioned, as BEAST 1 / BEAST X do. "
            + "Such states are then always rejected, which also stops the ancestral state sampler from failing on them "
            + "(default true)", true);

    /** substitution model, if it uses BSSVS indicators and the check is switched on; null otherwise **/
    private BayesianStochasticSearchVariableSelection bssvsModel = null;
```

In `initAndValidate()`, after `super.initAndValidate()`, the substitution model is looked up once:

```java
        if (rejectInvalidRateMatrixInput.get() && siteModelInput.get() instanceof SiteModel.Base) {
            SubstitutionModel substModel = ((SiteModel.Base) siteModelInput.get()).substModelInput.get();
            if (substModel instanceof BayesianStochasticSearchVariableSelection) {
                bssvsModel = (BayesianStochasticSearchVariableSelection) substModel;
            }
        }
```

At the start of `calculateLogP()`, before any partials are computed:

```java
        if (bssvsModel != null && !bssvsModel.validState()) {
            logP = Double.NEGATIVE_INFINITY;
            likelihoodKnown = false;
            return logP;
        }
```

### How it works at run time

1. An operator changes `rateIndicator` or `relativeGeoRates`. The trait likelihood is dirty, so
   the MCMC calls `AncestralStateTreeLikelihood.calculateLogP()`.
2. `validState()` checks the proposed indicators. If a location became unreachable or
   absorbing, or P(t) is ill-conditioned, `calculateLogP()` returns −∞ without touching the
   likelihood core.
3. The posterior is −∞, so the proposal is rejected and `restore()` puts every calculation node
   back. Because `super.calculateLogP()` was skipped, the core's partials, matrices and
   branch-length caches were not changed, so there is nothing inconsistent to restore.
4. As a result, every accepted state, and so every state seen by `TreeWithTraitLogger` or
   `redrawAncestralStates()`, has a strongly connected, well-conditioned matrix. The all-zero
   case in `traverseSample()` can no longer arise from an absorbing state.

Models without BSSVS indicators (`bssvsModel == null`) and analyses with
`rejectInvalidRateMatrix="false"` behave exactly as before.

### Effect on the model

The prior on the indicators is effectively truncated to strongly connected configurations,
exactly as in BEAST 1 / BEAST X. The Poisson prior on the number of switched-on rates is not
renormalised over the truncated space. This does not matter for the MCMC, but Bayes factors for
individual rates computed against the nominal Poisson prior assume the untruncated prior.

### 2.4 Root partials not restored after a rejected proposal

**The bug.** `traverseSample()` draws every internal node from the likelihood core's partials, but
the root from `TreeLikelihood.m_fRootPartials`. `TreeLikelihood.store()`/`restore()` (BEAST.base
2.7.7) store and restore the core's partials but not `m_fRootPartials`. The geography likelihood
runs on the Java core (`useJava` is true by default), so this is the path used. In an MCMC step:

1. A proposal changes the tree, the location rates or the indicators.
2. `calculateLogP()` overwrites `m_fRootPartials` with the proposal's root partials.
3. The proposal is rejected. `restore()` swaps the core's partials back, but `m_fRootPartials`
   keeps the rejected values, and `likelihoodKnown` stays `true`.
4. At the next log, `TreeWithTraitLogger` calls `getStatesForNode()`. The likelihood counts as
   known, so nothing is recalculated, and `redrawAncestralStates()` draws the root from the
   rejected proposal's partials and the rest of the tree, correctly, from the core.

If the rejected partials are NaN (for example from an invalid BSSVS matrix), the draw fails and the
`catch` block prints `Please report error to Marc` and uses state 0. If they are finite, the root
is drawn from the wrong distribution and nothing is printed. This is why the errors only ever hit
the root, and why the guard of sections 2.1–2.3 removed the NaN cases (invalid proposals no longer
compute partials) but not the finite ones.

**The fix** (`AncestralStateTreeLikelihood.java`). `store()` copies the root partials and
`likelihoodKnown`; `restore()` swaps them back:

```java
    // in store()
        storedLikelihoodKnown = likelihoodKnown;
        if (m_fRootPartials != null) {
            if (storedRootPartials == null || storedRootPartials.length != m_fRootPartials.length) {
                storedRootPartials = new double[m_fRootPartials.length];
            }
            System.arraycopy(m_fRootPartials, 0, storedRootPartials, 0, m_fRootPartials.length);
        }

    // in restore()
        likelihoodKnown = storedLikelihoodKnown;
        if (storedRootPartials != null && m_fRootPartials != null) {
            double[] tmpRoot = m_fRootPartials;
            m_fRootPartials = storedRootPartials;
            storedRootPartials = tmpRoot;
        }
```

`store()` runs after the proposal but before `calculateLogP()` (`MCMC.doLoop()` calls
`storeCalculationNodes()` after `proposal()`), so it saves the root partials of the current state.

**No more silent fallback.** At the root, which is the first node visited, the partials are checked
before drawing. If, for some pattern, root partials × root frequencies contain NaN, a negative or
infinite value, or are all zero, every partial is recomputed for the current state and the draw
goes ahead:

```java
                if (beagle == null && !rootPartialsUsable(m_fRootPartials, rootFrequencies)) {
                    hasDirt = Tree.IS_FILTHY;
                    super.calculateLogP();
                }
```

If the draw still fails, it throws an exception that reports the root partials, as a failure at an
internal node already did, instead of printing `Please report error to Marc` and using state 0.
After the store/restore fix this should not happen; if it does, a wrong root state is no longer
written to the trees without notice.

---

## 3. Tests

### 3.1 Unit tests

`src/test/beast/evolution/substitutionmodel/SVSGeneralSubstitutionModelValidStateTest.java`
(JUnit 4, 3 states):

| Test | Indicators | Expected |
|---|---|---|
| `testAsymmetricAllOnIsValid` | all on | valid |
| `testAsymmetricCycleIsValid` | 0→1→2→0 only | valid |
| `testAsymmetricAbsorbingStateIsInvalid` | 2→0 and 2→1 off | invalid |
| `testAsymmetricOneWayChainIsInvalid` | 0→1→2 only | invalid |
| `testSymmetricChainIsValid` | 0–1, 1–2 | valid |
| `testSymmetricIsolatedStateIsInvalid` | 0–1 only | invalid |
| `testAbsorbingStateIsInvalidAfterMatrixWasComputed` | absorbing, P(t) already computed | invalid |
| `testValidStateFollowsIndicatorChanges` | switch indicators off and on again | follows |

On unpatched v1.6.4, `testAbsorbingStateIsInvalidAfterMatrixWasComputed` fails, because the old
`validState()` returned `true` once the matrix had been set up. The other seven pass on the old
code too; they check that the new method is correct, not that it differs.

`src/test/beast/evolution/likelihood/AncestralStateRootRestoreTest.java` (section 2.4; 4 taxa,
1 nucleotide site, Jukes-Cantor, strict clock):

| Test | What it does | Expected |
|---|---|---|
| `testRootPartialsRestoredAfterRejectedProposal` | replays one rejected MCMC step in `MCMC.doLoop()` order (a minimal operator changes the clock rate from 1 to 20) | root partials equal those before the step; logP unchanged |
| `testRootStateDrawnFromRestoredPartials` | after a rejected step, sets the root partials to NaN and redraws | partials recomputed, no NaN |

Running the tests outside the BEAST launcher needs `launcher.jar` on the classpath, and the test
registers the nucleotide data type itself (`BEASTClassLoader.addService`).

| | validState tests (8) | root tests (2) |
|---|---|---|
| original 1.6.4 | 7 of 8 | 0 of 2 |
| connectivity guard only (`51253db`) | 8 of 8 | 0 of 2 |
| guard + root fix | **8 of 8** | **2 of 2** |

On the old code, the root partials after the rejected step were those of the rejected rate
(nearly uniform) instead of those of the restored state.

### 3.2 Integration test

A BEAUti-generated XML (BEAST 2.7.8 BEAUti, run with BEAST 2.7.7):
* 100 Zika virus genomes, HKY+Γ, strict clock, constant coalescent;
* discrete trait with 7 locations, asymmetric matrix, BSSVS, `TreeWithTraitLogger` every 10,000 states;
* every sequence replaced by `N`, so the tree is sampled from the coalescent and runs are fast,
  while the location likelihood is unchanged.

Six seeds, 10M states each, unpatched versus patched, otherwise identical:

| | Runs finished | Crashed | `report to Marc` (root set to state 0) | Samples with a location that can't reach all others |
|---|---|---|---|---|
| unpatched 1.6.4 | 2 of 6 | **4 of 6** (3.88M, 5.88M, 6.41M, 8.23M) | 16 | 27% and 52% (the two runs that finished) |
| patched | **6 of 6** | **0** | **0** | **0%** (all 54,006 post-burn-in samples) |

Every patched run logged all 1,001 trait trees, with no error output of any kind.

The patch should only remove invalid states. If so, the patched posterior should match the
unpatched posterior restricted to its strongly connected samples (1M burn-in):

| | patched | unpatched, valid only | unpatched, all |
|---|---|---|---|
| rates switched on, mean [95%] | 9.41 [8, 12] | 9.45 [8, 12] | 9.09 [7, 12] |
| tree height, mean [95%] | 60.27 [58.2, 71.5] | 60.21 [58.2, 69.9] | 61.06 [58.2, 73.7] |
| location clock rate, mean [95%] | 8.2 [0.35, 42] | 10.1 [0.38, 79] | 6.7 [0.11, 51] |

The location clock rate is very heavy-tailed under its Gamma(0.001, 1000) prior with no sequence
information, so its means are noisy.

**Speed:** the patched runs reported 5.5 min per million states, against 6.0–7.4 for the
unpatched runs on the same, shared machine. There was no measurable cost: the check is a
depth-first search over K states plus one K×K matrix exponential that reuses the cached
eigendecomposition.

### 3.3 Integration test: symmetric matrix and root partials

The same analysis with a **symmetric** matrix and 6 locations (99 taxa; the single-tip location
dropped), every sequence replaced by `N`, 5 seeds (30001–30005), 10M states each, BEAST 2.7.7.
Trait trees logged every 10,000 states; 4,505 trees after 1M burn-in.

| Build | Crashed | `report to Marc` | Trait trees that differ from the fixed build |
|---|---|---|---|
| original 1.6.4 | 0 | **99** (18–22 per run) | **370 (8.2%)** |
| guard only (`51253db`) | 0 | 0 | **306 (6.8%)** |
| root fix only (`rejectInvalidRateMatrix="false"`) | 0 | **0** | — |
| guard + root fix | 0 | **0** | — |

* **The root fix alone removes every root error,** even with the guard off, so invalid matrices are
  still accepted. Stale root partials are the cause of the errors in the symmetric model.
* **Exact comparison.** With the same seed, the root fix does not change the chain: the trace logs
  of "original" and "root fix only", and of "guard only" and "guard + root fix", are identical value
  for value. Only the logged trait trees differ. The last column counts the trees whose
  reconstruction differs, which is the number of logged trees whose root was drawn from a rejected
  proposal's partials. Only 99 of the 370 were flagged by an error message.
* **Root location**, share of the 4,505 trees:

  | | Africa | Asia | Caribbean | North America | Oceania | South America |
  |---|---|---|---|---|---|---|
  | original 1.6.4 | 0.071 | 0.622 | 0.169 | 0.048 | 0.031 | 0.059 |
  | guard only | 0.054 | 0.639 | 0.163 | 0.058 | 0.029 | 0.056 |
  | root fix only | 0.048 | 0.651 | 0.170 | 0.048 | 0.026 | 0.057 |
  | guard + root fix | 0.050 | 0.653 | 0.164 | 0.055 | 0.023 | 0.053 |

  State 0 (Africa) is over-represented in the original build by the fallback. Rows on either side of
  the guard come from different chains, so they differ by Monte Carlo error as well.
* No sampled state was disconnected in any symmetric run, and the states at the 99 errors had
  ordinary transition matrices: the errors did not come from the current state.
* **Speed:** 4.0–4.3 min per million states for the fixed builds, against 4.5–4.9 for the original
  in the earlier run (both 10 runs in parallel on 12 cores).

---

## 4. Building and installing for BEAST 2.7.x

BEAST 2.7.x classes are Java 17, so compile with a JDK 17. The three changed classes can be
compiled against an installed BEAST 2.7 and BEAST_CLASSIC 1.6.4, then put into the package jar:

```bash
B=/path/to/beast/lib/packages            # BEAST.base.jar, BEAST.app.jar
P=~/.beast/2.7/BEAST_CLASSIC/lib         # BEAST_CLASSIC.package.jar, mtj.jar
javac --release 17 -d build -cp "$B/BEAST.base.jar:$B/BEAST.app.jar:$P/BEAST_CLASSIC.package.jar:$P/mtj.jar" \
  src/beastclassic/inference/BayesianStochasticSearchVariableSelection.java \
  src/beastclassic/evolution/substitutionmodel/SVSGeneralSubstitutionModel.java \
  src/beastclassic/evolution/likelihood/AncestralStateTreeLikelihood.java
cp $P/BEAST_CLASSIC.package.jar BEAST_CLASSIC.package.jar
(cd build && jar uf ../BEAST_CLASSIC.package.jar beastclassic)
```

The full ant build (`build.xml`) expects a beast2 source tree in `../beast2`.

---

## 5. Not addressed here

* **BEAGLE path.** With `useJava="false"` and BEAGLE available, the root is read from BEAGLE's
  buffers, which are restored correctly; the usability check and recompute in section 2.4 are
  skipped there. That path has not been tested, and it copies all patterns' partials into a
  one-pattern array, which only works for a single pattern.
* **Real sequences.** All integration tests replaced the sequences by `N`. Both failures reproduce
  that way, but no patched run with the real alignment has been done yet.
* **The bug in `TreeLikelihood`.** `m_fRootPartials` is not stored and restored in BEAST.base
  itself either. It only matters to code that reads it after a rejected proposal, as this class
  does, so it is fixed here rather than in BEAST.base.
* **BEAST 3.** `master` has been migrated to BEAST 3 (Java 25, Maven, BEAST.base 2.8). The same
  change applies to its `AncestralStateTreeLikelihood` and `SVSGeneralSubstitutionModel`, but it
  has not been ported or tested there.
