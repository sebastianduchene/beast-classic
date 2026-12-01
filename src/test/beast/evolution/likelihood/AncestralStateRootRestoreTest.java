package test.beast.evolution.likelihood;

import java.lang.reflect.Field;
import java.util.Arrays;

import org.junit.Test;

import beast.base.core.Input;
import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.likelihood.TreeLikelihood;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.JukesCantor;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.Operator;
import beast.base.inference.State;
import beast.base.inference.parameter.RealParameter;
import beast.pkgmgmt.BEASTClassLoader;
import beastclassic.evolution.likelihood.AncestralStateTreeLikelihood;
import junit.framework.TestCase;

/**
 * The ancestral state sampler draws the root state from TreeLikelihood.m_fRootPartials, which
 * TreeLikelihood.store()/restore() do not save. After a rejected proposal the root state was
 * therefore drawn from the rejected proposal's root partials (and, when those were NaN, the root
 * silently fell back to state 0). These tests replay the MCMC's store / propose / reject / restore
 * sequence and check that the restored root partials are those of the restored state.
 */
public class AncestralStateRootRestoreTest extends TestCase {

    /** Minimal operator: sets the clock rate to a new value, as a real operator would. */
    public static class SetRate extends Operator {
        public final Input<RealParameter> parameterInput = new Input<>("parameter", "parameter to change", Input.Validate.REQUIRED);
        double value = 1.0;
        @Override public void initAndValidate() {}
        @Override public double proposal() {
            // in BEAST 2.7, setValue() registers the edit with the State (StateNode.startEditing)
            parameterInput.get().setValue(0, value);
            return 0;
        }
    }

    private RealParameter rate;
    private AncestralStateTreeLikelihood likelihood;
    private State state;
    private SetRate operator;

    private void setUpModel() {
        // outside the BEAST launcher the data type services are not registered
        BEASTClassLoader.addService("beast.base.evolution.datatype.DataType",
                "beast.base.evolution.datatype.Nucleotide", "BEAST.base");
        Alignment data = new Alignment();
        data.initByName("sequence", new Sequence("A", "A"), "sequence", new Sequence("B", "C"),
                "sequence", new Sequence("C", "G"), "sequence", new Sequence("D", "G"),
                "dataType", "nucleotide");
        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data, "newick", "((A:0.3,B:0.3):0.4,(C:0.2,D:0.2):0.5);", "IsLabelledNewick", true);
        JukesCantor jc = new JukesCantor();
        jc.initAndValidate();
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", jc);
        rate = new RealParameter("1.0");
        rate.setID("clockRate");
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", rate);
        likelihood = new AncestralStateTreeLikelihood();
        likelihood.initByName("data", data, "tree", tree, "siteModel", siteModel, "branchRateModel", clock, "tag", "state");

        state = new State();
        state.initByName("stateNode", rate);
        state.initialise();
        state.setPosterior(likelihood);
        operator = new SetRate();
        operator.initByName("parameter", rate, "weight", 1.0);
    }

    /**
     * One MCMC step whose proposal is rejected, in the order MCMC.doStep() uses: the calculation
     * nodes are stored after the proposal, once the State knows which state nodes changed.
     */
    private void rejectedProposal(double newRate) {
        state.store(1);
        operator.value = newRate;
        operator.proposal();
        state.storeCalculationNodes();
        state.checkCalculationNodesDirtiness();
        likelihood.calculateLogP();
        state.restore();
        state.restoreCalculationNodes();
        state.setEverythingDirty(false);
    }

    @Test
    public void testRootPartialsRestoredAfterRejectedProposal() {
        setUpModel();
        double logP0 = likelihood.calculateLogP();
        double[] root0 = likelihood.getRootPartials();

        rejectedProposal(20.0);

        assertEquals(1.0, rate.getValue(), 0.0);
        assertTrue("root partials after a rejected proposal should be those of the restored state; was "
                + Arrays.toString(likelihood.getRootPartials()) + ", expected " + Arrays.toString(root0),
                Arrays.equals(root0, likelihood.getRootPartials()));
        // and the restored state still evaluates to the same likelihood
        assertEquals(logP0, likelihood.calculateLogP(), 1e-12);
    }

    @Test
    public void testRootStateDrawnFromRestoredPartials() throws Exception {
        setUpModel();
        likelihood.calculateLogP();

        // Simulate a rejected proposal that left NaN root partials, as happened in the Zika runs:
        // the sampler must not fall back silently to state 0, and must not use the NaN values.
        rejectedProposal(20.0);
        Field f = TreeLikelihood.class.getDeclaredField("m_fRootPartials");
        f.setAccessible(true);
        double[] rp = (double[]) f.get(likelihood);
        Arrays.fill(rp, Double.NaN);

        likelihood.redrawAncestralStates();

        for (double p : likelihood.getRootPartials()) {
            assertFalse("root partials should have been recomputed", Double.isNaN(p));
        }
    }
}
