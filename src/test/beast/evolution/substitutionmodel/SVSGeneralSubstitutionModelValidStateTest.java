package test.beast.evolution.substitutionmodel;

import org.junit.Test;

import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.inference.parameter.BooleanParameter;
import beast.base.inference.parameter.RealParameter;
import beastclassic.evolution.substitutionmodel.SVSGeneralSubstitutionModel;
import junit.framework.TestCase;

/**
 * SVSGeneralSubstitutionModel.validState() must reject rate-indicator configurations in which
 * some state cannot reach some other state, and accept strongly connected ones.
 *
 * Indicator order (as in GeneralSubstitutionModel / SVSGeneralSubstitutionModel):
 *   asymmetric, 3 states: 0->1, 0->2, 1->0, 1->2, 2->0, 2->1
 *   symmetric,  3 states: 0-1, 0-2, 1-2
 */
public class SVSGeneralSubstitutionModelValidStateTest extends TestCase {

    private SVSGeneralSubstitutionModel model(String indicators, boolean symmetric) {
        int n = indicators.trim().split("\\s+").length;
        Frequencies freqs = new Frequencies();
        freqs.initByName("frequencies", new RealParameter("0.3333333333333333 0.3333333333333333 0.3333333333333334"));
        SVSGeneralSubstitutionModel m = new SVSGeneralSubstitutionModel();
        m.initByName("frequencies", freqs,
                "rates", new RealParameter(String.join(" ", java.util.Collections.nCopies(n, "1.0"))),
                "rateIndicator", new BooleanParameter(indicators),
                "symmetric", symmetric);
        return m;
    }

    @Test
    public void testAsymmetricAllOnIsValid() {
        assertTrue(model("true true true true true true", false).validState());
    }

    @Test
    public void testAsymmetricCycleIsValid() {
        // 0->1->2->0 only: every state reaches every other one
        assertTrue(model("true false false true true false", false).validState());
    }

    @Test
    public void testAsymmetricAbsorbingStateIsInvalid() {
        // state 2 has no outgoing rate (2->0 and 2->1 off): absorbing
        assertFalse(model("true true true true false false", false).validState());
    }

    @Test
    public void testAsymmetricOneWayChainIsInvalid() {
        // 0->1->2 but nothing leads back: 2 is absorbing
        assertFalse(model("true false false true false false", false).validState());
    }

    @Test
    public void testSymmetricChainIsValid() {
        // 0-1 and 1-2: connected
        assertTrue(model("true false true", true).validState());
    }

    @Test
    public void testSymmetricIsolatedStateIsInvalid() {
        // only 0-1 switched on: state 2 is cut off
        assertFalse(model("true false false", true).validState());
    }

    @Test
    public void testAbsorbingStateIsInvalidAfterMatrixWasComputed() {
        // The transition matrix has already been set up for the absorbing configuration
        // (as happens once the likelihood has been calculated). The old validState(),
        // "!updateMatrix || connectedAndWellConditioned(...)", returned true here.
        SVSGeneralSubstitutionModel m = model("true true true true false false", false);
        double[] p = new double[9];
        m.getTransitionProbabilities(null, 1.0, 0.0, 1.0, p);
        assertFalse(m.validState());
    }

    @Test
    public void testValidStateFollowsIndicatorChanges() {
        SVSGeneralSubstitutionModel m = model("true true true true true true", false);
        assertTrue(m.validState());
        BooleanParameter ind = (BooleanParameter) m.getIndicators();
        ind.setValue(4, false);
        ind.setValue(5, false);
        m.makeDirty();
        assertFalse(m.validState());
        ind.setValue(5, true);
        m.makeDirty();
        assertTrue(m.validState());
    }
}
