package io.github.anup42.drivesense

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DrowsinessEvaluatorTest {
    @Test
    fun classifierHonorsClosedAndOpenThresholdBoundaries() {
        assertEquals(
            EyeEvidence.CLOSED,
            EyeEvidenceClassifier.classifyPair(0.39f, 0.39f, 0.4f, 0.55f, true)
        )
        assertEquals(
            EyeEvidence.UNKNOWN,
            EyeEvidenceClassifier.classifyPair(0.4f, 0.4f, 0.4f, 0.55f, true)
        )
        assertEquals(
            EyeEvidence.OPEN,
            EyeEvidenceClassifier.classifyPair(0.55f, 0.55f, 0.4f, 0.55f, true)
        )
    }

    @Test
    fun classifierPreservesBothEyeAndEitherEyeOpenPolicies() {
        assertEquals(
            EyeEvidence.UNKNOWN,
            EyeEvidenceClassifier.classifyPair(0.60f, 0.45f, 0.4f, 0.55f, true)
        )
        assertEquals(
            EyeEvidence.OPEN,
            EyeEvidenceClassifier.classifyPair(0.60f, 0.45f, 0.4f, 0.55f, false)
        )
    }

    @Test
    fun equalVoteFallsBackToOpen() {
        assertFalse(EyeVoteReducer.eyesClosed(listOf(EyeEvidence.CLOSED, EyeEvidence.OPEN)))
        assertFalse(EyeVoteReducer.eyesClosed(listOf(EyeEvidence.UNKNOWN)))
        assertTrue(EyeVoteReducer.eyesClosed(listOf(EyeEvidence.CLOSED, EyeEvidence.UNKNOWN)))
    }

    @Test
    fun drowsinessStartsAtExactlyFifteenHundredMilliseconds() {
        val clock = FakeClock()
        val reducer = DrowsinessTransitionReducer(clock, 1_500L)

        assertEquals(DriverState.Attentive, reducer.update(facePresent = true, eyesClosed = true))
        clock.now = 1_499L
        assertEquals(DriverState.Attentive, reducer.update(facePresent = true, eyesClosed = true))
        clock.now = 1_500L
        assertEquals(DriverState.Drowsy(1_500L), reducer.update(facePresent = true, eyesClosed = true))
    }

    @Test
    fun openEyesResetElapsedTime() {
        val clock = FakeClock()
        val reducer = DrowsinessTransitionReducer(clock, 1_500L)

        reducer.update(facePresent = true, eyesClosed = true)
        clock.now = 1_400L
        assertEquals(DriverState.Attentive, reducer.update(facePresent = true, eyesClosed = false))
        clock.now = 5_000L
        assertEquals(DriverState.Attentive, reducer.update(facePresent = true, eyesClosed = true))
        clock.now = 6_500L
        assertEquals(DriverState.Drowsy(1_500L), reducer.update(facePresent = true, eyesClosed = true))
    }

    @Test
    fun noFaceResetsElapsedTime() {
        val clock = FakeClock()
        val reducer = DrowsinessTransitionReducer(clock, 1_500L)

        reducer.update(facePresent = true, eyesClosed = true)
        clock.now = 1_400L
        assertEquals(DriverState.NoFace, reducer.update(facePresent = false, eyesClosed = false))
        clock.now = 4_000L
        assertEquals(DriverState.Attentive, reducer.update(facePresent = true, eyesClosed = true))
        clock.now = 5_500L
        assertEquals(DriverState.Drowsy(1_500L), reducer.update(facePresent = true, eyesClosed = true))
    }

    @Test
    fun smoothingResetDropsPreviousFrames() {
        val average = ExponentialMovingAverage(alpha = 0.25f)

        assertEquals(0f, average.update(0f), 0.0001f)
        assertEquals(0.25f, average.update(1f), 0.0001f)
        average.reset()
        assertEquals(1f, average.update(1f), 0.0001f)
    }

    private class FakeClock(var now: Long = 0L) : MonotonicClock {
        override fun elapsedRealtimeMs(): Long = now
    }
}
