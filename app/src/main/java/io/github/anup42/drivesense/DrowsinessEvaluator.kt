package io.github.anup42.drivesense

import android.os.SystemClock

internal fun interface MonotonicClock {
    fun elapsedRealtimeMs(): Long
}

internal object AndroidMonotonicClock : MonotonicClock {
    override fun elapsedRealtimeMs(): Long = SystemClock.elapsedRealtime()
}

internal enum class EyeEvidence {
    OPEN,
    CLOSED,
    UNKNOWN
}

internal object EyeEvidenceClassifier {
    fun classifyPair(
        left: Float,
        right: Float,
        closedThreshold: Float,
        openThreshold: Float,
        openRequiresBoth: Boolean
    ): EyeEvidence {
        if (left < closedThreshold && right < closedThreshold) {
            return EyeEvidence.CLOSED
        }
        val open = if (openRequiresBoth) {
            left >= openThreshold && right >= openThreshold
        } else {
            left >= openThreshold || right >= openThreshold
        }
        return if (open) EyeEvidence.OPEN else EyeEvidence.UNKNOWN
    }
}

internal object EyeVoteReducer {
    fun eyesClosed(evidence: List<EyeEvidence>): Boolean {
        val closedVotes = evidence.count { it == EyeEvidence.CLOSED }
        val openVotes = evidence.count { it == EyeEvidence.OPEN }
        return closedVotes > 0 && closedVotes > openVotes
    }
}

internal class DrowsinessTransitionReducer(
    private val clock: MonotonicClock,
    private val closedEyesThresholdMs: Long
) {
    private var closedSinceMs: Long? = null

    fun update(facePresent: Boolean, eyesClosed: Boolean): DriverState {
        if (!facePresent) {
            closedSinceMs = null
            return DriverState.NoFace
        }
        if (!eyesClosed) {
            closedSinceMs = null
            return DriverState.Attentive
        }

        val now = clock.elapsedRealtimeMs()
        val start = closedSinceMs ?: now.also { closedSinceMs = it }
        val duration = (now - start).coerceAtLeast(0L)
        return if (duration >= closedEyesThresholdMs) {
            DriverState.Drowsy(duration)
        } else {
            DriverState.Attentive
        }
    }
}

internal class ExponentialMovingAverage(private val alpha: Float) {
    private var value: Float? = null

    init {
        require(alpha in 0f..1f) { "alpha must be between 0 and 1" }
    }

    fun update(newValue: Float): Float {
        val current = value
        val updated = if (current == null) {
            newValue
        } else {
            alpha * newValue + (1 - alpha) * current
        }
        value = updated
        return updated
    }

    fun reset() {
        value = null
    }
}
