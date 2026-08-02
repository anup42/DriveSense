package io.github.anup42.drivesense

internal enum class DrivingActivity {
    IN_VEHICLE,
    OTHER
}

internal enum class DrivingTransition {
    ENTER,
    EXIT
}

internal object DrivingTransitionReducer {
    fun reduce(
        current: DrivingDetectionStatus,
        activity: DrivingActivity,
        transition: DrivingTransition
    ): DrivingDetectionStatus {
        if (activity != DrivingActivity.IN_VEHICLE) return current
        return when (transition) {
            DrivingTransition.ENTER -> DrivingDetectionStatus.DRIVING
            DrivingTransition.EXIT -> DrivingDetectionStatus.STATIONARY
        }
    }
}
