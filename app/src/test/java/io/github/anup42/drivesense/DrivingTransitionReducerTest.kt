package io.github.anup42.drivesense

import org.junit.Assert.assertEquals
import org.junit.Test

class DrivingTransitionReducerTest {
    @Test
    fun inVehicleEnterProducesDriving() {
        assertEquals(
            DrivingDetectionStatus.DRIVING,
            DrivingTransitionReducer.reduce(
                DrivingDetectionStatus.UNKNOWN,
                DrivingActivity.IN_VEHICLE,
                DrivingTransition.ENTER
            )
        )
    }

    @Test
    fun inVehicleExitProducesStationary() {
        assertEquals(
            DrivingDetectionStatus.STATIONARY,
            DrivingTransitionReducer.reduce(
                DrivingDetectionStatus.DRIVING,
                DrivingActivity.IN_VEHICLE,
                DrivingTransition.EXIT
            )
        )
    }
}
