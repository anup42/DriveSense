package io.github.anup42.drivesense

import org.junit.Assert.assertEquals
import org.junit.Test

class RoadBoxRotationTest {
    @Test fun mapsZeroDegrees() = assertBox(0, 0.10f, 0.10f, 0.50f, 0.40f)

    @Test fun mapsNinetyDegrees() = assertBox(90, 0.10f, 0.50f, 0.40f, 0.90f)

    @Test fun mapsOneHundredEightyDegrees() = assertBox(180, 0.50f, 0.60f, 0.90f, 0.90f)

    @Test fun mapsTwoHundredSeventyDegrees() = assertBox(270, 0.60f, 0.10f, 0.90f, 0.50f)

    private fun assertBox(
        rotation: Int,
        expectedLeft: Float,
        expectedTop: Float,
        expectedRight: Float,
        expectedBottom: Float
    ) {
        val box = requireNotNull(
            RoadBoxRotation.normalize(
                left = 10,
                top = 20,
                right = 50,
                bottom = 80,
                imageWidth = 100,
                imageHeight = 200,
                rotationDegrees = rotation
            )
        )
        assertEquals(expectedLeft, box.left, 0.0001f)
        assertEquals(expectedTop, box.top, 0.0001f)
        assertEquals(expectedRight, box.right, 0.0001f)
        assertEquals(expectedBottom, box.bottom, 0.0001f)
    }
}
