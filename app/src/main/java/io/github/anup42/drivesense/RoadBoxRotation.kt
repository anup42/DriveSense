package io.github.anup42.drivesense

import kotlin.math.max
import kotlin.math.min

internal data class NormalizedBox(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
)

internal object RoadBoxRotation {
    fun normalize(
        left: Int,
        top: Int,
        right: Int,
        bottom: Int,
        imageWidth: Int,
        imageHeight: Int,
        rotationDegrees: Int
    ): NormalizedBox? {
        if (right <= left || bottom <= top || imageWidth <= 0 || imageHeight <= 0) {
            return null
        }

        val width = imageWidth.toFloat()
        val height = imageHeight.toFloat()
        val rotation = ((rotationDegrees % 360) + 360) % 360
        val values = when (rotation) {
            0 -> floatArrayOf(left / width, top / height, right / width, bottom / height)
            90 -> floatArrayOf(
                top / height,
                (imageWidth - right) / width,
                bottom / height,
                (imageWidth - left) / width
            )
            180 -> floatArrayOf(
                (imageWidth - right) / width,
                (imageHeight - bottom) / height,
                (imageWidth - left) / width,
                (imageHeight - top) / height
            )
            270 -> floatArrayOf(
                (imageHeight - bottom) / height,
                left / width,
                (imageHeight - top) / height,
                right / width
            )
            else -> floatArrayOf(left / width, top / height, right / width, bottom / height)
        }

        val normalizedLeft = min(values[0], values[2]).coerceIn(0f, 1f)
        val normalizedTop = min(values[1], values[3]).coerceIn(0f, 1f)
        val normalizedRight = max(values[0], values[2]).coerceIn(0f, 1f)
        val normalizedBottom = max(values[1], values[3]).coerceIn(0f, 1f)
        if (normalizedLeft >= normalizedRight || normalizedTop >= normalizedBottom) {
            return null
        }
        return NormalizedBox(normalizedLeft, normalizedTop, normalizedRight, normalizedBottom)
    }
}
