package io.github.anup42.drivesense

import android.graphics.RectF
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.ExperimentalGetImage
import io.github.anup42.drivesense.ui.DetectionOverlayView.RoadObjectDetection
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.objects.DetectedObject
import com.google.mlkit.vision.objects.ObjectDetector
import java.util.Locale
import java.util.concurrent.Executor

internal class RoadObjectAnalyzer(
    private val detector: ObjectDetector,
    private val mainExecutor: Executor,
    private val onDetectionsUpdated: (List<RoadObjectDetection>) -> Unit
) : ImageAnalysis.Analyzer {

    @ExperimentalGetImage
    override fun analyze(imageProxy: ImageProxy) {
        val mediaImage = imageProxy.image ?: run {
            imageProxy.close()
            return
        }

        val rotationDegrees = imageProxy.imageInfo.rotationDegrees
        val image = InputImage.fromMediaImage(mediaImage, rotationDegrees)
        val imageWidth = imageProxy.width
        val imageHeight = imageProxy.height

        detector
            .process(image)
            .addOnSuccessListener { detectedObjects ->
                val detections = detectedObjects.mapNotNull { detectedObject ->
                    val label = detectedObject.classificationLabel() ?: return@mapNotNull null
                    val source = detectedObject.boundingBox
                    val normalized = RoadBoxRotation.normalize(
                        source.left,
                        source.top,
                        source.right,
                        source.bottom,
                        imageWidth,
                        imageHeight,
                        rotationDegrees
                    ) ?: return@mapNotNull null
                    val bounds = RectF(
                        normalized.left,
                        normalized.top,
                        normalized.right,
                        normalized.bottom
                    )
                    RoadObjectDetection(bounds, label)
                }
                mainExecutor.execute { onDetectionsUpdated(detections) }
            }
            .addOnFailureListener {
                mainExecutor.execute { onDetectionsUpdated(emptyList()) }
            }
            .addOnCompleteListener {
                imageProxy.close()
            }
    }

    private fun DetectedObject.classificationLabel(): String? {
        val label = labels
            .filter { it.confidence >= MIN_CONFIDENCE }
            .maxByOrNull { it.confidence }
            ?: return null
        val normalizedLabel = label.text.lowercase(Locale.US)
        val match = when {
            normalizedLabel.contains("person") || normalizedLabel.contains("pedestrian") -> "Pedestrian"
            normalizedLabel.contains("cat") || normalizedLabel.contains("dog") || normalizedLabel.contains("animal") -> "Animal"
            normalizedLabel.contains("car") || normalizedLabel.contains("vehicle") ||
                normalizedLabel.contains("bus") || normalizedLabel.contains("truck") ||
                normalizedLabel.contains("bike") || normalizedLabel.contains("bicycle") ||
                normalizedLabel.contains("motorcycle") -> "Vehicle"
            else -> null
        }
        return match
    }

    companion object {
        private const val MIN_CONFIDENCE = 0.4f
    }
}
