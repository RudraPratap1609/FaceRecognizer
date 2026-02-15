package com.example.facerecognizer

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.PointF
import android.graphics.Rect
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceLandmark
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.coroutines.suspendCoroutine
import kotlin.math.atan2
import kotlin.math.sqrt

/**
 * Full pipeline: Bitmap → ML Kit face detection + landmarks → align face → TFLite ArcFace → L2-normalized 512-dim embedding
 */
class FaceRecognitionProcessor(context: Context) {

    companion object {
        private const val MODEL_FILE = "facenet_512.tflite"
        private const val INPUT_SIZE = 160
        private const val EMBEDDING_SIZE = 512
    }

    private val interpreter: Interpreter

    // Landmarks enabled for face alignment
    private val faceDetector = FaceDetection.getClient(
        FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .build()
    )

    init {
        interpreter = Interpreter(loadModel(context))
    }

    private fun loadModel(context: Context): MappedByteBuffer {
        val fd = context.assets.openFd(MODEL_FILE)
        val inputStream = FileInputStream(fd.fileDescriptor)
        return inputStream.channel.map(
            FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength
        )
    }

    /**
     * Full pipeline: detect → align → embed → normalize.
     * Returns a 512-dim L2-normalized FloatArray, or null if no face found.
     */
    suspend fun getEmbedding(bitmap: Bitmap): FloatArray? {
        val face = detectFace(bitmap) ?: return null
        val aligned = alignFace(bitmap, face)
        val embedding = runModel(aligned)
        return l2Normalize(embedding)
    }

    /** Detect the largest face, returning the full Face object (with landmarks). */
    private suspend fun detectFace(bitmap: Bitmap): Face? = suspendCoroutine { cont ->
        val image = InputImage.fromBitmap(bitmap, 0)
        faceDetector.process(image)
            .addOnSuccessListener { faces ->
                if (faces.isEmpty()) {
                    cont.resume(null)
                } else {
                    val biggest = faces.maxBy { it.boundingBox.width() * it.boundingBox.height() }
                    cont.resume(biggest)
                }
            }
            .addOnFailureListener { cont.resumeWithException(it) }
    }

    /**
     * Align the face using eye landmarks.
     * 1. Compute angle between left and right eye.
     * 2. Rotate the entire bitmap to make eyes horizontal.
     * 3. Crop the face region with some margin.
     */
    private fun alignFace(bitmap: Bitmap, face: Face): Bitmap {
        val leftEye = face.getLandmark(FaceLandmark.LEFT_EYE)?.position
        val rightEye = face.getLandmark(FaceLandmark.RIGHT_EYE)?.position

        val aligned = if (leftEye != null && rightEye != null) {
            rotateToAlign(bitmap, leftEye, rightEye)
        } else {
            bitmap
        }

        // Crop the face region with 30% margin for forehead/chin
        val box = face.boundingBox
        val margin = (box.width() * 0.3f).toInt()
        val left = (box.left - margin).coerceAtLeast(0)
        val top = (box.top - margin).coerceAtLeast(0)
        val right = (box.right + margin).coerceAtMost(aligned.width)
        val bottom = (box.bottom + margin).coerceAtMost(aligned.height)
        val width = right - left
        val height = bottom - top

        if (width <= 0 || height <= 0) return Bitmap.createScaledBitmap(aligned, INPUT_SIZE, INPUT_SIZE, true)

        return Bitmap.createBitmap(aligned, left, top, width, height)
    }

    /** Rotate bitmap so the line between the two eyes becomes horizontal. */
    private fun rotateToAlign(bitmap: Bitmap, leftEye: PointF, rightEye: PointF): Bitmap {
        val dx = rightEye.x - leftEye.x
        val dy = rightEye.y - leftEye.y
        val angle = Math.toDegrees(atan2(dy.toDouble(), dx.toDouble())).toFloat()

        // Only rotate if the tilt is meaningful (> 1 degree)
        if (kotlin.math.abs(angle) < 1f) return bitmap

        val cx = (leftEye.x + rightEye.x) / 2f
        val cy = (leftEye.y + rightEye.y) / 2f
        val matrix = Matrix().apply { postRotate(-angle, cx, cy) }

        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    }

    /** Resize, normalize, run TFLite, return raw embedding. */
    private fun runModel(faceBitmap: Bitmap): FloatArray {
        val resized = Bitmap.createScaledBitmap(faceBitmap, INPUT_SIZE, INPUT_SIZE, true)
        val inputBuffer = bitmapToByteBuffer(resized)

        val output = Array(1) { FloatArray(EMBEDDING_SIZE) }
        interpreter.run(inputBuffer, output)

        return output[0]
    }

    /** Convert a 112x112 Bitmap to a normalized float ByteBuffer (NHWC, [-1, 1]). */
    private fun bitmapToByteBuffer(bitmap: Bitmap): ByteBuffer {
        val buffer = ByteBuffer.allocateDirect(4 * INPUT_SIZE * INPUT_SIZE * 3)
        buffer.order(ByteOrder.nativeOrder())

        val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
        bitmap.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)

        for (pixel in pixels) {
            buffer.putFloat(((pixel shr 16 and 0xFF) - 127.5f) / 127.5f)  // R
            buffer.putFloat(((pixel shr 8 and 0xFF) - 127.5f) / 127.5f)   // G
            buffer.putFloat(((pixel and 0xFF) - 127.5f) / 127.5f)          // B
        }
        buffer.rewind()
        return buffer
    }

    /** L2-normalize: divide each element by the vector's magnitude. */
    private fun l2Normalize(embedding: FloatArray): FloatArray {
        val norm = sqrt(embedding.sumOf { (it * it).toDouble() }).toFloat()
        if (norm == 0f) return embedding
        return FloatArray(embedding.size) { embedding[it] / norm }
    }

    fun close() {
        interpreter.close()
        faceDetector.close()
    }
}
