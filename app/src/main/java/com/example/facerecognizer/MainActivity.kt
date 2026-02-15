package com.example.facerecognizer

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.example.facerecognizer.ui.theme.FaceRecognizerTheme
import io.github.jan.supabase.createSupabaseClient
import io.github.jan.supabase.postgrest.Postgrest
import io.github.jan.supabase.postgrest.postgrest
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put

private val supabase = createSupabaseClient(
    supabaseUrl = "https://ndvqtrbfiezlylstparq.supabase.co",
    supabaseKey = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6Im5kdnF0cmJmaWV6bHlsc3RwYXJxIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzEwOTA0MDcsImV4cCI6MjA4NjY2NjQwN30.QC3LOlHuSo3RxmXQND5vBYPKe-U0H--qKAWqe1NZgG0"
) {
    install(Postgrest)
}

@Serializable
data class ProfileInsert(val name: String, val face_embedding: String)

@Serializable
data class MatchResult(val id: Long, val name: String, val similarity: Double)

private enum class AppState { IDLE, PROCESSING, SUCCESS, ERROR }

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            FaceRecognizerTheme {
                FaceRecognizerScreen()
            }
        }
    }
}

@Composable
fun FaceRecognizerScreen() {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    var hasCameraPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        )
    }
    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted -> hasCameraPermission = granted }

    LaunchedEffect(Unit) {
        if (!hasCameraPermission) permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    val processor = remember { FaceRecognitionProcessor(context) }
    val imageCapture = remember { ImageCapture.Builder().build() }

    var nameText by remember { mutableStateOf("") }
    var statusText by remember { mutableStateOf("Point your face at the camera") }
    var appState by remember { mutableStateOf(AppState.IDLE) }

    DisposableEffect(Unit) {
        onDispose { processor.close() }
    }

    fun captureAndEmbed(onResult: (FloatArray?) -> Unit) {
        imageCapture.takePicture(
            ContextCompat.getMainExecutor(context),
            object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(imageProxy: ImageProxy) {
                    val bitmap = imageProxy.toBitmap()
                    imageProxy.close()
                    CoroutineScope(Dispatchers.Default).launch {
                        val embedding = processor.getEmbedding(bitmap)
                        withContext(Dispatchers.Main) { onResult(embedding) }
                    }
                }
                override fun onError(exception: ImageCaptureException) {
                    onResult(null)
                }
            }
        )
    }

    Surface(
        modifier = Modifier.fillMaxSize(),
        color = MaterialTheme.colorScheme.background
    ) {
        Column(modifier = Modifier.fillMaxSize()) {
            // ── Camera Preview (takes most of the screen) ──
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f)
            ) {
                if (hasCameraPermission) {
                    AndroidView(
                        factory = { ctx ->
                            val previewView = PreviewView(ctx)
                            val cameraProviderFuture = ProcessCameraProvider.getInstance(ctx)
                            cameraProviderFuture.addListener({
                                val cameraProvider = cameraProviderFuture.get()
                                val preview = androidx.camera.core.Preview.Builder().build().also {
                                    it.surfaceProvider = previewView.surfaceProvider
                                }
                                cameraProvider.unbindAll()
                                cameraProvider.bindToLifecycle(
                                    lifecycleOwner,
                                    CameraSelector.DEFAULT_FRONT_CAMERA,
                                    preview,
                                    imageCapture
                                )
                            }, ContextCompat.getMainExecutor(ctx))
                            previewView
                        },
                        modifier = Modifier.fillMaxSize()
                    )
                } else {
                    Box(
                        modifier = Modifier
                            .fillMaxSize()
                            .background(Color(0xFF1A1A2E)),
                        contentAlignment = Alignment.Center
                    ) {
                        Text(
                            "Camera permission required",
                            color = Color.White,
                            fontSize = 16.sp
                        )
                    }
                }

                // Overlay: scanning indicator when processing
                if (appState == AppState.PROCESSING) {
                    Box(
                        modifier = Modifier
                            .align(Alignment.Center)
                            .size(200.dp)
                            .clip(CircleShape)
                            .background(Color.Black.copy(alpha = 0.5f)),
                        contentAlignment = Alignment.Center
                    ) {
                        Column(horizontalAlignment = Alignment.CenterHorizontally) {
                            CircularProgressIndicator(
                                color = Color.White,
                                strokeWidth = 3.dp,
                                modifier = Modifier.size(48.dp)
                            )
                            Spacer(modifier = Modifier.height(12.dp))
                            Text(
                                "Scanning...",
                                color = Color.White,
                                fontSize = 14.sp
                            )
                        }
                    }
                }
            }

            // ── Bottom Panel ──
            Card(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp),
                colors = CardDefaults.cardColors(
                    containerColor = MaterialTheme.colorScheme.surface
                ),
                elevation = CardDefaults.cardElevation(defaultElevation = 8.dp)
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 20.dp, vertical = 16.dp),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    // Status bar
                    val statusColor = when (appState) {
                        AppState.SUCCESS -> Color(0xFF4CAF50)
                        AppState.ERROR -> MaterialTheme.colorScheme.error
                        AppState.PROCESSING -> MaterialTheme.colorScheme.primary
                        AppState.IDLE -> MaterialTheme.colorScheme.onSurfaceVariant
                    }
                    Text(
                        text = statusText,
                        color = statusColor,
                        fontSize = 15.sp,
                        fontWeight = if (appState == AppState.SUCCESS) FontWeight.Bold else FontWeight.Normal,
                        textAlign = TextAlign.Center,
                        modifier = Modifier.fillMaxWidth()
                    )

                    Spacer(modifier = Modifier.height(12.dp))

                    // Name field
                    OutlinedTextField(
                        value = nameText,
                        onValueChange = { nameText = it },
                        label = { Text("Your Name") },
                        singleLine = true,
                        shape = RoundedCornerShape(12.dp),
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedBorderColor = MaterialTheme.colorScheme.primary,
                            unfocusedBorderColor = MaterialTheme.colorScheme.outlineVariant
                        ),
                        modifier = Modifier.fillMaxWidth()
                    )

                    Spacer(modifier = Modifier.height(16.dp))

                    // Buttons
                    Row(
                        horizontalArrangement = Arrangement.spacedBy(12.dp),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        // REGISTER
                        Button(
                            onClick = {
                                if (nameText.isBlank()) {
                                    Toast.makeText(context, "Enter a name first", Toast.LENGTH_SHORT).show()
                                    return@Button
                                }
                                appState = AppState.PROCESSING
                                statusText = "Capturing face..."
                                captureAndEmbed { embedding ->
                                    if (embedding == null) {
                                        appState = AppState.ERROR
                                        statusText = "No face detected. Try again."
                                        return@captureAndEmbed
                                    }
                                    statusText = "Registering..."
                                    CoroutineScope(Dispatchers.IO).launch {
                                        try {
                                            val vectorStr = embedding.joinToString(",", "[", "]")
                                            supabase.postgrest.from("profiles").insert(
                                                ProfileInsert(name = nameText, face_embedding = vectorStr)
                                            )
                                            withContext(Dispatchers.Main) {
                                                appState = AppState.SUCCESS
                                                statusText = "Registered: $nameText"
                                            }
                                        } catch (e: Exception) {
                                            withContext(Dispatchers.Main) {
                                                appState = AppState.ERROR
                                                statusText = "Error: ${e.message}"
                                            }
                                        }
                                    }
                                }
                            },
                            enabled = appState != AppState.PROCESSING,
                            shape = RoundedCornerShape(12.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = MaterialTheme.colorScheme.primary
                            ),
                            modifier = Modifier
                                .weight(1f)
                                .height(50.dp)
                        ) {
                            Text("Register", fontSize = 16.sp)
                        }

                        // LOGIN
                        Button(
                            onClick = {
                                appState = AppState.PROCESSING
                                statusText = "Scanning face..."
                                captureAndEmbed { embedding ->
                                    if (embedding == null) {
                                        appState = AppState.ERROR
                                        statusText = "No face detected. Try again."
                                        return@captureAndEmbed
                                    }
                                    statusText = "Matching..."
                                    CoroutineScope(Dispatchers.IO).launch {
                                        try {
                                            // pgvector expects a string "[0.1,0.2,...]" not a JSON array
                                            val vectorStr = embedding.joinToString(",", "[", "]")
                                            val results = supabase.postgrest.rpc(
                                                "match_face",
                                                buildJsonObject {
                                                    put("query_embedding", vectorStr)
                                                    put("match_threshold", 0.3)
                                                }
                                            ).decodeList<MatchResult>()

                                            withContext(Dispatchers.Main) {
                                                if (results.isNotEmpty()) {
                                                    val match = results.first()
                                                    appState = AppState.SUCCESS
                                                    statusText = "Welcome, ${match.name}! (${String.format("%.1f%%", match.similarity * 100)})"
                                                } else {
                                                    appState = AppState.ERROR
                                                    statusText = "Face not recognized"
                                                }
                                            }
                                        } catch (e: Exception) {
                                            withContext(Dispatchers.Main) {
                                                appState = AppState.ERROR
                                                statusText = "Error: ${e.message}"
                                            }
                                        }
                                    }
                                }
                            },
                            enabled = appState != AppState.PROCESSING,
                            shape = RoundedCornerShape(12.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = Color(0xFF4CAF50)
                            ),
                            modifier = Modifier
                                .weight(1f)
                                .height(50.dp)
                        ) {
                            Text("Login", fontSize = 16.sp, color = Color.White)
                        }
                    }

                    Spacer(modifier = Modifier.height(8.dp))
                }
            }
        }
    }
}
