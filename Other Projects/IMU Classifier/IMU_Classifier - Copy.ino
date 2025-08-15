
#include "Arduino_BMI270_BMM150.h"
#include "model.h"  // Your flex-punch TFLite model
#include "TensorFlowLite.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/micro/all_ops_resolver.h"

// Model and inference setup
constexpr int kTensorArenaSize = 10 * 1024;  // 10KB - adjust if needed
uint8_t tensor_arena[kTensorArenaSize];

const tflite::Model* tflModel = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;

TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

// Gesture capture parameters
const float accelerationThreshold = 2.5;  // Motion detection threshold (G's)
const int numSamples = 119;               // Number of samples per gesture
int samplesRead = numSamples;

// Gesture labels
const char* GESTURES[] = {"flex", "punch"};
const int NUM_GESTURES = 2;

void setup() {
  Serial.begin(115200);
  delay(2000);

  // Initialize IMU
  if (!IMU.begin()) {
    Serial.println("Failed to initialize IMU!");
    while (1);
  }

  Serial.print("Accelerometer sample rate: ");
  Serial.print(IMU.accelerationSampleRate());
  Serial.println(" Hz");
  Serial.print("Gyroscope sample rate: ");
  Serial.print(IMU.gyroscopeSampleRate());
  Serial.println(" Hz");

  // Load TensorFlow Lite model
  tflModel = tflite::GetModel(model);  // 'model' is from your model.h file
  if (tflModel->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Model schema mismatch!");
    while (1);
  }

  // Create operations resolver - adjust operations based on your model
  static tflite::MicroMutableOpResolver<10> resolver;  // Increase number if needed
  resolver.AddFullyConnected();
  resolver.AddRelu();
  resolver.AddSoftmax();
  resolver.AddQuantize();
  resolver.AddDequantize();
  resolver.AddReshape();
  resolver.AddConv2D();
  resolver.AddMaxPool2D();
  resolver.AddMean();
  resolver.AddAdd();

  // Create interpreter
  static tflite::MicroInterpreter static_interpreter(
    tflModel, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  // Allocate tensors
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("Tensor allocation failed!");
    while (1);
  }

  // Get input and output tensors
  input = interpreter->input(0);
  output = interpreter->output(0);

  // Print model info
  Serial.println("Model loaded successfully!");
  Serial.print("Input tensor size: ");
  Serial.println(input->bytes / sizeof(float));
  Serial.print("Expected size (numSamples * 6): ");
  Serial.println(numSamples * 6);

  Serial.println("Ready! Perform a gesture to classify...");
  Serial.println();
}

void loop() {
  float aX, aY, aZ, gX, gY, gZ;

  // Wait for significant motion
  while (samplesRead == numSamples) {
    if (IMU.accelerationAvailable()) {
      IMU.readAcceleration(aX, aY, aZ);
      
      // Calculate total acceleration
      float totalAccel = sqrt(aX * aX + aY * aY + aZ * aZ);
      
      if (totalAccel >= accelerationThreshold) {
        samplesRead = 0;
        Serial.println("Motion detected! Capturing gesture...");
        break;
      }
    }
  }

  // Collect gesture samples
  while (samplesRead < numSamples) {
    if (IMU.accelerationAvailable() && IMU.gyroscopeAvailable()) {
      IMU.readAcceleration(aX, aY, aZ);
      IMU.readGyroscope(gX, gY, gZ);

      // Store normalized sensor data in input tensor
      if (input->type == kTfLiteFloat32) {
        // For float32 models
        input->data.f[samplesRead * 6 + 0] = (aX + 4.0) / 8.0;    // Normalize accel X
        input->data.f[samplesRead * 6 + 1] = (aY + 4.0) / 8.0;    // Normalize accel Y  
        input->data.f[samplesRead * 6 + 2] = (aZ + 4.0) / 8.0;    // Normalize accel Z
        input->data.f[samplesRead * 6 + 3] = (gX + 2000.0) / 4000.0;  // Normalize gyro X
        input->data.f[samplesRead * 6 + 4] = (gY + 2000.0) / 4000.0;  // Normalize gyro Y
        input->data.f[samplesRead * 6 + 5] = (gZ + 2000.0) / 4000.0;  // Normalize gyro Z
      } else if (input->type == kTfLiteInt8) {
        // For quantized int8 models
        float scale = input->params.scale;
        int zero_point = input->params.zero_point;
        
        float normalized_data[6] = {
          (aX + 4.0) / 8.0,
          (aY + 4.0) / 8.0,
          (aZ + 4.0) / 8.0,
          (gX + 2000.0) / 4000.0,
          (gY + 2000.0) / 4000.0,
          (gZ + 2000.0) / 4000.0
        };
        
        for (int i = 0; i < 6; i++) {
          int8_t quantized = round(normalized_data[i] / scale) + zero_point;
          if (quantized > 127) quantized = 127;
          if (quantized < -128) quantized = -128;
          ((int8_t*)input->data.data)[samplesRead * 6 + i] = quantized;
        }
      }

      samplesRead++;

      // Show progress
      if (samplesRead % 20 == 0 || samplesRead == numSamples) {
        Serial.print("Samples: ");
        Serial.print(samplesRead);
        Serial.print("/");
        Serial.println(numSamples);
      }
    }
  }

  // Run inference when all samples collected
  if (samplesRead == numSamples) {
    Serial.println("Running inference...");
    
    unsigned long start_time = micros();
    if (interpreter->Invoke() != kTfLiteOk) {
      Serial.println("Invoke failed!");
      samplesRead = numSamples;  // Reset for next gesture
      return;
    }
    unsigned long end_time = micros();
    unsigned long inference_time = end_time - start_time;
    
    Serial.print("Inference time (microseconds): ");
    Serial.println(inference_time);

    // Process results
    Serial.println("\n=== RESULTS ===");
    
    float maxConfidence = 0.0;
    int predictedClass = -1;
    
    for (int i = 0; i < NUM_GESTURES; i++) {
      float confidence;
      
      if (output->type == kTfLiteFloat32) {
        confidence = output->data.f[i];
      } else if (output->type == kTfLiteInt8) {
        // Dequantize for int8 models
        float scale = output->params.scale;
        int zero_point = output->params.zero_point;
        int8_t quantized_output = ((int8_t*)output->data.data)[i];
        confidence = (quantized_output - zero_point) * scale;
      }
      
      Serial.print(GESTURES[i]);
      Serial.print(": ");
      Serial.print(confidence, 4);
      Serial.print(" (");
      Serial.print(confidence * 100, 1);
      Serial.println("%)");
      
      if (confidence > maxConfidence) {
        maxConfidence = confidence;
        predictedClass = i;
      }
    }

    // Final prediction
    Serial.println();
    float threshold = 0.6;  // Confidence threshold
    if (maxConfidence >= threshold) {
      Serial.print("PREDICTION: ");
      Serial.print(GESTURES[predictedClass]);
      Serial.print(" (");
      Serial.print(maxConfidence * 100, 1);
      Serial.println("% confidence)");
    } else {
      Serial.println("PREDICTION: Uncertain (low confidence)");
    }
    
    Serial.println("================");
    Serial.println("Ready for next gesture...");
    Serial.println();
    
    // Reset for next gesture
    samplesRead = numSamples;
  }

  delay(10);  // Small delay
}